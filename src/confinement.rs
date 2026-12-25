//! Fail-closed OS confinement policy construction and interpreter discovery for eval kernels.
//!
//! Every external Python or JavaScript kernel subprocess spawns strictly through
//! [`oms_confinement::spawn_confined`] with:
//! - Workspace-confined filesystem visibility (including explicit `.with_read_only_path(...)` on the
//!   workspace root so macOS Seatbelt allows `getcwd()` inside the confined working directory).
//! - Network disabled by default (`allow_network = false`, `allow_unix_sockets = false`).
//! - Subprocess creation denied (`allow_subprocess = false`).
//! - Bounded `rlimits` (`RLIMIT_CORE = 0`, `RLIMIT_NOFILE`, `RLIMIT_FSIZE`, `RLIMIT_CPU`, and
//!   `RLIMIT_AS` for Python) plus sanitized allowlist-only environment variables (`R19`).

use std::{
    collections::BTreeSet,
    env, fs, io,
    path::{Path, PathBuf},
};

use oms_confinement::{
    ConfinementError, ConfinementPolicy, ResourceLimits, default_search_path,
    probe_confinement_support,
};
use oms_platform_user::{canonicalize, home_dir};
use tempfile::TempDir;

use crate::{
    env_sanitize::{SanitizedEnv, SanitizedEnvSpec, build_sanitized_env},
    error::EvalError,
    runners::{JS_RUNNER_FILENAME, JS_RUNNER_SCRIPT, PYTHON_RUNNER_FILENAME, PYTHON_RUNNER_SCRIPT},
    types::{
        EvalConfig, EvalLanguage, LanguageAvailability, NetworkAccessMode, WorkspaceAccessMode,
    },
};

/// Resolved confinement policy plus ephemeral sandbox directories that must outlive the kernel.
pub(crate) struct PreparedKernelConfinement {
    pub(crate) policy: ConfinementPolicy,
    pub(crate) args: Vec<String>,
    pub(crate) canonical_workspace: PathBuf,
    pub(crate) sanitized_env: SanitizedEnv,
    /// Read-only directory holding the staged runner script (cleaned up on Drop).
    _runner_dir: TempDir,
    /// Private per-kernel `HOME` / `TMPDIR` directory (cleaned up on Drop).
    _private_temp_dir: TempDir,
}

/// Probe whether `language` can execute on this host under the configured workspace & confinement.
pub fn probe_language_availability(
    config: &EvalConfig,
    language: EvalLanguage,
) -> LanguageAvailability {
    if language == EvalLanguage::Expr {
        return LanguageAvailability {
            language,
            available: true,
            interpreter_path: None,
            confinement_backend: Some("pure-rust-sandbox".to_owned()),
            reason: None,
        };
    }

    let interpreter = match resolve_interpreter(config, language) {
        Ok(path) => path,
        Err(error) => {
            return LanguageAvailability {
                language,
                available: false,
                interpreter_path: None,
                confinement_backend: None,
                reason: Some(error.to_string()),
            };
        }
    };

    if cfg!(windows) {
        return LanguageAvailability {
            language,
            available: false,
            interpreter_path: Some(interpreter),
            confinement_backend: Some("appcontainer".to_owned()),
            reason: Some(
                "Windows AppContainer confinement does not permit workspace-scoped external interpreter paths; use language=\"expr\" for cross-platform pure-Rust evaluation".to_owned(),
            ),
        };
    }

    match probe_confinement_support() {
        Ok(caps) => LanguageAvailability {
            language,
            available: true,
            interpreter_path: Some(interpreter),
            confinement_backend: Some(format!("{:?}", caps.backend)),
            reason: None,
        },
        Err(error) => LanguageAvailability {
            language,
            available: false,
            interpreter_path: Some(interpreter),
            confinement_backend: None,
            reason: Some(format!("OS confinement unavailable: {error}")),
        },
    }
}

/// Discover and validate the host interpreter executable for `language`.
pub fn resolve_interpreter(
    config: &EvalConfig,
    language: EvalLanguage,
) -> Result<PathBuf, EvalError> {
    let explicit = match language {
        EvalLanguage::Python => config.python_interpreter.as_deref(),
        EvalLanguage::JavaScript => config.javascript_interpreter.as_deref(),
        EvalLanguage::Expr => {
            return Err(EvalError::InvalidArgument(
                "pure-Rust expr evaluator does not use an external interpreter".to_owned(),
            ));
        }
    };

    if let Some(explicit_path) = explicit {
        return validate_executable(explicit_path, language);
    }

    let candidates: &[&str] = match language {
        EvalLanguage::Python => {
            if cfg!(windows) {
                &["python3.exe", "python.exe"]
            } else {
                &["python3", "python"]
            }
        }
        EvalLanguage::JavaScript => {
            if cfg!(windows) {
                &["node.exe"]
            } else {
                &["node"]
            }
        }
        EvalLanguage::Expr => &[],
    };

    for dir in candidate_search_dirs() {
        for binary_name in candidates {
            let candidate = dir.join(binary_name);
            if let Ok(canonical) = validate_executable(&candidate, language) {
                return Ok(canonical);
            }
        }
    }

    Err(EvalError::InterpreterUnavailable {
        language,
        reason: format!(
            "no executable {} interpreter found in safe system PATH directories",
            language.as_str()
        ),
    })
}

/// Build a fail-closed [`ConfinementPolicy`] and staged runner script for an external kernel.
pub(crate) fn prepare_kernel_confinement(
    config: &EvalConfig,
    language: EvalLanguage,
    canonical_workspace: &Path,
) -> Result<PreparedKernelConfinement, EvalError> {
    let interpreter = resolve_interpreter(config, language)?;
    let runner_dir = create_private_temp_dir("oms-eval-runner-")?;
    let private_temp_dir = create_private_temp_dir("oms-eval-tmp-")?;

    let (script_name, script_body) = match language {
        EvalLanguage::Python => (PYTHON_RUNNER_FILENAME, PYTHON_RUNNER_SCRIPT),
        EvalLanguage::JavaScript => (JS_RUNNER_FILENAME, JS_RUNNER_SCRIPT),
        EvalLanguage::Expr => {
            return Err(EvalError::InvalidArgument(
                "cannot prepare OS confinement for pure-Rust expr runtime".to_owned(),
            ));
        }
    };

    let runner_path = stage_runner_script(runner_dir.path(), script_name, script_body)?;
    let canonical_runner_dir = canonicalize(runner_dir.path()).map_err(|error| EvalError::Io {
        context: "canonicalizing staged runner directory",
        message: error.to_string(),
    })?;
    let canonical_temp_dir =
        canonicalize(private_temp_dir.path()).map_err(|error| EvalError::Io {
            context: "canonicalizing private sandbox temp directory",
            message: error.to_string(),
        })?;

    let sanitized_env = build_sanitized_env(
        SanitizedEnvSpec {
            workspace_dir: canonical_workspace,
            private_temp_dir: &canonical_temp_dir,
            max_read_file_bytes: config.limits.max_read_file_bytes,
            max_output_bytes: config.limits.max_output_bytes_cap,
        },
        &config.extra_env,
    );

    let policy = build_confinement_policy(
        config,
        language,
        &interpreter,
        canonical_workspace,
        &canonical_runner_dir,
        &canonical_temp_dir,
        sanitized_env.entries(),
    );

    let runner_arg = runner_path.to_string_lossy().into_owned();
    let args = match language {
        EvalLanguage::Python => vec!["-u".to_owned(), "-B".to_owned(), runner_arg],
        EvalLanguage::JavaScript => vec![
            format!("--max-old-space-size={}", config.limits.js_max_old_space_mb),
            runner_arg,
        ],
        EvalLanguage::Expr => Vec::new(),
    };

    Ok(PreparedKernelConfinement {
        policy,
        args,
        canonical_workspace: canonical_workspace.to_path_buf(),
        sanitized_env,
        _runner_dir: runner_dir,
        _private_temp_dir: private_temp_dir,
    })
}

/// Construct the OS [`ConfinementPolicy`] for a given interpreter and workspace.
///
/// Exposed publicly for unit verification of policy invariants across Linux, macOS, and Windows.
pub fn build_confinement_policy(
    config: &EvalConfig,
    language: EvalLanguage,
    interpreter: &Path,
    canonical_workspace: &Path,
    runner_dir: &Path,
    private_temp_dir: &Path,
    allowed_env: &[(String, String)],
) -> ConfinementPolicy {
    let allow_network = config.network_access == NetworkAccessMode::Enabled;
    let rlimits = build_resource_limits(config, language);

    // Explicitly grant `.with_read_only_path(canonical_workspace)` on all platforms so macOS
    // Seatbelt permits `getcwd()` inside the confined workspace directory as well as read-only
    // `oms_read`/`oms_json` access.
    let mut policy = ConfinementPolicy::new(interpreter, config.authorization_domain_id.clone())
        .with_read_only_path(canonical_workspace)
        .with_read_only_path(runner_dir)
        .with_working_dir(canonical_workspace)
        .with_allowed_env(allowed_env.iter().cloned())
        .with_rlimits(rlimits)
        .with_allow_network(allow_network)
        .with_allow_unix_sockets(false)
        .with_allow_subprocess(false)
        .with_allow_process_groups(false)
        .with_allow_standard_devices(true)
        .with_include_system_libs(true);

    match config.workspace_access {
        WorkspaceAccessMode::ReadOnly => {
            policy = policy.with_read_only_path(private_temp_dir);
        }
        WorkspaceAccessMode::ReadWrite => {
            policy = policy
                .with_read_write_path(canonical_workspace)
                .with_read_write_path(private_temp_dir);
        }
    }

    let (runtime_read_only, runtime_exec) = interpreter_runtime_paths(interpreter);
    policy
        .with_read_only_paths(runtime_read_only)
        .with_executable_paths(runtime_exec)
}

/// Map [`oms_confinement::ConfinementError`] into a fail-closed [`EvalError`].
pub(crate) fn map_confinement_error(error: &ConfinementError) -> EvalError {
    EvalError::ConfinementFailed {
        reason: error.to_string(),
    }
}

fn build_resource_limits(config: &EvalConfig, language: EvalLanguage) -> ResourceLimits {
    let max_address_space_bytes = match language {
        EvalLanguage::Python => config.limits.python_max_address_space_bytes,
        EvalLanguage::JavaScript => config.limits.js_max_address_space_bytes,
        EvalLanguage::Expr => None,
    };
    let max_file_size_bytes = match config.workspace_access {
        WorkspaceAccessMode::ReadOnly => Some(0),
        WorkspaceAccessMode::ReadWrite => Some(config.limits.write_max_file_size_bytes),
    };
    ResourceLimits {
        max_open_files: config.limits.max_open_files,
        max_file_size_bytes,
        max_address_space_bytes,
        disable_core_dumps: true,
        max_cpu_seconds: config.limits.max_cpu_seconds,
        max_processes: None,
    }
}

/// Collect minimal read-only / executable runtime directories needed by Python/Node stdlibs
/// without ever exposing `$HOME` or `/`!
fn interpreter_runtime_paths(interpreter: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut read_only = BTreeSet::new();
    let mut executable = BTreeSet::new();

    #[cfg(target_os = "linux")]
    {
        for dir in [
            "/usr/share",
            "/usr/include",
            "/etc/localtime",
            "/etc/alternatives",
            "/etc/nsswitch.conf",
        ] {
            let path = Path::new(dir);
            if path.exists() {
                if let Ok(real) = fs::canonicalize(path) {
                    read_only.insert(real);
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        for dir in [
            "/usr/share",
            "/etc",
            "/var/db/timezone",
            "/System/Library/Frameworks",
            "/Library/Frameworks",
        ] {
            let path = Path::new(dir);
            if path.exists() {
                if let Ok(real) = fs::canonicalize(path) {
                    read_only.insert(real);
                }
            }
        }
        for dir in [
            "/opt/homebrew/Cellar",
            "/opt/homebrew/Frameworks",
            "/opt/homebrew/lib",
            "/usr/local/Cellar",
            "/usr/local/Frameworks",
            "/usr/local/lib",
            "/Library/Developer/CommandLineTools",
        ] {
            let path = Path::new(dir);
            if path.exists() {
                if let Ok(real) = fs::canonicalize(path) {
                    executable.insert(real);
                }
            }
        }
    }

    // If the interpreter lives inside a dedicated prefix (e.g. `/usr/local`, `/opt/homebrew/...`,
    // `/nix/store/...`, or a user virtualenv / pyenv / nvm prefix), grant its `lib` and `share`
    // subdirectories read/exec access while strictly ensuring we never grant `/` or `$HOME`.
    let real_home = home_dir().and_then(|dir| fs::canonicalize(dir).ok());
    if let Some(bin_dir) = interpreter.parent() {
        if let Some(prefix) = bin_dir.parent() {
            if is_safe_runtime_prefix(prefix, real_home.as_deref()) {
                for sub in ["lib", "lib64", "Frameworks"] {
                    let candidate = prefix.join(sub);
                    if candidate.is_dir() {
                        if let Ok(real) = fs::canonicalize(&candidate) {
                            if is_safe_runtime_prefix(&real, real_home.as_deref()) {
                                executable.insert(real);
                            }
                        }
                    }
                }
                for sub in ["share", "include", "pyvenv.cfg"] {
                    let candidate = prefix.join(sub);
                    if candidate.exists() {
                        if let Ok(real) = fs::canonicalize(&candidate) {
                            if is_safe_runtime_prefix(&real, real_home.as_deref()) {
                                read_only.insert(real);
                            }
                        }
                    }
                }
            }
        }
    }

    // Also grant an enclosing `.framework` bundle (e.g. macOS `Python3.framework`) when present.
    for ancestor in interpreter.ancestors() {
        if ancestor
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("framework"))
            && is_safe_runtime_prefix(ancestor, real_home.as_deref())
        {
            if let Ok(real) = fs::canonicalize(ancestor) {
                executable.insert(real);
            }
        }
    }

    (
        read_only.into_iter().collect(),
        executable.into_iter().collect(),
    )
}

fn is_safe_runtime_prefix(candidate: &Path, real_home: Option<&Path>) -> bool {
    let Ok(real) = fs::canonicalize(candidate) else {
        return false;
    };
    if real.parent().is_none() {
        // Never grant filesystem root `/` or drive root.
        return false;
    }
    if let Some(home) = real_home {
        // Never grant the user's home directory or any ancestor of it (e.g. `/home`, `/Users`).
        if home == real || home.starts_with(&real) {
            return false;
        }
    }
    true
}

fn candidate_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = BTreeSet::new();

    // First consult absolute entries from host PATH (preserves pyenv/nvm/homebrew selection),
    // then fall back to `oms_confinement::default_search_path()`.
    if let Some(host_path) = env::var_os("PATH") {
        for dir in env::split_paths(&host_path) {
            if dir.is_absolute() && seen.insert(dir.clone()) {
                dirs.push(dir);
            }
        }
    }
    for dir in env::split_paths(&default_search_path()) {
        if dir.is_absolute() && seen.insert(dir.clone()) {
            dirs.push(dir);
        }
    }
    dirs
}

fn validate_executable(path: &Path, language: EvalLanguage) -> Result<PathBuf, EvalError> {
    let canonical = canonicalize(path).map_err(|error| EvalError::InterpreterUnavailable {
        language,
        reason: format!("cannot resolve '{}': {error}", path.display()),
    })?;
    let meta = fs::metadata(&canonical).map_err(|error| EvalError::InterpreterUnavailable {
        language,
        reason: format!("cannot stat '{}': {error}", canonical.display()),
    })?;
    if !meta.is_file() {
        return Err(EvalError::InterpreterUnavailable {
            language,
            reason: format!("'{}' is not a regular file", canonical.display()),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(EvalError::InterpreterUnavailable {
                language,
                reason: format!("'{}' is not executable", canonical.display()),
            });
        }
    }
    Ok(canonical)
}

fn create_private_temp_dir(prefix: &str) -> Result<TempDir, EvalError> {
    let mut builder = tempfile::Builder::new();
    builder.prefix(prefix);
    #[cfg(unix)]
    {
        use std::{fs::Permissions, os::unix::fs::PermissionsExt};
        builder.permissions(Permissions::from_mode(0o700));
    }
    builder.tempdir().map_err(|error| EvalError::Io {
        context: "creating private eval sandbox directory",
        message: error.to_string(),
    })
}

fn stage_runner_script(dir: &Path, filename: &str, body: &str) -> Result<PathBuf, EvalError> {
    let path = dir.join(filename);
    fs::write(&path, body).map_err(|error| EvalError::Io {
        context: "writing staged eval runner script",
        message: error.to_string(),
    })?;
    set_read_only_permissions(&path).map_err(|error| EvalError::Io {
        context: "setting read-only permissions on staged eval runner script",
        message: error.to_string(),
    })?;
    Ok(path)
}

#[cfg(unix)]
fn set_read_only_permissions(path: &Path) -> io::Result<()> {
    use std::{fs::Permissions, os::unix::fs::PermissionsExt};
    fs::set_permissions(path, Permissions::from_mode(0o400))
}

#[cfg(not(unix))]
fn set_read_only_permissions(path: &Path) -> io::Result<()> {
    let mut perms = fs::metadata(path)?.permissions();
    perms.set_readonly(true);
    fs::set_permissions(path, perms)
}
