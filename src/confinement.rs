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

mod interpreter;

use std::{
    collections::BTreeSet,
    env, fs, io,
    path::{Path, PathBuf},
};

pub use interpreter::resolve_interpreter;
use oms_confinement::{
    ConfinementError, ConfinementPolicy, ResourceLimits, probe_confinement_support,
};
use oms_platform_user::{canonicalize, config_home, data_home, home_dir};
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

    let _staged_path = stage_runner_script(runner_dir.path(), script_name, script_body)?;
    let canonical_runner_dir = canonicalize(runner_dir.path()).map_err(|error| EvalError::Io {
        context: "canonicalizing staged runner directory",
        message: error.to_string(),
    })?;
    let canonical_runner_path = canonical_runner_dir.join(script_name);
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

    let runner_arg = canonical_runner_path.to_string_lossy().into_owned();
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

/// Sensitive host and user paths that MUST NEVER be exposed (nor have any ancestor exposed)
/// to confined evaluation kernels (RFC-0001 §4.3, §5.2).
struct ProtectedRoots {
    home: Option<PathBuf>,
    /// Directories that neither may be granted directly nor have any ancestor granted
    /// (e.g. `$HOME`, `~/.local`, `data_home` (`~/.local/share`), `config_home`, `/etc`).
    protected_ancestors: Vec<PathBuf>,
    /// Sensitive subtrees whose descendants must never be granted (e.g. OMS Host Grant Store
    /// `~/.local/share/oms`, SSH/GPG/cloud credentials, `/etc`).
    forbidden_subtrees: Vec<PathBuf>,
}

impl ProtectedRoots {
    fn from_host() -> Self {
        let xdg_state = env::var_os("XDG_STATE_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute());
        let xdg_cache = env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute());
        let home = home_dir();
        let data_dir = data_home();
        let config_dir = config_home();
        Self::build(
            home.as_deref(),
            data_dir.as_deref(),
            config_dir.as_deref(),
            xdg_state.as_deref(),
            xdg_cache.as_deref(),
        )
    }

    fn build(
        home: Option<&Path>,
        data_dir: Option<&Path>,
        config_dir: Option<&Path>,
        state_dir: Option<&Path>,
        cache_dir: Option<&Path>,
    ) -> Self {
        let canonical_home =
            home.map(|dir| canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));
        let mut protected_ancestors = Vec::new();
        let mut forbidden_subtrees = Vec::new();

        for sys_dir in [
            "/etc",
            "/private/etc",
            "/var",
            "/private/var",
            "/tmp",
            "/private/tmp",
            "/root",
            "/dev",
            "/proc",
            "/sys",
            "/home",
            "/Users",
        ] {
            push_path_and_canonical(&mut protected_ancestors, Path::new(sys_dir));
        }
        for sys_forbidden in ["/etc", "/private/etc", "/root"] {
            push_path_and_canonical(&mut forbidden_subtrees, Path::new(sys_forbidden));
        }

        for optional_dir in [
            home,
            canonical_home.as_deref(),
            data_dir,
            config_dir,
            state_dir,
            cache_dir,
        ]
        .into_iter()
        .flatten()
        {
            push_path_and_canonical(&mut protected_ancestors, optional_dir);
        }

        if let Some(dir) = data_dir {
            push_path_and_canonical(&mut forbidden_subtrees, &dir.join("oms"));
            if let Ok(real_dir) = canonicalize(dir) {
                push_path_and_canonical(&mut forbidden_subtrees, &real_dir.join("oms"));
            }
        }
        if let Some(dir) = config_dir {
            push_path_and_canonical(&mut forbidden_subtrees, &dir.join("oms"));
            if let Ok(real_dir) = canonicalize(dir) {
                push_path_and_canonical(&mut forbidden_subtrees, &real_dir.join("oms"));
            }
        }

        if let Some(ref resolved_home) = canonical_home {
            for user_data_rel in [
                ".local",
                ".local/share",
                ".local/state",
                ".config",
                ".cache",
                ".var",
                "Library",
                "Library/Application Support",
                "Library/Preferences",
                "Library/Keychains",
            ] {
                push_path_and_canonical(
                    &mut protected_ancestors,
                    &resolved_home.join(user_data_rel),
                );
            }
            for secret_rel in [
                ".local/share/oms",
                ".local/share/keyrings",
                ".config/oms",
                ".oms",
                ".ssh",
                ".gnupg",
                ".aws",
                ".kube",
                ".docker",
                "Library/Keychains",
            ] {
                push_path_and_canonical(&mut forbidden_subtrees, &resolved_home.join(secret_rel));
            }
        }

        Self {
            home: canonical_home,
            protected_ancestors,
            forbidden_subtrees,
        }
    }

    fn is_under_home(&self, real_path: &Path) -> bool {
        self.home
            .as_deref()
            .is_some_and(|home| real_path.starts_with(home))
    }
}

fn push_path_and_canonical(target: &mut Vec<PathBuf>, path: &Path) {
    if !target.iter().any(|existing| existing == path) {
        target.push(path.to_path_buf());
    }
    if let Ok(real) = canonicalize(path) {
        if !target.iter().any(|existing| existing == &real) {
            target.push(real);
        }
    }
}

/// Collect minimal read-only / executable runtime directories needed by Python/Node stdlibs
/// without ever exposing `/`, `/etc`, `$HOME`, `~/.local`, or OMS user data directories!
fn interpreter_runtime_paths(interpreter: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let protected = ProtectedRoots::from_host();
    interpreter_runtime_paths_with_roots(interpreter, &protected)
}

fn interpreter_runtime_paths_with_roots(
    interpreter: &Path,
    protected: &ProtectedRoots,
) -> (Vec<PathBuf>, Vec<PathBuf>) {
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
                if let Ok(real) = canonicalize(path) {
                    read_only.insert(real);
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        for dir in [
            "/usr/share",
            "/etc/localtime",
            "/var/db/timezone",
            "/System/Library/Frameworks",
            "/Library/Frameworks",
        ] {
            let path = Path::new(dir);
            if path.exists() {
                if let Ok(real) = canonicalize(path) {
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
                if let Ok(real) = canonicalize(path) {
                    executable.insert(real);
                }
            }
        }
    }

    // If the interpreter lives inside a dedicated prefix (e.g. `/usr/local`, `/opt/homebrew/...`,
    // `/nix/store/...`, or a dedicated virtualenv / pyenv / nvm prefix), grant only its safe
    // runtime subdirectories while strictly refusing `/`, `/etc`, `$HOME`, `~/.local`, XDG data
    // directories (including OMS's Host Grant Store), and user credential directories.
    if let Some(bin_dir) = interpreter.parent() {
        if let Some(prefix) = bin_dir.parent() {
            if let Ok(real_prefix) = canonicalize(prefix) {
                if is_safe_runtime_prefix(&real_prefix, protected) {
                    for sub in ["lib", "lib64", "Frameworks"] {
                        let candidate = real_prefix.join(sub);
                        if candidate.is_dir() {
                            if let Ok(real) = canonicalize(&candidate) {
                                if is_safe_runtime_prefix(&real, protected) {
                                    executable.insert(real);
                                }
                            }
                        }
                    }
                    // Never grant `<prefix>/share` for prefixes under `$HOME` because user-home
                    // `share` trees hold application data, keyrings, and OMS stores.
                    let ro_subdirs: &[&str] = if protected.is_under_home(&real_prefix) {
                        &["include", "pyvenv.cfg"]
                    } else {
                        &["share", "include", "pyvenv.cfg"]
                    };
                    for sub in ro_subdirs {
                        let candidate = real_prefix.join(sub);
                        if candidate.exists() {
                            if let Ok(real) = canonicalize(&candidate) {
                                if is_safe_runtime_prefix(&real, protected) {
                                    read_only.insert(real);
                                }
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
        {
            if let Ok(real) = canonicalize(ancestor) {
                if is_safe_runtime_prefix(&real, protected) {
                    executable.insert(real);
                }
            }
        }
    }

    (
        read_only.into_iter().collect(),
        executable.into_iter().collect(),
    )
}

fn is_safe_runtime_prefix(candidate: &Path, protected: &ProtectedRoots) -> bool {
    let Ok(real) = canonicalize(candidate) else {
        return false;
    };
    if real.parent().is_none() {
        // Never grant filesystem root `/` or drive root.
        return false;
    }
    // Never grant a protected directory or ANY ancestor of it (e.g. `~/.local` is an ancestor of
    // `~/.local/share`, so granting `~/.local` or its children like `~/.local/share` is blocked).
    if protected
        .protected_ancestors
        .iter()
        .any(|guard| real == *guard || guard.starts_with(&real))
    {
        return false;
    }
    // Never grant anything inside OMS's own data/config directories or sensitive credential trees.
    if protected
        .forbidden_subtrees
        .iter()
        .any(|subtree| real.starts_with(subtree))
    {
        return false;
    }
    true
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_local_interpreter_never_exposes_local_share_or_oms_grant_store() {
        let fake_home = tempfile::tempdir().ok();
        let Some(home_dir) = fake_home else {
            return;
        };
        let local_bin = home_dir.path().join(".local").join("bin");
        let local_lib = home_dir.path().join(".local").join("lib");
        let local_share_oms = home_dir.path().join(".local").join("share").join("oms");
        assert!(fs::create_dir_all(&local_bin).is_ok());
        assert!(fs::create_dir_all(&local_lib).is_ok());
        assert!(fs::create_dir_all(&local_share_oms).is_ok());
        let fake_py = local_bin.join("python3");
        assert!(fs::write(&fake_py, "#!/bin/sh\n").is_ok());
        assert!(fs::write(local_share_oms.join("grants.sqlite"), "secret-grants").is_ok());

        let data_dir = home_dir.path().join(".local").join("share");
        let config_dir = home_dir.path().join(".config");
        let protected = ProtectedRoots::build(
            Some(home_dir.path()),
            Some(&data_dir),
            Some(&config_dir),
            None,
            None,
        );

        let (read_only, executable) = interpreter_runtime_paths_with_roots(&fake_py, &protected);
        let canonical_home = canonicalize(home_dir.path()).unwrap_or_default();
        let canonical_local = canonical_home.join(".local");
        let canonical_share = canonical_local.join("share");
        let canonical_lib = canonical_local.join("lib");

        for granted in read_only.iter().chain(executable.iter()) {
            assert_ne!(granted, &canonical_home);
            assert_ne!(granted, &canonical_local);
            assert_ne!(granted, &canonical_share);
            assert_ne!(granted, &canonical_lib);
            assert!(!canonical_share.starts_with(granted));
            assert!(!granted.starts_with(&canonical_share));
            assert_ne!(granted, Path::new("/etc"));
            assert_ne!(granted, Path::new("/private/etc"));
        }
    }

    #[test]
    fn dedicated_home_venv_grants_lib_without_exposing_share_or_home() {
        let fake_home = tempfile::tempdir().ok();
        let Some(home_dir) = fake_home else {
            return;
        };
        let venv_prefix = home_dir.path().join(".pyenv").join("versions").join("3.12");
        let venv_bin = venv_prefix.join("bin");
        let venv_lib = venv_prefix.join("lib");
        let venv_share = venv_prefix.join("share");
        let venv_inc = venv_prefix.join("include");
        assert!(fs::create_dir_all(&venv_bin).is_ok());
        assert!(fs::create_dir_all(&venv_lib).is_ok());
        assert!(fs::create_dir_all(&venv_share).is_ok());
        assert!(fs::create_dir_all(&venv_inc).is_ok());
        let fake_py = venv_bin.join("python3");
        assert!(fs::write(&fake_py, "#!/bin/sh\n").is_ok());

        let data_dir = home_dir.path().join(".local").join("share");
        let protected =
            ProtectedRoots::build(Some(home_dir.path()), Some(&data_dir), None, None, None);

        let (read_only, executable) = interpreter_runtime_paths_with_roots(&fake_py, &protected);
        let canonical_lib = canonicalize(&venv_lib).unwrap_or_default();
        let canonical_share = canonicalize(&venv_share).unwrap_or_default();
        let canonical_inc = canonicalize(&venv_inc).unwrap_or_default();

        assert!(executable.contains(&canonical_lib));
        assert!(read_only.contains(&canonical_inc));
        assert!(!read_only.contains(&canonical_share));
        assert!(!executable.contains(&canonical_share));
    }

    #[test]
    fn interpreter_runtime_paths_normalizes_framework_and_prefix_with_platform_canonicalize() {
        let fake_home = tempfile::tempdir().unwrap();
        let external_root = tempfile::tempdir().unwrap();

        let data_dir = fake_home.path().join(".local").join("share");
        let config_dir = fake_home.path().join(".config");
        let protected = ProtectedRoots::build(
            Some(fake_home.path()),
            Some(&data_dir),
            Some(&config_dir),
            None,
            None,
        );

        // Framework bundle outside protected roots must be granted using `oms_platform_user::canonicalize`.
        let fw_root = external_root
            .path()
            .join("Frameworks")
            .join("Python.framework");
        let fw_bin = fw_root
            .join("Versions")
            .join("3.12")
            .join("Resources")
            .join("Python.app")
            .join("Contents")
            .join("MacOS")
            .join("Python");
        fs::create_dir_all(fw_bin.parent().unwrap()).unwrap();
        fs::write(&fw_bin, "#!/bin/sh\n").unwrap();

        let (fw_ro, fw_exec) = interpreter_runtime_paths_with_roots(&fw_bin, &protected);
        let canonical_fw = canonicalize(&fw_root).unwrap();
        assert!(
            fw_exec.contains(&canonical_fw),
            "framework bundle must match oms_platform_user::canonicalize representation"
        );
        for granted in fw_ro.iter().chain(fw_exec.iter()) {
            assert_eq!(granted, &canonicalize(granted).unwrap());
        }

        // Non-home runtime prefix must grant `lib` (exec) and `share` (ro) normalized via `canonicalize`.
        let opt_prefix = external_root.path().join("opt-python");
        let opt_bin = opt_prefix.join("bin");
        let opt_lib = opt_prefix.join("lib");
        let opt_share = opt_prefix.join("share");
        fs::create_dir_all(&opt_bin).unwrap();
        fs::create_dir_all(&opt_lib).unwrap();
        fs::create_dir_all(&opt_share).unwrap();
        let opt_py = opt_bin.join("python3");
        fs::write(&opt_py, "#!/bin/sh\n").unwrap();

        let (opt_ro, opt_exec) = interpreter_runtime_paths_with_roots(&opt_py, &protected);
        assert!(opt_exec.contains(&canonicalize(&opt_lib).unwrap()));
        assert!(opt_ro.contains(&canonicalize(&opt_share).unwrap()));

        // A `.framework` inside OMS's forbidden data subtree must never be granted.
        let forbidden_fw = data_dir.join("oms").join("Evil.framework");
        let forbidden_bin = forbidden_fw
            .join("Versions")
            .join("3.12")
            .join("Resources")
            .join("Python.app")
            .join("Contents")
            .join("MacOS")
            .join("Python");
        fs::create_dir_all(forbidden_bin.parent().unwrap()).unwrap();
        fs::write(&forbidden_bin, "#!/bin/sh\n").unwrap();

        let (forb_ro, forb_exec) = interpreter_runtime_paths_with_roots(&forbidden_bin, &protected);
        let canonical_forbidden_fw = canonicalize(&forbidden_fw).unwrap();
        assert!(!forb_exec.contains(&canonical_forbidden_fw));
        assert!(!forb_ro.contains(&canonical_forbidden_fw));
    }

    #[cfg(unix)]
    #[test]
    fn prepare_kernel_confinement_passes_canonical_runner_script_path() {
        use std::{fs::Permissions, os::unix::fs::PermissionsExt};

        let workspace = tempfile::tempdir().ok();
        let Some(ws_dir) = workspace else {
            return;
        };
        let fake_interp = ws_dir.path().join("fake-python");
        assert!(fs::write(&fake_interp, "#!/bin/sh\n").is_ok());
        assert!(fs::set_permissions(&fake_interp, Permissions::from_mode(0o755)).is_ok());

        let canonical_ws = canonicalize(ws_dir.path()).unwrap_or_default();
        let config = EvalConfig::new(&canonical_ws).with_python_interpreter(&fake_interp);
        let prepared = prepare_kernel_confinement(&config, EvalLanguage::Python, &canonical_ws);
        assert!(prepared.is_ok());
        if let Ok(prep) = prepared {
            let runner_arg = prep.args.last().map_or_default(PathBuf::from);
            let canonical_runner = canonicalize(&runner_arg).unwrap_or_default();
            assert_eq!(runner_arg, canonical_runner);
            let runner_parent = runner_arg.parent().map(Path::to_path_buf);
            assert!(
                runner_parent
                    .as_ref()
                    .is_some_and(|dir| prep.policy.read_only_paths.contains(dir)),
                "canonical runner directory must be explicitly granted in read_only_paths"
            );
        }
    }
}
