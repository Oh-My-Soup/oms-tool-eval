//! Typed identifiers, configuration, limits, requests, and structured outcomes for `oms-tool-eval`.

use std::{collections::BTreeMap, fmt, path::PathBuf};

use oms_contracts::{BranchId, SessionId};
use serde::{Deserialize, Serialize};

use crate::error::EvalError;

/// Default per-cell execution timeout in milliseconds (15 seconds).
pub const DEFAULT_TIMEOUT_MS: u64 = 15_000;

/// Hard upper bound on per-cell execution timeout in milliseconds (2 minutes).
pub const HARD_MAX_TIMEOUT_MS: u64 = 120_000;

/// Default bounded combined stdout/stderr capture limit in bytes (64 KiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Hard upper bound on stdout/stderr capture in bytes (512 KiB).
pub const HARD_MAX_OUTPUT_BYTES: usize = 512 * 1024;

/// Default maximum source code payload in bytes (256 KiB).
pub const DEFAULT_MAX_CODE_BYTES: usize = 256 * 1024;

/// Hard upper bound on source code payload in bytes (1 MiB).
pub const HARD_MAX_CODE_BYTES: usize = 1024 * 1024;

/// Default maximum file size readable via `oms_read` / `oms_json` (256 KiB).
pub const DEFAULT_MAX_READ_FILE_BYTES: usize = 256 * 1024;

/// Hard upper bound on file size readable via `oms_read` / `oms_json` (2 MiB).
pub const HARD_MAX_READ_FILE_BYTES: usize = 2 * 1024 * 1024;

/// Default maximum concurrent persistent external kernels per [`crate::EvalKernelManager`].
pub const DEFAULT_MAX_ACTIVE_KERNELS: usize = 8;

/// Hard upper bound on concurrent persistent external kernels per manager.
pub const HARD_MAX_ACTIVE_KERNELS: usize = 64;

/// Default kernel startup/handshake timeout in milliseconds (10 seconds).
pub const DEFAULT_STARTUP_TIMEOUT_MS: u64 = 10_000;

/// Default Python virtual address space cap (`RLIMIT_AS`: 512 MiB).
pub const DEFAULT_PYTHON_MAX_ADDRESS_SPACE_BYTES: u64 = 512 * 1024 * 1024;

/// Default Node.js V8 old-space heap cap in MiB (`--max-old-space-size`).
pub const DEFAULT_JS_MAX_OLD_SPACE_MB: u64 = 256;

/// Default CPU time limit (`RLIMIT_CPU`) for a persistent external kernel in seconds.
pub const DEFAULT_MAX_CPU_SECONDS: u64 = 120;

/// Default open file descriptor limit (`RLIMIT_NOFILE`) for confined kernels.
pub const DEFAULT_MAX_OPEN_FILES: u64 = 64;

/// Default writable file size cap (`RLIMIT_FSIZE`: 16 MiB) when workspace writes are enabled.
pub const DEFAULT_WRITE_MAX_FILE_SIZE_BYTES: u64 = 16 * 1024 * 1024;

/// Default maximum AST nesting depth in the pure-Rust expression evaluator.
pub const DEFAULT_EXPR_MAX_AST_DEPTH: usize = 64;

/// Default maximum evaluation steps per call in the pure-Rust expression evaluator.
pub const DEFAULT_EXPR_MAX_STEPS: usize = 10_000;

/// Default maximum collection element count in the pure-Rust expression evaluator.
pub const DEFAULT_EXPR_MAX_COLLECTION_LEN: usize = 4_096;

/// Default maximum string size in bytes in the pure-Rust expression evaluator.
pub const DEFAULT_EXPR_MAX_STRING_BYTES: usize = 64 * 1024;

/// Default authorization domain ID bound to confined kernel subprocesses.
pub const DEFAULT_AUTHORIZATION_DOMAIN_ID: &str = "oms-tool-eval";

/// Checked monotonic identifier for a spawned external evaluation kernel instance (`CS-27`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct KernelId(u64);

impl KernelId {
    /// Construct a typed kernel identifier.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the underlying raw integer value.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Return the next checked kernel identifier without wrapping.
    pub fn checked_next(self) -> Result<Self, EvalError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or_else(|| EvalError::ResourceLimitExceeded {
                reason: "kernel identifier counter overflowed".to_owned(),
            })
    }
}

impl fmt::Display for KernelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "kernel:{}", self.0)
    }
}

/// Checked monotonic identifier for an individual cell evaluation (`CS-27`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CellId(u64);

impl CellId {
    /// Construct a typed cell identifier.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the underlying raw integer value.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Return the next checked cell identifier without wrapping.
    pub fn checked_next(self) -> Result<Self, EvalError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or_else(|| EvalError::ResourceLimitExceeded {
                reason: "cell identifier counter overflowed".to_owned(),
            })
    }
}

impl fmt::Display for CellId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "cell:{}", self.0)
    }
}

/// Evaluation runtime language supported by `oms-tool-eval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalLanguage {
    /// Confined persistent Python 3 subprocess kernel.
    Python,
    /// Confined persistent JavaScript (Node.js) subprocess kernel.
    JavaScript,
    /// Always-available pure-Rust sandboxed expression evaluator.
    Expr,
}

impl EvalLanguage {
    /// Canonical lowercase runtime identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::JavaScript => "javascript",
            Self::Expr => "expr",
        }
    }

    /// Parse a user- or schema-supplied language alias (`py`/`python`/`js`/`javascript`/`node`/`expr`).
    pub fn parse_alias(raw: &str) -> Result<Self, EvalError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "py" | "python" | "python3" => Ok(Self::Python),
            "js" | "javascript" | "node" | "nodejs" => Ok(Self::JavaScript),
            "expr" | "expression" | "inline" | "rust-expr" => Ok(Self::Expr),
            other => Err(EvalError::InvalidArgument(format!(
                "unsupported eval language '{other}'; expected one of: python (py), javascript (js/node), expr"
            ))),
        }
    }

    /// Returns `true` when this runtime spawns an external OS-confined subprocess.
    pub const fn is_external_subprocess(self) -> bool {
        matches!(self, Self::Python | Self::JavaScript)
    }
}

impl fmt::Display for EvalLanguage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Composite key isolating persistent kernel state by `(SessionId, BranchId, EvalLanguage)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EvalSessionKey {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub language: EvalLanguage,
}

impl EvalSessionKey {
    /// Create a new composite session kernel key.
    pub const fn new(session_id: SessionId, branch_id: BranchId, language: EvalLanguage) -> Self {
        Self {
            session_id,
            branch_id,
            language,
        }
    }
}

/// Filesystem access granted to confined evaluation kernels inside the workspace root.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceAccessMode {
    /// Default: workspace is strictly read-only (`RLIMIT_FSIZE = 0`, zero write paths).
    #[default]
    ReadOnly,
    /// Workspace and private temporary directory are writable up to `max_file_size_bytes`.
    ReadWrite,
}

/// Network access granted to confined evaluation kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkAccessMode {
    /// Default: all outbound/inbound network sockets are denied at the OS sandbox layer.
    #[default]
    Disabled,
    /// Network sockets permitted by OS confinement (still denies local `AF_UNIX` sockets).
    Enabled,
}

/// Behavior when a requested external interpreter (`python`/`javascript`) is absent on the host.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingInterpreterPolicy {
    /// Default (fail closed): return [`EvalError::InterpreterUnavailable`].
    #[default]
    FailClosed,
    /// Fall back to the pure-Rust sandboxed [`EvalLanguage::Expr`] evaluator.
    FallbackToExpr,
}

/// Explicit resource bounds enforced across external kernels and pure-Rust expressions (`CS-37`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalLimits {
    /// Default per-cell execution timeout when a call omits `timeout_ms`.
    pub default_timeout_ms: u64,
    /// Hard ceiling on per-cell execution timeout.
    pub max_timeout_ms: u64,
    /// Maximum startup handshake wait for spawning an external kernel.
    pub startup_timeout_ms: u64,
    /// Default combined stdout/stderr capture cap in bytes.
    pub default_max_output_bytes: usize,
    /// Hard ceiling on combined stdout/stderr capture in bytes.
    pub max_output_bytes_cap: usize,
    /// Maximum code payload size in bytes.
    pub max_code_bytes: usize,
    /// Maximum file size readable by `oms_read` / `oms_json` helpers.
    pub max_read_file_bytes: usize,
    /// Maximum number of concurrently active external kernel subprocesses.
    pub max_active_kernels: usize,
    /// Optional `RLIMIT_AS` virtual memory cap for Python kernels.
    pub python_max_address_space_bytes: Option<u64>,
    /// Optional `RLIMIT_AS` virtual memory cap for JavaScript kernels (`None` by default due to V8 cage).
    pub js_max_address_space_bytes: Option<u64>,
    /// V8 old-space heap cap in MiB passed to Node.js via `--max-old-space-size`.
    pub js_max_old_space_mb: u64,
    /// Optional `RLIMIT_CPU` cap in seconds for external kernels.
    pub max_cpu_seconds: Option<u64>,
    /// Optional `RLIMIT_NOFILE` open descriptor cap for external kernels.
    pub max_open_files: Option<u64>,
    /// Maximum writable file size (`RLIMIT_FSIZE`) when [`WorkspaceAccessMode::ReadWrite`] is active.
    pub write_max_file_size_bytes: u64,
    /// Maximum AST recursion depth in the pure-Rust expression evaluator.
    pub expr_max_ast_depth: usize,
    /// Maximum evaluation step count per call in the pure-Rust expression evaluator.
    pub expr_max_steps: usize,
    /// Maximum array/object length in the pure-Rust expression evaluator.
    pub expr_max_collection_len: usize,
    /// Maximum string byte length in the pure-Rust expression evaluator.
    pub expr_max_string_bytes: usize,
}

impl Default for EvalLimits {
    fn default() -> Self {
        Self {
            default_timeout_ms: DEFAULT_TIMEOUT_MS,
            max_timeout_ms: HARD_MAX_TIMEOUT_MS,
            startup_timeout_ms: DEFAULT_STARTUP_TIMEOUT_MS,
            default_max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_output_bytes_cap: HARD_MAX_OUTPUT_BYTES,
            max_code_bytes: DEFAULT_MAX_CODE_BYTES,
            max_read_file_bytes: DEFAULT_MAX_READ_FILE_BYTES,
            max_active_kernels: DEFAULT_MAX_ACTIVE_KERNELS,
            python_max_address_space_bytes: Some(DEFAULT_PYTHON_MAX_ADDRESS_SPACE_BYTES),
            js_max_address_space_bytes: None,
            js_max_old_space_mb: DEFAULT_JS_MAX_OLD_SPACE_MB,
            max_cpu_seconds: Some(DEFAULT_MAX_CPU_SECONDS),
            max_open_files: Some(DEFAULT_MAX_OPEN_FILES),
            write_max_file_size_bytes: DEFAULT_WRITE_MAX_FILE_SIZE_BYTES,
            expr_max_ast_depth: DEFAULT_EXPR_MAX_AST_DEPTH,
            expr_max_steps: DEFAULT_EXPR_MAX_STEPS,
            expr_max_collection_len: DEFAULT_EXPR_MAX_COLLECTION_LEN,
            expr_max_string_bytes: DEFAULT_EXPR_MAX_STRING_BYTES,
        }
    }
}

impl EvalLimits {
    /// Validate and clamp configured limits fail-closed.
    pub fn validate(&self) -> Result<(), EvalError> {
        if self.default_timeout_ms == 0 || self.max_timeout_ms == 0 {
            return Err(EvalError::InvalidArgument(
                "eval timeouts must be >= 1ms".to_owned(),
            ));
        }
        if self.max_timeout_ms > HARD_MAX_TIMEOUT_MS {
            return Err(EvalError::InvalidArgument(format!(
                "max_timeout_ms ({}) exceeds hard cap ({HARD_MAX_TIMEOUT_MS})",
                self.max_timeout_ms
            )));
        }
        if self.default_timeout_ms > self.max_timeout_ms {
            return Err(EvalError::InvalidArgument(
                "default_timeout_ms must not exceed max_timeout_ms".to_owned(),
            ));
        }
        if self.startup_timeout_ms == 0 || self.startup_timeout_ms > HARD_MAX_TIMEOUT_MS {
            return Err(EvalError::InvalidArgument(format!(
                "startup_timeout_ms must be within 1..={HARD_MAX_TIMEOUT_MS}"
            )));
        }
        if self.default_max_output_bytes == 0
            || self.max_output_bytes_cap == 0
            || self.max_output_bytes_cap > HARD_MAX_OUTPUT_BYTES
            || self.default_max_output_bytes > self.max_output_bytes_cap
        {
            return Err(EvalError::InvalidArgument(format!(
                "output limits must satisfy 1 <= default_max_output_bytes <= max_output_bytes_cap <= {HARD_MAX_OUTPUT_BYTES}"
            )));
        }
        if self.max_code_bytes == 0 || self.max_code_bytes > HARD_MAX_CODE_BYTES {
            return Err(EvalError::InvalidArgument(format!(
                "max_code_bytes must be within 1..={HARD_MAX_CODE_BYTES}"
            )));
        }
        if self.max_read_file_bytes == 0 || self.max_read_file_bytes > HARD_MAX_READ_FILE_BYTES {
            return Err(EvalError::InvalidArgument(format!(
                "max_read_file_bytes must be within 1..={HARD_MAX_READ_FILE_BYTES}"
            )));
        }
        if self.max_active_kernels == 0 || self.max_active_kernels > HARD_MAX_ACTIVE_KERNELS {
            return Err(EvalError::InvalidArgument(format!(
                "max_active_kernels must be within 1..={HARD_MAX_ACTIVE_KERNELS}"
            )));
        }
        if self.expr_max_ast_depth == 0
            || self.expr_max_steps == 0
            || self.expr_max_collection_len == 0
            || self.expr_max_string_bytes == 0
        {
            return Err(EvalError::InvalidArgument(
                "expression evaluator bounds must all be >= 1".to_owned(),
            ));
        }
        Ok(())
    }

    /// Resolve a requested cell timeout against configured default and maximum bounds.
    pub fn resolve_timeout_ms(&self, requested: Option<u64>) -> Result<u64, EvalError> {
        match requested {
            None => Ok(self.default_timeout_ms),
            Some(0) => Err(EvalError::InvalidArgument(
                "timeout_ms must be >= 1".to_owned(),
            )),
            Some(ms) => Ok(ms.min(self.max_timeout_ms)),
        }
    }

    /// Resolve a requested output cap against configured default and maximum bounds.
    pub fn resolve_output_bytes(&self, requested: Option<usize>) -> Result<usize, EvalError> {
        match requested {
            None => Ok(self.default_max_output_bytes),
            Some(0) => Err(EvalError::InvalidArgument(
                "max_output_bytes must be >= 1".to_owned(),
            )),
            Some(bytes) => Ok(bytes.min(self.max_output_bytes_cap)),
        }
    }
}

/// Configuration for [`crate::EvalKernelManager`] and [`crate::EvalTool`].
///
/// Custom `Debug` implementation redacts `extra_env` values (`CS-54`/`CS-56`).
#[derive(Clone, PartialEq, Eq)]
pub struct EvalConfig {
    /// Workspace root directory visible to confined kernels and `oms_read`/`oms_json`.
    pub workspace_dir: PathBuf,
    /// Non-empty authorization domain identifier bound to OS confinement policies (RFC-0001 B5).
    pub authorization_domain_id: String,
    /// Filesystem write access inside `workspace_dir` (default: [`WorkspaceAccessMode::ReadOnly`]).
    pub workspace_access: WorkspaceAccessMode,
    /// Network socket access (default: [`NetworkAccessMode::Disabled`]).
    pub network_access: NetworkAccessMode,
    /// Policy when a host interpreter for Python/JavaScript is not installed.
    pub missing_interpreter_policy: MissingInterpreterPolicy,
    /// Optional explicit Python 3 interpreter path (auto-discovered on safe PATH if `None`).
    pub python_interpreter: Option<PathBuf>,
    /// Optional explicit Node.js interpreter path (auto-discovered on safe PATH if `None`).
    pub javascript_interpreter: Option<PathBuf>,
    /// Optional non-secret environment variables passed through strict secret/preload scrubbing.
    pub extra_env: Vec<(String, String)>,
    /// Resource and timeout bounds.
    pub limits: EvalLimits,
}

impl EvalConfig {
    /// Construct a secure default configuration confined read-only to `workspace_dir` with network disabled.
    pub fn new(workspace_dir: impl Into<PathBuf>) -> Self {
        Self {
            workspace_dir: workspace_dir.into(),
            authorization_domain_id: DEFAULT_AUTHORIZATION_DOMAIN_ID.to_owned(),
            workspace_access: WorkspaceAccessMode::ReadOnly,
            network_access: NetworkAccessMode::Disabled,
            missing_interpreter_policy: MissingInterpreterPolicy::FailClosed,
            python_interpreter: None,
            javascript_interpreter: None,
            extra_env: Vec::new(),
            limits: EvalLimits::default(),
        }
    }

    /// Override the confinement authorization domain identifier.
    pub fn with_authorization_domain_id(mut self, domain_id: impl Into<String>) -> Self {
        self.authorization_domain_id = domain_id.into();
        self
    }

    /// Configure workspace access mode (`ReadOnly` by default).
    pub fn with_workspace_access(mut self, mode: WorkspaceAccessMode) -> Self {
        self.workspace_access = mode;
        self
    }

    /// Configure network access mode (`Disabled` by default).
    pub fn with_network_access(mut self, mode: NetworkAccessMode) -> Self {
        self.network_access = mode;
        self
    }

    /// Configure fallback behavior when a host interpreter is absent.
    pub fn with_missing_interpreter_policy(mut self, policy: MissingInterpreterPolicy) -> Self {
        self.missing_interpreter_policy = policy;
        self
    }

    /// Set an explicit Python 3 executable path.
    pub fn with_python_interpreter(mut self, path: impl Into<PathBuf>) -> Self {
        self.python_interpreter = Some(path.into());
        self
    }

    /// Set an explicit Node.js executable path.
    pub fn with_javascript_interpreter(mut self, path: impl Into<PathBuf>) -> Self {
        self.javascript_interpreter = Some(path.into());
        self
    }

    /// Supply additional environment variable candidates (subject to R19 secret & loader scrubbing).
    pub fn with_extra_env(mut self, env: impl IntoIterator<Item = (String, String)>) -> Self {
        self.extra_env.extend(env);
        self
    }

    /// Override resource and timeout limits.
    pub fn with_limits(mut self, limits: EvalLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Validate configuration invariants fail-closed.
    pub fn validate(&self) -> Result<(), EvalError> {
        if self.authorization_domain_id.trim().is_empty() {
            return Err(EvalError::InvalidArgument(
                "authorization_domain_id must not be empty".to_owned(),
            ));
        }
        self.limits.validate()
    }
}

impl fmt::Debug for EvalConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_env_keys: Vec<&str> =
            self.extra_env.iter().map(|(key, _)| key.as_str()).collect();
        formatter
            .debug_struct("EvalConfig")
            .field("workspace_dir", &self.workspace_dir)
            .field("authorization_domain_id", &self.authorization_domain_id)
            .field("workspace_access", &self.workspace_access)
            .field("network_access", &self.network_access)
            .field(
                "missing_interpreter_policy",
                &self.missing_interpreter_policy,
            )
            .field("python_interpreter", &self.python_interpreter)
            .field("javascript_interpreter", &self.javascript_interpreter)
            .field("extra_env_keys", &redacted_env_keys)
            .field("limits", &self.limits)
            .finish()
    }
}

/// Request to evaluate one cell in a session-scoped kernel or the pure-Rust expression evaluator.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalRequest {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub language: EvalLanguage,
    pub code: String,
    pub timeout_ms: Option<u64>,
    pub max_output_bytes: Option<usize>,
    pub reset: bool,
    pub bindings: Option<BTreeMap<String, serde_json::Value>>,
}

impl EvalRequest {
    /// Construct a minimal evaluation request for a session and branch.
    pub fn new(
        session_id: SessionId,
        branch_id: BranchId,
        language: EvalLanguage,
        code: impl Into<String>,
    ) -> Self {
        Self {
            session_id,
            branch_id,
            language,
            code: code.into(),
            timeout_ms: None,
            max_output_bytes: None,
            reset: false,
            bindings: None,
        }
    }

    /// Set a per-cell timeout override in milliseconds.
    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Set a per-cell combined output cap override in bytes.
    pub const fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = Some(max_output_bytes);
        self
    }

    /// Reset the target kernel state prior to running this cell.
    pub const fn with_reset(mut self, reset: bool) -> Self {
        self.reset = reset;
        self
    }

    /// Supply structured JSON bindings exposed to the evaluated cell.
    pub fn with_bindings(mut self, bindings: BTreeMap<String, serde_json::Value>) -> Self {
        self.bindings = Some(bindings);
        self
    }
}

/// Runtime exception details captured from a cell that raised an error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalExecutionError {
    pub ename: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub traceback: Vec<String>,
}

/// Terminal execution status for a completed cell.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EvalExecutionStatus {
    /// Cell completed cleanly.
    Ok,
    /// Cell raised a language runtime or syntax error.
    RuntimeError(EvalExecutionError),
    /// Cell exceeded its wall-clock deadline and its kernel process tree was terminated.
    TimedOut { timeout_ms: u64 },
}

/// Structured result returned by [`crate::EvalKernelManager::execute`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalOutcome {
    pub language: EvalLanguage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_id: Option<KernelId>,
    pub cell_id: CellId,
    pub execution_count: u64,
    pub status: EvalExecutionStatus,
    pub stdout: String,
    pub stderr: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_repr: Option<String>,
    pub truncated: bool,
    pub restarted: bool,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confinement_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scrubbed_env_keys: Vec<String>,
}

impl EvalOutcome {
    /// Returns `true` when the cell ended with a runtime error or timeout.
    pub const fn is_error(&self) -> bool {
        !matches!(self.status, EvalExecutionStatus::Ok)
    }

    /// Returns `true` when the cell hit its wall-clock timeout.
    pub const fn timed_out(&self) -> bool {
        matches!(self.status, EvalExecutionStatus::TimedOut { .. })
    }
}

/// Probe report describing whether a language runtime can execute on this host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageAvailability {
    pub language: EvalLanguage,
    pub available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpreter_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confinement_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}
