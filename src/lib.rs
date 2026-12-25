//! `oms-tool-eval` — Confined stateful Python/JavaScript `eval` kernels and always-available
//! pure-Rust sandboxed expression evaluator for OMS (`P1-23`, RFC-0001 §4.3, §4.4 Slot 3, R19).
//!
//! # Security Guarantees
//! - `#![forbid(unsafe_code)]` (`CS-15`, `CS-64`).
//! - **Fail-Closed OS Confinement**: Every external Python or JavaScript kernel subprocess spawns
//!   strictly through [`oms_confinement::spawn_confined`] with workspace-confined filesystem
//!   visibility (explicit `.with_read_only_path(...)` on the workspace root for macOS Seatbelt
//!   `getcwd()`), network disabled by default, subprocess creation denied, and bounded kernel
//!   `rlimits` plus wall-clock cell timeouts that kill the entire process tree.
//! - **Secret Environment Scrubbing (`R19`, `CS-54`)**: Kernels start from an empty allowlist-only
//!   environment, never inheriting host secrets, and scrub secret names/values and dynamic loader
//!   hooks with redacted `Debug` representations.
//! - **Nonced JSON Sentinel Framing**: Session sentinels travel strictly over private stdin and
//!   combine with per-cell 128-bit cryptographic nonces to prevent printed JSON/sentinel spoofing.
//! - **Always-Available Pure-Rust Sandbox (`expr`)**: Cross-platform arithmetic, JSON, string, and
//!   workspace-confined `oms_read`/`oms_json` evaluation via [`oms_platform_fs_safe::ConfinedRoot`]
//!   with zero external interpreters or subprocesses.

#![forbid(unsafe_code)]
#![warn(clippy::arithmetic_side_effects)]

pub mod confinement;
pub mod env_sanitize;
pub mod error;
pub mod expr;
pub mod framing;
mod kernel;
pub mod manager;
pub mod output;
mod runners;
pub mod tool;
pub mod types;

use std::sync::Arc;

pub use confinement::{build_confinement_policy, probe_language_availability, resolve_interpreter};
pub use env_sanitize::{
    SanitizedEnv, SanitizedEnvSpec, build_sanitized_env, is_code_loading_env_name,
    is_sandbox_protected_env_name, is_secret_env_name, looks_like_secret_value,
};
pub use error::EvalError;
pub use expr::{
    ExprEvalOutput, ExprSessionState, ExprValue, MAX_SESSION_BINDINGS, evaluate_expression_cell,
};
pub use framing::{
    CellNonce, ClassifiedLine, KernelOutboundFrame, SessionSentinel, classify_stdout_line,
    validate_done_frame,
};
pub use manager::EvalKernelManager;
use oms_contracts::{ContractSlot, TrustClass};
use oms_sdk::{RpcToolServer, default_handshake_info};
use oms_wire::{WireLimits, proto::HandshakeInfo};
pub use output::{
    BoundedOutputBuffer, TRUNCATION_NOTICE, truncate_utf8_bytes, truncate_with_notice,
};
pub use tool::{
    EVAL_NODE_PROGRAM_HANDLE, EVAL_PYTHON_PROGRAM_HANDLE, EVAL_TOOL_ID, EvalTool,
    WORKSPACE_ROOT_HANDLE,
};
pub use types::{
    CellId, DEFAULT_AUTHORIZATION_DOMAIN_ID, DEFAULT_EXPR_MAX_AST_DEPTH,
    DEFAULT_EXPR_MAX_COLLECTION_LEN, DEFAULT_EXPR_MAX_STEPS, DEFAULT_EXPR_MAX_STRING_BYTES,
    DEFAULT_JS_MAX_OLD_SPACE_MB, DEFAULT_MAX_ACTIVE_KERNELS, DEFAULT_MAX_CODE_BYTES,
    DEFAULT_MAX_CPU_SECONDS, DEFAULT_MAX_OPEN_FILES, DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_READ_FILE_BYTES, DEFAULT_PYTHON_MAX_ADDRESS_SPACE_BYTES,
    DEFAULT_STARTUP_TIMEOUT_MS, DEFAULT_TIMEOUT_MS, DEFAULT_WRITE_MAX_FILE_SIZE_BYTES, EvalConfig,
    EvalExecutionError, EvalExecutionStatus, EvalLanguage, EvalLimits, EvalOutcome, EvalRequest,
    EvalSessionKey, HARD_MAX_ACTIVE_KERNELS, HARD_MAX_CODE_BYTES, HARD_MAX_OUTPUT_BYTES,
    HARD_MAX_READ_FILE_BYTES, HARD_MAX_TIMEOUT_MS, KernelId, LanguageAvailability,
    MissingInterpreterPolicy, NetworkAccessMode, WorkspaceAccessMode,
};

/// Canonical OMS module identifier advertised in `oms-module.toml` and RPC `Hello`.
pub const MODULE_ID: &str = "oms/tool-eval";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-tool-eval`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Embedded `oms-module.toml` manifest for this opt-in tool module.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}

/// Build the RPC [`HandshakeInfo`] advertised by `oms-tool-eval`.
pub fn handshake_info(limits: &WireLimits) -> HandshakeInfo {
    default_handshake_info(
        MODULE_ID,
        MODULE_VERSION,
        TrustClass::ConfinedNative,
        &[ContractSlot::Tool],
        limits,
    )
}

/// Build a ready-to-serve [`RpcToolServer`] hosting [`EvalTool`].
pub fn build_rpc_server(eval_tool: Arc<EvalTool>) -> RpcToolServer {
    let limits = WireLimits::default();
    RpcToolServer::new(handshake_info(&limits))
        .with_limits(limits)
        .with_tool(eval_tool)
}
