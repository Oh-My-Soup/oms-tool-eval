//! Structured errors for `oms-tool-eval` with fail-closed mapping to [`oms_sdk::SdkError`].

use std::path::PathBuf;

use oms_sdk::SdkError;
use thiserror::Error;

use crate::types::EvalLanguage;

/// Errors produced while configuring, spawning, or executing confined evaluation kernels.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EvalError {
    /// Caller supplied malformed, empty, or out-of-bounds input arguments.
    #[error("invalid eval argument: {0}")]
    InvalidArgument(String),

    /// Configured workspace root does not exist, is not a directory, or failed canonicalization.
    #[error("invalid eval workspace '{}': {reason}", path.display())]
    InvalidWorkspace { path: PathBuf, reason: String },

    /// Execution or requested privilege was denied by capability or security policy.
    #[error("eval capability denied: {0}")]
    CapabilityDenied(String),

    /// Requested host interpreter (`python3` / `node`) could not be found or verified.
    #[error("{language} interpreter unavailable: {reason}")]
    InterpreterUnavailable {
        language: EvalLanguage,
        reason: String,
    },

    /// OS confinement failed or is unsupported for the requested policy (fail closed).
    #[error("eval confinement failed: {reason}")]
    ConfinementFailed { reason: String },

    /// Confined kernel subprocess failed to start or complete its ready handshake.
    #[error("failed starting {language} eval kernel: {reason}")]
    KernelStartFailed {
        language: EvalLanguage,
        reason: String,
    },

    /// Kernel violated the nonced JSON sentinel framing protocol or exited unexpectedly.
    #[error("eval kernel protocol violation: {reason}")]
    KernelProtocolViolation { reason: String },

    /// Cell execution exceeded its wall-clock deadline and the kernel process tree was killed.
    #[error("eval execution timed out after {timeout_ms}ms")]
    ExecutionTimedOut { timeout_ms: u64 },

    /// Cooperative cancellation interrupted the call and tore down the kernel if needed.
    #[error("eval execution cancelled: {0}")]
    Cancelled(String),

    /// Pure-Rust sandboxed expression syntax, type, or runtime evaluation error.
    #[error("expression evaluation error: {0}")]
    ExpressionError(String),

    /// Configured resource bound (active kernels, output cap, AST depth, step budget) exceeded.
    #[error("eval resource limit exceeded: {reason}")]
    ResourceLimitExceeded { reason: String },

    /// Underlying filesystem or IPC I/O failure (message carries context only, never secrets).
    #[error("eval I/O error during {context}: {message}")]
    Io {
        context: &'static str,
        message: String,
    },
}

impl From<EvalError> for SdkError {
    fn from(error: EvalError) -> Self {
        match error {
            EvalError::InvalidArgument(msg)
            | EvalError::InvalidWorkspace { reason: msg, .. }
            | EvalError::ExpressionError(msg) => Self::InvalidArgument(msg),
            EvalError::CapabilityDenied(msg) | EvalError::ConfinementFailed { reason: msg } => {
                Self::CapabilityDenied(msg)
            }
            EvalError::InterpreterUnavailable { language, reason } => {
                Self::NotFound(format!("{language} interpreter unavailable: {reason}"))
            }
            EvalError::ExecutionTimedOut { timeout_ms } => {
                Self::TimedOut(format!("eval execution timed out after {timeout_ms}ms"))
            }
            EvalError::Cancelled(msg) => Self::Cancelled(msg),
            EvalError::KernelStartFailed { language, reason } => {
                Self::Internal(format!("failed starting {language} eval kernel: {reason}"))
            }
            EvalError::KernelProtocolViolation { reason }
            | EvalError::ResourceLimitExceeded { reason } => Self::Internal(reason),
            EvalError::Io { context, message } => {
                Self::Internal(format!("eval I/O error during {context}: {message}"))
            }
        }
    }
}
