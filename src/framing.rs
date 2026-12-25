//! Cryptographically nonced JSON sentinel framing for persistent eval kernels.
//!
//! Prevents prompt/output spoofing where evaluated user code prints fake JSON control lines:
//! - Each kernel session receives a fresh 128-bit cryptographic [`SessionSentinel`] over its
//!   private stdin init handshake (never in `argv`, environment variables, or user globals).
//! - Each cell evaluation carries a fresh 128-bit [`CellNonce`] that MUST match in the runner's
//!   `done` frame alongside the expected [`CellId`].
//! - Any stdout line lacking the exact session sentinel prefix is treated strictly as untrusted
//!   user stdout rather than a protocol control frame.

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};

use crate::{
    error::EvalError,
    types::{CellId, EvalExecutionError},
};

const NONCE_BYTES: usize = 16;
const SENTINEL_PREFIX: &str = "__OMS_EVAL_FRAME_";
const SENTINEL_SUFFIX: &str = "__";

/// Per-kernel cryptographic sentinel token framing control lines from the subprocess.
///
/// Redacts the raw token in [`fmt::Debug`] so it never leaks to diagnostic logs (`CS-54`).
#[derive(Clone, PartialEq, Eq)]
pub struct SessionSentinel(String);

impl SessionSentinel {
    /// Generate a fresh 128-bit cryptographically random session sentinel.
    pub fn generate() -> Result<Self, EvalError> {
        let hex = random_hex_128()?;
        Ok(Self(format!("{SENTINEL_PREFIX}{hex}{SENTINEL_SUFFIX}")))
    }

    /// Borrow the exact sentinel wire marker (used only when encoding the private stdin handshake
    /// and matching incoming frame prefixes).
    pub(crate) fn as_marker(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SessionSentinel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SessionSentinel(<redacted>)")
    }
}

/// Per-cell 128-bit cryptographic nonce echoed in the runner's completion frame.
#[derive(Clone, PartialEq, Eq)]
pub struct CellNonce(String);

impl CellNonce {
    /// Generate a fresh 128-bit cryptographically random cell nonce.
    pub fn generate() -> Result<Self, EvalError> {
        Ok(Self(random_hex_128()?))
    }

    /// Borrow the raw hex nonce string for framing and constant-time equality checking.
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    /// Constant-time comparison against a received nonce string.
    pub fn constant_time_eq(&self, candidate: &str) -> bool {
        let left = self.0.as_bytes();
        let right = candidate.as_bytes();
        if left.len() != right.len() {
            return false;
        }
        let mut diff: u8 = 0;
        for (lhs, rhs) in left.iter().zip(right.iter()) {
            diff |= lhs ^ rhs;
        }
        diff == 0
    }
}

impl fmt::Debug for CellNonce {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("CellNonce(<redacted>)")
    }
}

/// Inbound JSON request written by the host to the confined kernel's private stdin.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum KernelInboundFrame<'frame> {
    Init {
        sentinel: &'frame str,
        workspace: &'frame str,
        max_read_bytes: usize,
        max_output_bytes: usize,
    },
    Exec {
        id: u64,
        nonce: &'frame str,
        code: &'frame str,
        max_output_bytes: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        bindings: Option<&'frame BTreeMap<String, serde_json::Value>>,
    },
    Reset {
        id: u64,
        nonce: &'frame str,
    },
    Exit,
}

/// Outbound JSON control payload emitted by the kernel after its session sentinel prefix.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum KernelOutboundFrame {
    Ready {
        runtime: String,
        #[serde(default)]
        version: String,
    },
    Done {
        id: u64,
        nonce: String,
        status: String,
        #[serde(default)]
        execution_count: u64,
        #[serde(default)]
        stdout: String,
        #[serde(default)]
        stderr: String,
        #[serde(default)]
        truncated: bool,
        #[serde(default)]
        result: Option<serde_json::Value>,
        #[serde(default)]
        result_repr: Option<String>,
        #[serde(default)]
        error: Option<EvalExecutionError>,
    },
}

/// Result of classifying a single raw line read from a confined kernel's stdout stream.
#[derive(Debug, Clone, PartialEq)]
pub enum ClassifiedLine {
    /// Authenticated protocol frame carrying the exact session sentinel prefix.
    Frame(Box<KernelOutboundFrame>),
    /// Untrusted plain text written by user code (including spoofed JSON or bad sentinel lines).
    UntrustedStdout(String),
}

/// Parse one raw stdout line against `sentinel`.
///
/// Any line without `sentinel` is classified as [`ClassifiedLine::UntrustedStdout`]. If a line
/// embeds `sentinel` mid-line or carries the session sentinel prefix with malformed framing/JSON,
/// this fails closed with [`EvalError::KernelProtocolViolation`] so the cryptographic sentinel
/// and cell nonce can never leak into captured user stdout.
pub fn classify_stdout_line(
    line: &str,
    sentinel: &SessionSentinel,
) -> Result<ClassifiedLine, EvalError> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let Some(rest) = trimmed.strip_prefix(sentinel.as_marker()) else {
        if line.contains(sentinel.as_marker()) {
            return Err(EvalError::KernelProtocolViolation {
                reason: "session sentinel appeared inside untrusted stdout line".to_owned(),
            });
        }
        return Ok(ClassifiedLine::UntrustedStdout(line.to_owned()));
    };
    let Some(json_payload) = rest.strip_prefix(' ') else {
        return Err(EvalError::KernelProtocolViolation {
            reason: "malformed session sentinel frame delimiter".to_owned(),
        });
    };
    let frame: KernelOutboundFrame =
        serde_json::from_str(json_payload).map_err(|error| EvalError::KernelProtocolViolation {
            reason: format!("malformed sentinel control frame JSON: {error}"),
        })?;
    Ok(ClassifiedLine::Frame(Box::new(frame)))
}

/// Verify that a `Done` frame matches the active `expected_cell_id` and `expected_nonce`.
///
/// Returns `Ok(true)` if the frame legitimately terminates the active cell, or fails closed on
/// spoofed/mismatched `id` or `nonce`.
pub fn validate_done_frame(
    frame: &KernelOutboundFrame,
    expected_cell_id: CellId,
    expected_nonce: &CellNonce,
) -> Result<(), EvalError> {
    match frame {
        KernelOutboundFrame::Done { id, nonce, .. } => {
            if *id != expected_cell_id.as_u64() {
                return Err(EvalError::KernelProtocolViolation {
                    reason: format!(
                        "mismatched cell id in done frame: expected {}, received {id}",
                        expected_cell_id.as_u64()
                    ),
                });
            }
            if !expected_nonce.constant_time_eq(nonce) {
                return Err(EvalError::KernelProtocolViolation {
                    reason: "mismatched cell nonce in done frame (possible frame spoofing)"
                        .to_owned(),
                });
            }
            Ok(())
        }
        KernelOutboundFrame::Ready { .. } => Err(EvalError::KernelProtocolViolation {
            reason: "unexpected ready frame received while awaiting cell completion".to_owned(),
        }),
    }
}

/// Encode an inbound frame as a single NDJSON line terminated with `\n`.
pub(crate) fn encode_inbound_frame(frame: &KernelInboundFrame<'_>) -> Result<String, EvalError> {
    let mut encoded =
        serde_json::to_string(frame).map_err(|error| EvalError::KernelProtocolViolation {
            reason: format!("failed serializing inbound kernel frame: {error}"),
        })?;
    encoded.push('\n');
    Ok(encoded)
}

fn random_hex_128() -> Result<String, EvalError> {
    let mut bytes = [0u8; NONCE_BYTES];
    getrandom::fill(&mut bytes).map_err(|error| EvalError::Io {
        context: "generating cryptographic sentinel nonce",
        message: error.to_string(),
    })?;
    Ok(encode_hex(&bytes))
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        let high = usize::from(byte >> 4);
        let low = usize::from(byte & 0x0f);
        if let Some(hi_char) = HEX_DIGITS.get(high) {
            out.push(char::from(*hi_char));
        }
        if let Some(lo_char) = HEX_DIGITS.get(low) {
            out.push(char::from(*lo_char));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_stdout_line_fails_closed_when_real_sentinel_appears_midline_or_malformed() {
        let sentinel = SessionSentinel::generate().unwrap();
        let marker = sentinel.as_marker();
        let payload =
            r#"{"type":"done","id":1,"nonce":"0123456789abcdef0123456789abcdef","status":"ok"}"#;

        let midline = format!("unterminated-prefix{marker} {payload}\n");
        let midline_err = classify_stdout_line(&midline, &sentinel).unwrap_err();
        assert!(matches!(
            midline_err,
            EvalError::KernelProtocolViolation { .. }
        ));
        assert!(!midline_err.to_string().contains(marker));

        let bad_delim = format!("{marker}{payload}\n");
        let bad_delim_err = classify_stdout_line(&bad_delim, &sentinel).unwrap_err();
        assert!(matches!(
            bad_delim_err,
            EvalError::KernelProtocolViolation { .. }
        ));
        assert!(!bad_delim_err.to_string().contains(marker));

        let valid = format!("{marker} {payload}\n");
        let parsed = classify_stdout_line(&valid, &sentinel).unwrap();
        assert!(matches!(parsed, ClassifiedLine::Frame(_)));
    }
}
