//! Individual OS-confined persistent Python/JavaScript kernel subprocess lifecycle.

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use oms_confinement::{ConfinedChild, spawn_confined};
use oms_sdk::CancelSignal;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{ChildStderr, ChildStdin, ChildStdout},
    task::JoinHandle,
    time::timeout,
};

use crate::{
    confinement::{PreparedKernelConfinement, map_confinement_error, prepare_kernel_confinement},
    error::EvalError,
    framing::{
        CellNonce, ClassifiedLine, KernelInboundFrame, KernelOutboundFrame, SessionSentinel,
        classify_stdout_line, encode_inbound_frame, validate_done_frame,
    },
    output::{BoundedOutputBuffer, json_value_fits_within_bytes, truncate_with_notice},
    types::{
        CellId, EvalConfig, EvalExecutionError, EvalExecutionStatus, EvalLanguage, EvalOutcome,
        KernelId,
    },
};

const MAX_STDERR_CAPTURE_BYTES: usize = 32 * 1024;
const SHUTDOWN_GRACE_MS: u64 = 300;
const MAX_FRAME_LINE_MULTIPLIER: usize = 24;
const MAX_FRAME_LINE_OVERHEAD_BYTES: usize = 128 * 1024;
const HARD_MAX_FRAME_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Parameters for dispatching one evaluated cell to a live [`ConfinedKernelProcess`].
pub(crate) struct CellDispatch<'cell> {
    pub(crate) cell_id: CellId,
    pub(crate) code: &'cell str,
    pub(crate) timeout_ms: u64,
    pub(crate) max_output_bytes: usize,
    pub(crate) bindings: Option<&'cell BTreeMap<String, serde_json::Value>>,
    pub(crate) restarted: bool,
    pub(crate) cancel: CancelSignal,
}

/// A live OS-confined Python or JavaScript persistent kernel subprocess.
///
/// Dropping this handle immediately terminates the confined process tree via
/// [`ConfinedChild::start_kill_tree`] and removes ephemeral sandbox directories.
pub(crate) struct ConfinedKernelProcess {
    kernel_id: KernelId,
    language: EvalLanguage,
    child: ConfinedChild,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    raw_stderr: Arc<Mutex<BoundedOutputBuffer>>,
    stderr_task: JoinHandle<()>,
    sentinel: SessionSentinel,
    confinement_backend: String,
    scrubbed_env_keys: Vec<String>,
    execution_count: u64,
    alive: bool,
    confinement: PreparedKernelConfinement,
}

impl ConfinedKernelProcess {
    /// Spawn a new OS-confined persistent kernel and complete its nonced `init`/`ready` handshake.
    pub(crate) async fn spawn(
        kernel_id: KernelId,
        language: EvalLanguage,
        config: &EvalConfig,
        canonical_workspace: &Path,
    ) -> Result<Self, EvalError> {
        let prepared = prepare_kernel_confinement(config, language, canonical_workspace)?;
        let mut child = spawn_confined(&prepared.policy, &prepared.args)
            .map_err(|error| map_confinement_error(&error))?;

        let confinement_backend = format!("{:?}", child.applied_confinement().backend);
        let scrubbed_env_keys = prepared.sanitized_env.scrubbed_keys().to_vec();

        let Some(stdin) = child.take_stdin() else {
            drop(child.start_kill_tree());
            return Err(EvalError::KernelStartFailed {
                language,
                reason: "confined child stdin pipe missing".to_owned(),
            });
        };
        let Some(stdout) = child.take_stdout() else {
            drop(child.start_kill_tree());
            return Err(EvalError::KernelStartFailed {
                language,
                reason: "confined child stdout pipe missing".to_owned(),
            });
        };
        let raw_stderr = Arc::new(Mutex::new(BoundedOutputBuffer::new(
            MAX_STDERR_CAPTURE_BYTES,
        )));
        let stderr_task = match child.take_stderr() {
            Some(stderr) => spawn_stderr_drain(stderr, Arc::clone(&raw_stderr)),
            None => tokio::spawn(async {}),
        };

        let sentinel = SessionSentinel::generate()?;
        let mut process = Self {
            kernel_id,
            language,
            child,
            stdin,
            stdout: BufReader::new(stdout),
            raw_stderr,
            stderr_task,
            sentinel,
            confinement_backend,
            scrubbed_env_keys,
            execution_count: 0,
            alive: true,
            confinement: prepared,
        };

        if let Err(error) = process.perform_handshake(config).await {
            process.kill_now().await;
            return Err(error);
        }
        Ok(process)
    }

    pub(crate) const fn is_alive(&self) -> bool {
        self.alive
    }

    pub(crate) fn child_pid(&self) -> Option<u32> {
        self.child.id()
    }

    /// Execute one code cell inside the persistent kernel under strict timeout and cancellation.
    pub(crate) async fn execute_cell(
        &mut self,
        dispatch: CellDispatch<'_>,
    ) -> Result<EvalOutcome, EvalError> {
        let CellDispatch {
            cell_id,
            code,
            timeout_ms,
            max_output_bytes,
            bindings,
            restarted,
            mut cancel,
        } = dispatch;
        if !self.alive {
            return Err(EvalError::KernelProtocolViolation {
                reason: "cannot execute cell on terminated kernel".to_owned(),
            });
        }

        let started = Instant::now();
        let nonce = CellNonce::generate()?;
        let frame = KernelInboundFrame::Exec {
            id: cell_id.as_u64(),
            nonce: nonce.as_str(),
            code,
            max_output_bytes,
            bindings,
        };
        let encoded = encode_inbound_frame(&frame)?;
        if let Err(error) = self.write_inbound_line(&encoded).await {
            self.kill_now().await;
            return Err(error);
        }

        let mut raw_stdout = BoundedOutputBuffer::new(max_output_bytes);
        let mut pending_newline = false;
        let max_line_bytes = compute_max_frame_line_bytes(max_output_bytes);
        let deadline = Duration::from_millis(timeout_ms);

        let outcome = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                self.kill_now().await;
                return Err(EvalError::Cancelled("eval cell cancelled; kernel process tree killed".to_owned()));
            }
            wait_res = timeout(
                deadline,
                self.await_done_frame(
                    cell_id,
                    &nonce,
                    max_line_bytes,
                    &mut raw_stdout,
                    &mut pending_newline,
                ),
            ) => wait_res,
        };

        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        match outcome {
            Err(_elapsed) => {
                self.kill_now().await;
                if pending_newline {
                    raw_stdout.push_str("\n");
                }
                let (partial_stdout, stdout_trunc) = raw_stdout.into_parts();
                let (partial_stderr, stderr_trunc) = self.take_raw_stderr(max_output_bytes);
                Ok(EvalOutcome {
                    language: self.language,
                    kernel_id: Some(self.kernel_id),
                    cell_id,
                    execution_count: self.execution_count,
                    status: EvalExecutionStatus::TimedOut { timeout_ms },
                    stdout: partial_stdout,
                    stderr: partial_stderr,
                    result: None,
                    result_repr: None,
                    truncated: stdout_trunc || stderr_trunc,
                    restarted,
                    duration_ms,
                    confinement_backend: Some(self.confinement_backend.clone()),
                    scrubbed_env_keys: self.scrubbed_env_keys.clone(),
                })
            }
            Ok(Err(error)) => {
                self.kill_now().await;
                Err(error)
            }
            Ok(Ok(done_frame)) => Ok(self.build_outcome_from_done(
                done_frame,
                cell_id,
                max_output_bytes,
                restarted,
                duration_ms,
                raw_stdout,
            )),
        }
    }

    /// Attempt a graceful `exit` message followed by guaranteed process-tree termination.
    pub(crate) async fn shutdown(&mut self) {
        if !self.alive {
            return;
        }
        if let Ok(encoded) = encode_inbound_frame(&KernelInboundFrame::Exit) {
            drop(self.write_inbound_line(&encoded).await);
        }
        let waited = timeout(Duration::from_millis(SHUTDOWN_GRACE_MS), self.child.wait()).await;
        if waited.is_err() {
            drop(self.child.kill_tree().await);
        } else {
            drop(self.child.start_kill_tree());
        }
        self.stderr_task.abort();
        self.alive = false;
    }

    /// Immediately kill the confined process tree and mark the kernel dead.
    pub(crate) async fn kill_now(&mut self) {
        self.alive = false;
        self.stderr_task.abort();
        drop(self.child.kill_tree().await);
    }

    async fn perform_handshake(&mut self, config: &EvalConfig) -> Result<(), EvalError> {
        let workspace_text = self.confinement.canonical_workspace.to_string_lossy();
        let init_frame = KernelInboundFrame::Init {
            sentinel: self.sentinel.as_marker(),
            workspace: workspace_text.as_ref(),
            max_read_bytes: config.limits.max_read_file_bytes,
            max_output_bytes: config.limits.default_max_output_bytes,
        };
        let encoded = encode_inbound_frame(&init_frame)?;
        self.write_inbound_line(&encoded).await?;

        let deadline = Duration::from_millis(config.limits.startup_timeout_ms);
        let wait_res = timeout(deadline, self.await_ready_frame()).await;
        match wait_res {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => Err(error),
            Err(_) => {
                let stderr_snippet = self.peek_raw_stderr();
                let detail = if stderr_snippet.is_empty() {
                    format!(
                        "timed out after {}ms waiting for kernel ready handshake",
                        config.limits.startup_timeout_ms
                    )
                } else {
                    format!(
                        "timed out after {}ms waiting for ready handshake (stderr: {stderr_snippet})",
                        config.limits.startup_timeout_ms
                    )
                };
                Err(EvalError::KernelStartFailed {
                    language: self.language,
                    reason: detail,
                })
            }
        }
    }

    async fn await_ready_frame(&mut self) -> Result<(), EvalError> {
        let max_line_bytes = MAX_FRAME_LINE_OVERHEAD_BYTES;
        let mut ignored_lines: usize = 0;
        loop {
            let Some(line) = read_line_bounded(&mut self.stdout, max_line_bytes).await? else {
                let stderr_snippet = self.peek_raw_stderr();
                let detail = if stderr_snippet.is_empty() {
                    "kernel exited before emitting ready handshake".to_owned()
                } else {
                    format!("kernel exited before ready handshake (stderr: {stderr_snippet})")
                };
                return Err(EvalError::KernelStartFailed {
                    language: self.language,
                    reason: detail,
                });
            };
            match classify_stdout_line(&line, &self.sentinel)? {
                ClassifiedLine::Frame(frame) => match *frame {
                    KernelOutboundFrame::Ready { .. } => return Ok(()),
                    other @ KernelOutboundFrame::Done { .. } => {
                        return Err(EvalError::KernelStartFailed {
                            language: self.language,
                            reason: format!("unexpected frame before ready: {other:?}"),
                        });
                    }
                },
                ClassifiedLine::UntrustedStdout(text) => {
                    if text != "\n" && text != "\r\n" {
                        ignored_lines = ignored_lines.saturating_add(1);
                    }
                    if ignored_lines > 64 {
                        return Err(EvalError::KernelStartFailed {
                            language: self.language,
                            reason: "excessive unframed output before ready handshake".to_owned(),
                        });
                    }
                }
            }
        }
    }

    async fn await_done_frame(
        &mut self,
        expected_cell_id: CellId,
        expected_nonce: &CellNonce,
        max_line_bytes: usize,
        raw_stdout: &mut BoundedOutputBuffer,
        pending_newline: &mut bool,
    ) -> Result<KernelOutboundFrame, EvalError> {
        loop {
            let Some(line) = read_line_bounded(&mut self.stdout, max_line_bytes).await? else {
                let stderr_snippet = self.peek_raw_stderr();
                let detail = if stderr_snippet.is_empty() {
                    "confined eval kernel terminated unexpectedly before completing cell".to_owned()
                } else {
                    format!(
                        "confined eval kernel terminated unexpectedly (stderr: {stderr_snippet})"
                    )
                };
                return Err(EvalError::KernelProtocolViolation { reason: detail });
            };
            match classify_stdout_line(&line, &self.sentinel)? {
                ClassifiedLine::UntrustedStdout(text) => {
                    if *pending_newline {
                        raw_stdout.push_str("\n");
                        *pending_newline = false;
                    }
                    if let Some(without_nl) = text.strip_suffix('\n') {
                        raw_stdout.push_str(without_nl);
                        *pending_newline = true;
                    } else {
                        raw_stdout.push_str(&text);
                    }
                }
                ClassifiedLine::Frame(frame) => {
                    validate_done_frame(&frame, expected_cell_id, expected_nonce)?;
                    *pending_newline = false;
                    return Ok(*frame);
                }
            }
        }
    }

    fn build_outcome_from_done(
        &mut self,
        frame: KernelOutboundFrame,
        cell_id: CellId,
        max_output_bytes: usize,
        restarted: bool,
        duration_ms: u64,
        raw_stdout: BoundedOutputBuffer,
    ) -> EvalOutcome {
        let KernelOutboundFrame::Done {
            status,
            execution_count,
            stdout,
            stderr,
            truncated,
            result,
            result_repr,
            error,
            ..
        } = frame
        else {
            return EvalOutcome {
                language: self.language,
                kernel_id: Some(self.kernel_id),
                cell_id,
                execution_count: self.execution_count,
                status: EvalExecutionStatus::RuntimeError(EvalExecutionError {
                    ename: "ProtocolError".to_owned(),
                    message: "expected done frame".to_owned(),
                    traceback: Vec::new(),
                }),
                stdout: String::new(),
                stderr: String::new(),
                result: None,
                result_repr: None,
                truncated: false,
                restarted,
                duration_ms,
                confinement_backend: Some(self.confinement_backend.clone()),
                scrubbed_env_keys: self.scrubbed_env_keys.clone(),
            };
        };

        self.execution_count = execution_count;

        let mut combined_stdout = BoundedOutputBuffer::new(max_output_bytes);
        let (unframed_text, unframed_trunc) = raw_stdout.into_parts();
        if !unframed_text.is_empty() {
            combined_stdout.push_str(&unframed_text);
        }
        if !stdout.is_empty() {
            combined_stdout.push_str(&stdout);
        }
        let (final_stdout, stdout_trunc) = combined_stdout.into_parts();

        let (raw_stderr_text, raw_stderr_trunc) = self.take_raw_stderr(max_output_bytes);
        let mut combined_stderr = BoundedOutputBuffer::new(max_output_bytes);
        if !stderr.is_empty() {
            combined_stderr.push_str(&stderr);
        }
        if !raw_stderr_text.is_empty() {
            combined_stderr.push_str(&raw_stderr_text);
        }
        let (final_stderr, stderr_trunc) = combined_stderr.into_parts();

        let (final_result, final_result_repr, result_or_repr_trunc) =
            bound_done_result_and_repr(result, result_repr, max_output_bytes);

        let any_truncated = truncated
            || unframed_trunc
            || stdout_trunc
            || raw_stderr_trunc
            || stderr_trunc
            || result_or_repr_trunc;

        let exec_status = if status == "ok" {
            EvalExecutionStatus::Ok
        } else {
            EvalExecutionStatus::RuntimeError(error.unwrap_or_else(|| EvalExecutionError {
                ename: "EvalError".to_owned(),
                message: "eval cell reported error status".to_owned(),
                traceback: Vec::new(),
            }))
        };

        EvalOutcome {
            language: self.language,
            kernel_id: Some(self.kernel_id),
            cell_id,
            execution_count,
            status: exec_status,
            stdout: final_stdout,
            stderr: final_stderr,
            result: final_result,
            result_repr: final_result_repr,
            truncated: any_truncated,
            restarted,
            duration_ms,
            confinement_backend: Some(self.confinement_backend.clone()),
            scrubbed_env_keys: self.scrubbed_env_keys.clone(),
        }
    }

    async fn write_inbound_line(&mut self, encoded: &str) -> Result<(), EvalError> {
        self.stdin
            .write_all(encoded.as_bytes())
            .await
            .map_err(|error| EvalError::Io {
                context: "writing inbound frame to confined kernel stdin",
                message: error.to_string(),
            })?;
        self.stdin.flush().await.map_err(|error| EvalError::Io {
            context: "flushing confined kernel stdin",
            message: error.to_string(),
        })
    }

    fn peek_raw_stderr(&self) -> String {
        let guard = self
            .raw_stderr
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (text, _) = guard.clone().into_parts();
        text.trim().to_owned()
    }

    fn take_raw_stderr(&self, cap: usize) -> (String, bool) {
        let mut guard = self
            .raw_stderr
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let taken = std::mem::replace(
            &mut *guard,
            BoundedOutputBuffer::new(MAX_STDERR_CAPTURE_BYTES),
        );
        let (text, was_trunc) = taken.into_parts();
        let (clipped, cap_trunc) = truncate_with_notice(&text, cap);
        (clipped, was_trunc || cap_trunc)
    }
}

impl Drop for ConfinedKernelProcess {
    fn drop(&mut self) {
        self.alive = false;
        self.stderr_task.abort();
        drop(self.child.start_kill_tree());
    }
}

fn spawn_stderr_drain(
    mut stderr: ChildStderr,
    buffer: Arc<Mutex<BoundedOutputBuffer>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut chunk = [0u8; 4096];
        loop {
            match stderr.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(read_len) => {
                    if let Some(bytes) = chunk.get(..read_len) {
                        let mut guard = buffer.lock().unwrap_or_else(PoisonError::into_inner);
                        guard.push_lossy_bytes(bytes);
                    }
                }
            }
        }
    })
}

/// Compute the maximum serialized frame line length for a cell capped at `max_output_bytes`.
///
/// Accounts for worst-case 6x JSON `\u00XX` escaping across `stdout`, `stderr`, `result_repr`,
/// and `error` fields plus `result` and JSON envelope overhead so valid control-character output
/// never triggers a spurious `KernelProtocolViolation`.
pub(crate) fn compute_max_frame_line_bytes(max_output_bytes: usize) -> usize {
    max_output_bytes
        .saturating_mul(MAX_FRAME_LINE_MULTIPLIER)
        .saturating_add(MAX_FRAME_LINE_OVERHEAD_BYTES)
        .min(HARD_MAX_FRAME_LINE_BYTES)
}

/// Read a single `\n`-terminated UTF-8 line from `reader` without allowing unbounded memory growth.
async fn read_line_bounded(
    reader: &mut BufReader<ChildStdout>,
    max_line_bytes: usize,
) -> Result<Option<String>, EvalError> {
    let mut raw = Vec::new();
    loop {
        let available = reader.fill_buf().await.map_err(|error| EvalError::Io {
            context: "reading confined kernel stdout",
            message: error.to_string(),
        })?;
        if available.is_empty() {
            if raw.is_empty() {
                return Ok(None);
            }
            return Ok(Some(String::from_utf8_lossy(&raw).into_owned()));
        }

        if let Some(newline_pos) = available.iter().position(|byte| *byte == b'\n') {
            let take_len = newline_pos.saturating_add(1);
            if raw.len().saturating_add(take_len) > max_line_bytes {
                return Err(EvalError::KernelProtocolViolation {
                    reason: format!(
                        "kernel stdout frame line exceeded maximum allowed size ({max_line_bytes} bytes)"
                    ),
                });
            }
            if let Some(slice) = available.get(..take_len) {
                raw.extend_from_slice(slice);
            }
            reader.consume(take_len);
            return Ok(Some(String::from_utf8_lossy(&raw).into_owned()));
        }

        let chunk_len = available.len();
        if raw.len().saturating_add(chunk_len) > max_line_bytes {
            return Err(EvalError::KernelProtocolViolation {
                reason: format!(
                    "kernel stdout frame line exceeded maximum allowed size ({max_line_bytes} bytes)"
                ),
            });
        }
        raw.extend_from_slice(available);
        reader.consume(chunk_len);
    }
}

fn bound_done_result_and_repr(
    result: Option<serde_json::Value>,
    result_repr: Option<String>,
    max_output_bytes: usize,
) -> (Option<serde_json::Value>, Option<String>, bool) {
    let (bounded_result, result_trunc) = match result {
        Some(value) if json_value_fits_within_bytes(&value, max_output_bytes) => {
            (Some(value), false)
        }
        Some(_) => (None, true),
        None => (None, false),
    };
    let (bounded_repr, repr_trunc) = match result_repr {
        Some(repr) => {
            let (clipped, was_trunc) = truncate_with_notice(&repr, max_output_bytes);
            (Some(clipped), was_trunc)
        }
        None => (None, false),
    };
    (bounded_result, bounded_repr, result_trunc || repr_trunc)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{bound_done_result_and_repr, compute_max_frame_line_bytes};
    use crate::types::{DEFAULT_MAX_OUTPUT_BYTES, HARD_MAX_OUTPUT_BYTES};

    #[test]
    fn frame_line_limit_accommodates_worst_case_json_control_char_escaping() {
        let default_cap = compute_max_frame_line_bytes(DEFAULT_MAX_OUTPUT_BYTES);
        // 6x `\u00XX` escaping across stdout + stderr + result_repr + overhead.
        assert!(default_cap >= DEFAULT_MAX_OUTPUT_BYTES.saturating_mul(18));

        let hard_cap = compute_max_frame_line_bytes(HARD_MAX_OUTPUT_BYTES);
        assert!(hard_cap >= HARD_MAX_OUTPUT_BYTES.saturating_mul(18));
    }

    #[test]
    fn host_side_done_result_bounding_drops_oversized_json_and_marks_truncated() {
        let huge = json!({ "payload": "a".repeat(4096) });
        let (bounded_result, bounded_repr, was_truncated) =
            bound_done_result_and_repr(Some(huge), Some("preview".to_owned()), 128);
        assert_eq!(bounded_result, None);
        assert_eq!(bounded_repr.as_deref(), Some("preview"));
        assert!(was_truncated);

        let small = json!({ "ok": true, "value": 42 });
        let (kept_result, kept_repr, kept_truncated) =
            bound_done_result_and_repr(Some(small.clone()), Some("42".to_owned()), 128);
        assert_eq!(kept_result, Some(small));
        assert_eq!(kept_repr.as_deref(), Some("42"));
        assert!(!kept_truncated);
    }
}
