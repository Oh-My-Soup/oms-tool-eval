//! Allocation, depth, and bounded-serialization budgets for the pure-Rust `expr` sandbox (`CS-37`).
//!
//! Prevents in-process host OOM and stack exhaustion from exponential value doubling
//! (`let x = [x, x]`), large string expansions (`replace`, `upper`, `lower`), or unbounded
//! `to_string` / `json_stringify` / `print` materialization.

use std::io;

use crate::{error::EvalError, expr::ExprValue, output::BoundedOutputBuffer, types::EvalLimits};

const BASE_NODE_BYTES: usize = 32;
const BASE_MAP_KEY_BYTES: usize = 24;
const MIN_CELL_NODES: usize = 256;
const MAX_CELL_NODES_HARD: usize = 65_536;
const MIN_CELL_BYTES: usize = 16 * 1024;
const MAX_CELL_BYTES_HARD: usize = 8 * 1024 * 1024;
pub(super) const HARD_JSON_RECURSION_DEPTH: usize = 256;

/// Measured node count, estimated byte footprint, and container nesting depth of an [`ExprValue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ValueMetrics {
    pub(super) nodes: usize,
    pub(super) bytes: usize,
    pub(super) depth: usize,
}

impl ValueMetrics {
    pub(super) const fn scalar() -> Self {
        Self {
            nodes: 1,
            bytes: BASE_NODE_BYTES,
            depth: 0,
        }
    }

    pub(super) const fn string(byte_len: usize) -> Self {
        Self {
            nodes: 1,
            bytes: BASE_NODE_BYTES.saturating_add(byte_len),
            depth: 0,
        }
    }

    /// Measure an existing [`ExprValue`] while enforcing `max_depth`.
    pub(super) fn measure(value: &ExprValue, max_depth: usize) -> Result<Self, EvalError> {
        Self::measure_at_depth(value, 0, max_depth)
    }

    fn measure_at_depth(
        value: &ExprValue,
        current_depth: usize,
        max_depth: usize,
    ) -> Result<Self, EvalError> {
        if current_depth > max_depth {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!("expression value nesting depth exceeded max ({max_depth})"),
            });
        }
        match value {
            ExprValue::Null | ExprValue::Bool(_) | ExprValue::Int(_) | ExprValue::Float(_) => {
                Ok(Self::scalar())
            }
            ExprValue::String(text) => Ok(Self::string(text.len())),
            ExprValue::Array(items) => {
                let mut total_nodes: usize = 1;
                let mut total_bytes: usize = BASE_NODE_BYTES;
                let mut max_child_depth: usize = 0;
                let next_depth = current_depth.saturating_add(1);
                for item in items {
                    let child = Self::measure_at_depth(item, next_depth, max_depth)?;
                    total_nodes = total_nodes.saturating_add(child.nodes);
                    total_bytes = total_bytes.saturating_add(child.bytes);
                    max_child_depth = max_child_depth.max(child.depth);
                }
                let depth = if items.is_empty() {
                    1
                } else {
                    max_child_depth.saturating_add(1)
                };
                if depth > max_depth {
                    return Err(EvalError::ResourceLimitExceeded {
                        reason: format!(
                            "expression value nesting depth {depth} exceeded max ({max_depth})"
                        ),
                    });
                }
                Ok(Self {
                    nodes: total_nodes,
                    bytes: total_bytes,
                    depth,
                })
            }
            ExprValue::Object(entries) => {
                let mut total_nodes: usize = 1;
                let mut total_bytes: usize = BASE_NODE_BYTES;
                let mut max_child_depth: usize = 0;
                let next_depth = current_depth.saturating_add(1);
                for (key, entry_val) in entries {
                    let child = Self::measure_at_depth(entry_val, next_depth, max_depth)?;
                    total_nodes = total_nodes.saturating_add(child.nodes);
                    total_bytes = total_bytes
                        .saturating_add(BASE_MAP_KEY_BYTES)
                        .saturating_add(key.len())
                        .saturating_add(child.bytes);
                    max_child_depth = max_child_depth.max(child.depth);
                }
                let depth = if entries.is_empty() {
                    1
                } else {
                    max_child_depth.saturating_add(1)
                };
                if depth > max_depth {
                    return Err(EvalError::ResourceLimitExceeded {
                        reason: format!(
                            "expression value nesting depth {depth} exceeded max ({max_depth})"
                        ),
                    });
                }
                Ok(Self {
                    nodes: total_nodes,
                    bytes: total_bytes,
                    depth,
                })
            }
        }
    }
}

/// Cumulative node, byte, and nesting-depth budget enforced during one `expr` evaluation cell.
#[derive(Debug, Clone)]
pub(super) struct ValueBudget {
    max_nodes: usize,
    max_bytes: usize,
    max_depth: usize,
    used_nodes: usize,
    used_bytes: usize,
}

impl ValueBudget {
    pub(super) fn new(limits: &EvalLimits) -> Self {
        let max_nodes = limits
            .expr_max_collection_len
            .saturating_mul(8)
            .clamp(MIN_CELL_NODES, MAX_CELL_NODES_HARD);
        let max_bytes = limits
            .expr_max_string_bytes
            .saturating_mul(32)
            .clamp(MIN_CELL_BYTES, MAX_CELL_BYTES_HARD);
        Self {
            max_nodes,
            max_bytes,
            max_depth: limits.expr_max_ast_depth,
            used_nodes: 0,
            used_bytes: 0,
        }
    }

    pub(super) const fn max_depth(&self) -> usize {
        self.max_depth
    }

    pub(super) fn check_depth(&self, depth: usize) -> Result<(), EvalError> {
        if depth > self.max_depth {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression value nesting depth {depth} exceeds max ({})",
                    self.max_depth
                ),
            });
        }
        Ok(())
    }

    pub(super) fn check_value_metrics(&self, metrics: ValueMetrics) -> Result<(), EvalError> {
        self.check_depth(metrics.depth)?;
        if metrics.nodes > self.max_nodes {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression value node count {} exceeds budget ({})",
                    metrics.nodes, self.max_nodes
                ),
            });
        }
        if metrics.bytes > self.max_bytes {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression value memory footprint {} bytes exceeds budget ({})",
                    metrics.bytes, self.max_bytes
                ),
            });
        }
        Ok(())
    }

    /// Charge `nodes` and `bytes` against this cell's cumulative allocation budget BEFORE allocating.
    pub(super) fn charge(&mut self, nodes: usize, bytes: usize) -> Result<(), EvalError> {
        let next_nodes =
            self.used_nodes
                .checked_add(nodes)
                .ok_or_else(|| EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "expression allocation node budget exceeded ({})",
                        self.max_nodes
                    ),
                })?;
        if next_nodes > self.max_nodes {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression allocation exceeded node budget ({next_nodes} > {})",
                    self.max_nodes
                ),
            });
        }
        let next_bytes =
            self.used_bytes
                .checked_add(bytes)
                .ok_or_else(|| EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "expression allocation byte budget exceeded ({})",
                        self.max_bytes
                    ),
                })?;
        if next_bytes > self.max_bytes {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression allocation exceeded byte budget ({next_bytes} > {})",
                    self.max_bytes
                ),
            });
        }
        self.used_nodes = next_nodes;
        self.used_bytes = next_bytes;
        Ok(())
    }

    pub(super) fn charge_metrics(&mut self, metrics: ValueMetrics) -> Result<(), EvalError> {
        self.check_depth(metrics.depth)?;
        self.charge(metrics.nodes, metrics.bytes)
    }

    pub(super) fn charge_scalar(&mut self) -> Result<ValueMetrics, EvalError> {
        let metrics = ValueMetrics::scalar();
        self.charge(metrics.nodes, metrics.bytes)?;
        Ok(metrics)
    }

    pub(super) fn charge_string(&mut self, byte_len: usize) -> Result<ValueMetrics, EvalError> {
        let metrics = ValueMetrics::string(byte_len);
        self.charge(metrics.nodes, metrics.bytes)?;
        Ok(metrics)
    }

    pub(super) fn charge_map_key(&mut self, key_len: usize) -> Result<(), EvalError> {
        self.charge(0, BASE_MAP_KEY_BYTES.saturating_add(key_len))
    }

    /// Verify total persistent session bindings stay bounded across cells.
    pub(super) fn check_session_totals(
        &self,
        entries: impl Iterator<Item = (usize, ValueMetrics)>,
    ) -> Result<(), EvalError> {
        let max_session_nodes = self.max_nodes.saturating_mul(2);
        let max_session_bytes = self.max_bytes.saturating_mul(2);
        let mut total_nodes: usize = 0;
        let mut total_bytes: usize = 0;
        for (name_len, metrics) in entries {
            self.check_depth(metrics.depth)?;
            total_nodes = total_nodes.saturating_add(metrics.nodes);
            total_bytes = total_bytes
                .saturating_add(BASE_MAP_KEY_BYTES)
                .saturating_add(name_len)
                .saturating_add(metrics.bytes);
            if total_nodes > max_session_nodes {
                return Err(EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "session state node count {total_nodes} exceeds max ({max_session_nodes})"
                    ),
                });
            }
            if total_bytes > max_session_bytes {
                return Err(EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "session state memory {total_bytes} bytes exceeds max ({max_session_bytes})"
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Strictly byte-bounded UTF-8 `io::Write` sink that refuses any write past `max_bytes`.
pub(super) struct BoundedUtf8Writer {
    bytes: Vec<u8>,
    written: usize,
    max_bytes: usize,
    retain_bytes: bool,
    exceeded: bool,
}

impl BoundedUtf8Writer {
    pub(super) const fn new(max_bytes: usize) -> Self {
        Self {
            bytes: Vec::new(),
            written: 0,
            max_bytes,
            retain_bytes: true,
            exceeded: false,
        }
    }

    /// Create a zero-allocation byte-counting sink that rejects writes once `max_bytes` is exceeded.
    pub(super) const fn counting(max_bytes: usize) -> Self {
        Self {
            bytes: Vec::new(),
            written: 0,
            max_bytes,
            retain_bytes: false,
            exceeded: false,
        }
    }

    pub(super) fn push_str(&mut self, text: &str, op_name: &str) -> Result<(), EvalError> {
        let Some(next_len) = self.written.checked_add(text.len()) else {
            self.exceeded = true;
            return Err(self.limit_error(op_name));
        };
        if next_len > self.max_bytes {
            self.exceeded = true;
            return Err(self.limit_error(op_name));
        }
        self.written = next_len;
        if self.retain_bytes {
            self.bytes.extend_from_slice(text.as_bytes());
        }
        Ok(())
    }

    pub(super) const fn was_exceeded(&self) -> bool {
        self.exceeded
    }

    pub(super) fn limit_error(&self, op_name: &str) -> EvalError {
        EvalError::ResourceLimitExceeded {
            reason: format!(
                "{op_name}() result exceeded max string bytes ({})",
                self.max_bytes
            ),
        }
    }

    pub(super) fn into_string(self, op_name: &str) -> Result<String, EvalError> {
        String::from_utf8(self.bytes).map_err(|error| {
            EvalError::ExpressionError(format!("{op_name}() produced invalid UTF-8: {error}"))
        })
    }
}

impl io::Write for BoundedUtf8Writer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let Some(next_len) = self.written.checked_add(buf.len()) else {
            self.exceeded = true;
            return Err(io::Error::other("bounded string limit exceeded"));
        };
        if next_len > self.max_bytes {
            self.exceeded = true;
            return Err(io::Error::other("bounded string limit exceeded"));
        }
        self.written = next_len;
        if self.retain_bytes {
            self.bytes.extend_from_slice(buf);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Push `piece` into `out` only if the resulting byte length stays `<= max_bytes`.
pub(super) fn push_bounded_str(
    out: &mut String,
    piece: &str,
    max_bytes: usize,
    op_name: &str,
) -> Result<(), EvalError> {
    let next_len =
        out.len()
            .checked_add(piece.len())
            .ok_or_else(|| EvalError::ResourceLimitExceeded {
                reason: format!("{op_name}() result exceeded max string bytes ({max_bytes})"),
            })?;
    if next_len > max_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!("{op_name}() result exceeded max string bytes ({max_bytes})"),
        });
    }
    out.push_str(piece);
    Ok(())
}

/// Push a single Unicode scalar into `out` only if its UTF-8 byte length stays `<= max_bytes`.
pub(super) fn push_bounded_char(
    out: &mut String,
    scalar: char,
    max_bytes: usize,
    op_name: &str,
) -> Result<(), EvalError> {
    let next_len = out.len().checked_add(scalar.len_utf8()).ok_or_else(|| {
        EvalError::ResourceLimitExceeded {
            reason: format!("{op_name}() result exceeded max string bytes ({max_bytes})"),
        }
    })?;
    if next_len > max_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!("{op_name}() result exceeded max string bytes ({max_bytes})"),
        });
    }
    out.push(scalar);
    Ok(())
}

/// Stream-serialize `value` as compact JSON directly into `writer` without intermediate `Value`
/// or unbounded `String` materialization.
pub(super) fn write_json_bounded(
    value: &ExprValue,
    writer: &mut BoundedUtf8Writer,
    depth: usize,
    max_depth: usize,
    op_name: &str,
) -> Result<(), EvalError> {
    if depth > max_depth {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!("{op_name}() nesting depth exceeded max ({max_depth})"),
        });
    }
    match value {
        ExprValue::Null => writer.push_str("null", op_name),
        ExprValue::Bool(flag) => writer.push_str(if *flag { "true" } else { "false" }, op_name),
        ExprValue::Int(number) => writer.push_str(&number.to_string(), op_name),
        ExprValue::Float(number) => {
            if !number.is_finite() {
                return Err(EvalError::ExpressionError(
                    "non-finite floating point result cannot be represented as JSON".to_owned(),
                ));
            }
            let encoded = serde_json::Number::from_f64(*number).ok_or_else(|| {
                EvalError::ExpressionError(
                    "non-finite floating point result cannot be represented as JSON".to_owned(),
                )
            })?;
            writer.push_str(&encoded.to_string(), op_name)
        }
        ExprValue::String(text) => serde_json::to_writer(&mut *writer, text).map_err(|error| {
            if writer.was_exceeded() {
                writer.limit_error(op_name)
            } else {
                EvalError::ExpressionError(format!("{op_name}() serialization failed: {error}"))
            }
        }),
        ExprValue::Array(items) => {
            writer.push_str("[", op_name)?;
            let next_depth = depth.saturating_add(1);
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    writer.push_str(",", op_name)?;
                }
                write_json_bounded(item, writer, next_depth, max_depth, op_name)?;
            }
            writer.push_str("]", op_name)
        }
        ExprValue::Object(entries) => {
            writer.push_str("{", op_name)?;
            let next_depth = depth.saturating_add(1);
            for (index, (key, entry_val)) in entries.iter().enumerate() {
                if index > 0 {
                    writer.push_str(",", op_name)?;
                }
                serde_json::to_writer(&mut *writer, key).map_err(|error| {
                    if writer.was_exceeded() {
                        writer.limit_error(op_name)
                    } else {
                        EvalError::ExpressionError(format!(
                            "{op_name}() serialization failed: {error}"
                        ))
                    }
                })?;
                writer.push_str(":", op_name)?;
                write_json_bounded(entry_val, writer, next_depth, max_depth, op_name)?;
            }
            writer.push_str("}", op_name)
        }
    }
}

/// Stream-serialize `value`'s display representation (raw string for strings, compact JSON for
/// containers/primitives) directly into `writer` without unbounded intermediate allocation.
pub(super) fn write_display_bounded(
    value: &ExprValue,
    writer: &mut BoundedUtf8Writer,
    max_depth: usize,
    op_name: &str,
) -> Result<(), EvalError> {
    match value {
        ExprValue::String(text) => writer.push_str(text, op_name),
        other => write_json_bounded(other, writer, 0, max_depth, op_name),
    }
}

/// Bounded `json_stringify()` implementation that never allocates more than `expr_max_string_bytes`.
pub(super) fn stringify_json_bounded(
    value: &ExprValue,
    limits: &EvalLimits,
) -> Result<String, EvalError> {
    let mut writer = BoundedUtf8Writer::new(limits.expr_max_string_bytes);
    write_json_bounded(
        value,
        &mut writer,
        0,
        limits.expr_max_ast_depth,
        "json_stringify",
    )?;
    writer.into_string("json_stringify")
}

/// Bounded `to_string()` implementation that never allocates more than `expr_max_string_bytes`.
pub(super) fn stringify_display_bounded(
    value: &ExprValue,
    limits: &EvalLimits,
) -> Result<String, EvalError> {
    let mut writer = BoundedUtf8Writer::new(limits.expr_max_string_bytes);
    write_display_bounded(value, &mut writer, limits.expr_max_ast_depth, "to_string")?;
    writer.into_string("to_string")
}

/// Stream `value`'s display text directly into a [`BoundedOutputBuffer`], stopping immediately
/// once the buffer reaches truncation without materializing an unbounded intermediate string.
pub(crate) fn write_display_to_output_buffer(
    value: &ExprValue,
    out: &mut BoundedOutputBuffer,
    max_depth: usize,
) {
    match value {
        ExprValue::String(text) => out.push_str(text),
        other => write_json_to_output_buffer(other, out, 0, max_depth),
    }
}

fn write_json_to_output_buffer(
    value: &ExprValue,
    out: &mut BoundedOutputBuffer,
    depth: usize,
    max_depth: usize,
) {
    if out.is_truncated() {
        return;
    }
    if depth > max_depth {
        out.push_str("<depth-limit>");
        return;
    }
    match value {
        ExprValue::Null => out.push_str("null"),
        ExprValue::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        ExprValue::Int(number) => out.push_str(&number.to_string()),
        ExprValue::Float(number) => {
            if let Some(encoded) = serde_json::Number::from_f64(*number) {
                out.push_str(&encoded.to_string());
            } else {
                out.push_str("<non-finite>");
            }
        }
        ExprValue::String(text) => write_json_escaped_string_to_output(text, out),
        ExprValue::Array(items) => {
            out.push_str("[");
            let next_depth = depth.saturating_add(1);
            for (index, item) in items.iter().enumerate() {
                if out.is_truncated() {
                    return;
                }
                if index > 0 {
                    out.push_str(",");
                }
                write_json_to_output_buffer(item, out, next_depth, max_depth);
            }
            out.push_str("]");
        }
        ExprValue::Object(entries) => {
            out.push_str("{");
            let next_depth = depth.saturating_add(1);
            for (index, (key, entry_val)) in entries.iter().enumerate() {
                if out.is_truncated() {
                    return;
                }
                if index > 0 {
                    out.push_str(",");
                }
                write_json_escaped_string_to_output(key, out);
                out.push_str(":");
                write_json_to_output_buffer(entry_val, out, next_depth, max_depth);
            }
            out.push_str("}");
        }
    }
}

fn write_json_escaped_string_to_output(text: &str, out: &mut BoundedOutputBuffer) {
    out.push_str("\"");
    let mut scalar_buf = [0u8; 4];
    for scalar in text.chars() {
        if out.is_truncated() {
            return;
        }
        match scalar {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ctrl if (ctrl as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", ctrl as u32));
            }
            normal => {
                out.push_str(normal.encode_utf8(&mut scalar_buf));
            }
        }
    }
    out.push_str("\"");
}
