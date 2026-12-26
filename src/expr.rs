//! Always-available pure-Rust sandboxed expression evaluator (`EvalLanguage::Expr`).
//!
//! Runs completely in-process with zero external interpreter and zero subprocesses on Linux,
//! macOS, and Windows. Supports:
//! - Persistent per-session bindings (`let name = expr` / `name = expr`) across cells.
//! - Checked arithmetic (`+`, `-`, `*`, `/`, `//`, `%`, `**`), comparisons, short-circuit logic,
//!   conditional expressions (`cond ? then : else`), and pipelines (`value |> fn(args)`).
//! - JSON objects, arrays, strings, member access (`obj.key`), and bounds-checked indexing (`arr[-1]`).
//! - Built-in math, string, JSON, and collection transforms plus `print(...)`.
//! - Workspace-confined `oms_read(path, offset?, limit?)` and `oms_json(path)` backed by
//!   [`oms_platform_fs_safe::ConfinedRoot`].
//! - Strict bounds on AST depth, evaluation steps, string byte length, and collection length.

mod budget;
mod builtins;
mod collections;
mod eval;
mod lexer;
mod parser;

use std::{collections::BTreeMap, fmt, path::Path};

use serde_json::{Map, Number, Value};

use self::budget::{HARD_JSON_RECURSION_DEPTH, ValueBudget, ValueMetrics};
use crate::{error::EvalError, output::BoundedOutputBuffer, types::EvalLimits};

/// Maximum number of persistent variables stored in one pure-Rust expression session.
pub const MAX_SESSION_BINDINGS: usize = 256;

/// Dynamic value represented in the pure-Rust sandboxed expression evaluator.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<Self>),
    Object(BTreeMap<String, Self>),
}

impl ExprValue {
    /// Human-readable type tag returned by `type_of(...)`.
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::String(_) => "string",
            Self::Array(_) => "array",
            Self::Object(_) => "object",
        }
    }

    /// Truthiness semantics used by `&&`, `||`, `!`, and ternary conditionals.
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(flag) => *flag,
            Self::Int(number) => *number != 0,
            Self::Float(number) => *number != 0.0 && !number.is_nan(),
            Self::String(text) => !text.is_empty(),
            Self::Array(items) => !items.is_empty(),
            Self::Object(map) => !map.is_empty(),
        }
    }

    /// Convert from [`serde_json::Value`] while enforcing collection, string, depth, and memory bounds.
    pub fn from_json(value: &Value, limits: &EvalLimits) -> Result<Self, EvalError> {
        let mut budget = ValueBudget::new(limits);
        let (converted, _metrics) = Self::from_json_bounded(value, limits, &mut budget, 0)?;
        Ok(converted)
    }

    pub(in crate::expr) fn from_json_bounded(
        value: &Value,
        limits: &EvalLimits,
        budget: &mut ValueBudget,
        depth: usize,
    ) -> Result<(Self, ValueMetrics), EvalError> {
        if depth > limits.expr_max_ast_depth {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "JSON nesting depth exceeded maximum ({})",
                    limits.expr_max_ast_depth
                ),
            });
        }
        let next_depth = depth.saturating_add(1);
        match value {
            Value::Null => Ok((Self::Null, budget.charge_scalar()?)),
            Value::Bool(flag) => Ok((Self::Bool(*flag), budget.charge_scalar()?)),
            Value::Number(num) => {
                if let Some(int_val) = num.as_i64() {
                    Ok((Self::Int(int_val), budget.charge_scalar()?))
                } else if let Some(float_val) = num.as_f64() {
                    if float_val.is_finite() {
                        Ok((Self::Float(float_val), budget.charge_scalar()?))
                    } else {
                        Err(EvalError::ExpressionError(
                            "non-finite floating point value is not supported".to_owned(),
                        ))
                    }
                } else {
                    Err(EvalError::ExpressionError(
                        "numeric literal out of range".to_owned(),
                    ))
                }
            }
            Value::String(text) => {
                if text.len() > limits.expr_max_string_bytes {
                    return Err(EvalError::ResourceLimitExceeded {
                        reason: format!(
                            "string length {} exceeds max {}",
                            text.len(),
                            limits.expr_max_string_bytes
                        ),
                    });
                }
                let metrics = budget.charge_string(text.len())?;
                Ok((Self::String(text.clone()), metrics))
            }
            Value::Array(items) => {
                if items.len() > limits.expr_max_collection_len {
                    return Err(EvalError::ResourceLimitExceeded {
                        reason: format!(
                            "array length {} exceeds max {}",
                            items.len(),
                            limits.expr_max_collection_len
                        ),
                    });
                }
                let container = budget.charge_scalar()?;
                let mut total_nodes = container.nodes;
                let mut total_bytes = container.bytes;
                let mut max_child_depth: usize = 0;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let (val, child_metrics) =
                        Self::from_json_bounded(item, limits, budget, next_depth)?;
                    total_nodes = total_nodes.saturating_add(child_metrics.nodes);
                    total_bytes = total_bytes.saturating_add(child_metrics.bytes);
                    max_child_depth = max_child_depth.max(child_metrics.depth);
                    out.push(val);
                }
                let container_depth = if out.is_empty() {
                    1
                } else {
                    max_child_depth.saturating_add(1)
                };
                let metrics = ValueMetrics {
                    nodes: total_nodes,
                    bytes: total_bytes,
                    depth: container_depth,
                };
                budget.check_value_metrics(metrics)?;
                Ok((Self::Array(out), metrics))
            }
            Value::Object(entries) => {
                if entries.len() > limits.expr_max_collection_len {
                    return Err(EvalError::ResourceLimitExceeded {
                        reason: format!(
                            "object key count {} exceeds max {}",
                            entries.len(),
                            limits.expr_max_collection_len
                        ),
                    });
                }
                let container = budget.charge_scalar()?;
                let mut total_nodes = container.nodes;
                let mut total_bytes = container.bytes;
                let mut max_child_depth: usize = 0;
                let mut out = BTreeMap::new();
                for (key, val) in entries {
                    if key.len() > limits.expr_max_string_bytes {
                        return Err(EvalError::ResourceLimitExceeded {
                            reason: format!(
                                "object key length {} exceeds max {}",
                                key.len(),
                                limits.expr_max_string_bytes
                            ),
                        });
                    }
                    budget.charge_map_key(key.len())?;
                    let (converted, child_metrics) =
                        Self::from_json_bounded(val, limits, budget, next_depth)?;
                    total_nodes = total_nodes.saturating_add(child_metrics.nodes);
                    total_bytes = total_bytes
                        .saturating_add(24)
                        .saturating_add(key.len())
                        .saturating_add(child_metrics.bytes);
                    max_child_depth = max_child_depth.max(child_metrics.depth);
                    out.insert(key.clone(), converted);
                }
                let container_depth = if out.is_empty() {
                    1
                } else {
                    max_child_depth.saturating_add(1)
                };
                let metrics = ValueMetrics {
                    nodes: total_nodes,
                    bytes: total_bytes,
                    depth: container_depth,
                };
                budget.check_value_metrics(metrics)?;
                Ok((Self::Object(out), metrics))
            }
        }
    }

    /// Convert into [`serde_json::Value`], failing closed on non-finite floats or excessive nesting.
    pub fn to_json(&self) -> Result<Value, EvalError> {
        self.to_json_with_depth(0, HARD_JSON_RECURSION_DEPTH)
    }

    fn to_json_with_depth(&self, depth: usize, max_depth: usize) -> Result<Value, EvalError> {
        if depth > max_depth {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!("JSON serialization depth exceeded max ({max_depth})"),
            });
        }
        let next_depth = depth.saturating_add(1);
        match self {
            Self::Null => Ok(Value::Null),
            Self::Bool(flag) => Ok(Value::Bool(*flag)),
            Self::Int(number) => Ok(Value::Number(Number::from(*number))),
            Self::Float(number) => Number::from_f64(*number).map(Value::Number).ok_or_else(|| {
                EvalError::ExpressionError(
                    "non-finite floating point result cannot be represented as JSON".to_owned(),
                )
            }),
            Self::String(text) => Ok(Value::String(text.clone())),
            Self::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.to_json_with_depth(next_depth, max_depth)?);
                }
                Ok(Value::Array(out))
            }
            Self::Object(entries) => {
                let mut out = Map::with_capacity(entries.len());
                for (key, val) in entries {
                    out.insert(key.clone(), val.to_json_with_depth(next_depth, max_depth)?);
                }
                Ok(Value::Object(out))
            }
        }
    }

    /// Convert into [`serde_json::Value`] only if its compact UTF-8 JSON encoding fits within
    /// `max_bytes`, failing fast without allocating an oversized JSON string.
    pub(crate) fn to_json_bounded(
        &self,
        max_bytes: usize,
        max_depth: usize,
    ) -> Result<Option<Value>, EvalError> {
        let mut counter = budget::BoundedUtf8Writer::counting(max_bytes);
        match budget::write_json_bounded(self, &mut counter, 0, max_depth, "result") {
            Ok(()) => self.to_json_with_depth(0, max_depth).map(Some),
            Err(EvalError::ResourceLimitExceeded { .. }) if counter.was_exceeded() => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Render a clean human-readable representation for `print(...)` and `result_repr`.
    pub fn display_text(&self) -> String {
        match self {
            Self::String(text) => text.clone(),
            other => other.to_string(),
        }
    }

    /// Render a bounded human-readable representation without allocating past `max_bytes`,
    /// returning `(text, truncated)`.
    pub(crate) fn display_text_bounded(
        &self,
        max_bytes: usize,
        max_depth: usize,
    ) -> (String, bool) {
        let mut buffer = BoundedOutputBuffer::new(max_bytes);
        budget::write_display_to_output_buffer(self, &mut buffer, max_depth);
        buffer.into_parts()
    }
}

impl fmt::Display for ExprValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => formatter.write_str("null"),
            Self::Bool(flag) => write!(formatter, "{flag}"),
            Self::Int(number) => write!(formatter, "{number}"),
            Self::Float(number) => write!(formatter, "{number}"),
            Self::String(text) => match serde_json::to_string(text) {
                Ok(escaped) => formatter.write_str(&escaped),
                Err(_) => formatter.write_str(text),
            },
            Self::Array(_) | Self::Object(_) => match self.to_json() {
                Ok(json) => write!(formatter, "{json}"),
                Err(_) => formatter.write_str("<unprintable>"),
            },
        }
    }
}

/// Persistent session state for the pure-Rust sandboxed expression evaluator.
#[derive(Debug, Default, Clone)]
pub struct ExprSessionState {
    bindings: BTreeMap<String, ExprValue>,
    execution_count: u64,
}

impl ExprSessionState {
    /// Create a fresh empty expression session.
    pub const fn new() -> Self {
        Self {
            bindings: BTreeMap::new(),
            execution_count: 0,
        }
    }

    /// Clear all persisted session bindings and reset execution count to zero.
    pub fn reset(&mut self) {
        self.bindings.clear();
        self.execution_count = 0;
    }

    /// Current execution count in this expression session.
    pub const fn execution_count(&self) -> u64 {
        self.execution_count
    }

    /// Borrow persisted bindings in this session.
    pub const fn bindings(&self) -> &BTreeMap<String, ExprValue> {
        &self.bindings
    }
}

/// Output produced by evaluating one cell in the pure-Rust sandboxed expression evaluator.
#[derive(Debug, Clone, PartialEq)]
pub struct ExprEvalOutput {
    pub value: ExprValue,
    pub stdout: String,
    pub truncated: bool,
    pub execution_count: u64,
}

/// Evaluate `code` inside `session`, optionally exposing `extra_bindings` and read-only workspace
/// file access via `oms_read`/`oms_json`.
pub fn evaluate_expression_cell(
    code: &str,
    session: &mut ExprSessionState,
    workspace_dir: Option<&Path>,
    extra_bindings: Option<&BTreeMap<String, Value>>,
    limits: &EvalLimits,
    max_output_bytes: usize,
) -> Result<ExprEvalOutput, EvalError> {
    if code.trim().is_empty() {
        return Err(EvalError::InvalidArgument(
            "eval code must not be empty".to_owned(),
        ));
    }
    if code.len() > limits.max_code_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "code size {} bytes exceeds max_code_bytes ({})",
                code.len(),
                limits.max_code_bytes
            ),
        });
    }

    let tokens = lexer::tokenize(code, limits)?;
    let statements = parser::parse_program(&tokens, limits.expr_max_ast_depth)?;

    // Work on a cloned binding snapshot so failed cells never corrupt persistent session state.
    let mut working_bindings = session.bindings.clone();
    let mut cell_budget = ValueBudget::new(limits);
    let mut binding_metrics = BTreeMap::new();
    for (name, existing_val) in &working_bindings {
        let metrics = ValueMetrics::measure(existing_val, limits.expr_max_ast_depth)?;
        binding_metrics.insert(name.clone(), metrics);
    }

    if let Some(inputs) = extra_bindings {
        if inputs.len() > limits.expr_max_collection_len {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "bindings key count {} exceeds max {}",
                    inputs.len(),
                    limits.expr_max_collection_len
                ),
            });
        }
        let mut input_obj = BTreeMap::new();
        let mut input_nodes: usize = 1;
        let mut input_bytes: usize = 32;
        let mut input_max_depth: usize = 0;
        for (key, json_val) in inputs {
            if key.len() > limits.expr_max_string_bytes {
                return Err(EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "binding name length {} exceeds max {}",
                        key.len(),
                        limits.expr_max_string_bytes
                    ),
                });
            }
            let (expr_val, val_metrics) =
                ExprValue::from_json_bounded(json_val, limits, &mut cell_budget, 0)?;
            if !key.starts_with('_') {
                cell_budget.charge_metrics(val_metrics)?;
                working_bindings.insert(key.clone(), expr_val.clone());
                binding_metrics.insert(key.clone(), val_metrics);
            }
            cell_budget.charge_map_key(key.len())?;
            input_nodes = input_nodes.saturating_add(val_metrics.nodes);
            input_bytes = input_bytes
                .saturating_add(24)
                .saturating_add(key.len())
                .saturating_add(val_metrics.bytes);
            input_max_depth = input_max_depth.max(val_metrics.depth);
            input_obj.insert(key.clone(), expr_val);
        }
        let input_metrics = ValueMetrics {
            nodes: input_nodes,
            bytes: input_bytes,
            depth: if input_obj.is_empty() {
                1
            } else {
                input_max_depth.saturating_add(1)
            },
        };
        cell_budget.check_value_metrics(input_metrics)?;
        working_bindings.insert("oms_input".to_owned(), ExprValue::Object(input_obj));
        binding_metrics.insert("oms_input".to_owned(), input_metrics);
    }

    let mut stdout_buf = BoundedOutputBuffer::new(max_output_bytes);
    let mut evaluator = eval::Evaluator::new(
        &mut working_bindings,
        &mut binding_metrics,
        &mut cell_budget,
        &mut stdout_buf,
        workspace_dir,
        limits,
    );
    let value = evaluator.eval_program(&statements)?;

    if working_bindings.len() > MAX_SESSION_BINDINGS {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "session variable count {} exceeds max ({MAX_SESSION_BINDINGS})",
                working_bindings.len()
            ),
        });
    }
    cell_budget.check_session_totals(
        binding_metrics
            .iter()
            .map(|(name, metrics)| (name.len(), *metrics)),
    )?;

    session.bindings = working_bindings;
    session.execution_count = session.execution_count.saturating_add(1);
    let (stdout, truncated) = stdout_buf.into_parts();

    Ok(ExprEvalOutput {
        value,
        stdout,
        truncated,
        execution_count: session.execution_count,
    })
}
