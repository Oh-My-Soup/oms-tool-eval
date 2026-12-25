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

mod builtins;
mod eval;
mod lexer;
mod parser;

use std::{collections::BTreeMap, fmt, path::Path};

use serde_json::{Map, Number, Value};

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

    /// Convert from [`serde_json::Value`] while enforcing collection and string bounds.
    pub fn from_json(value: &Value, limits: &EvalLimits) -> Result<Self, EvalError> {
        Self::from_json_with_depth(value, limits, 0)
    }

    fn from_json_with_depth(
        value: &Value,
        limits: &EvalLimits,
        depth: usize,
    ) -> Result<Self, EvalError> {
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
            Value::Null => Ok(Self::Null),
            Value::Bool(flag) => Ok(Self::Bool(*flag)),
            Value::Number(num) => {
                if let Some(int_val) = num.as_i64() {
                    Ok(Self::Int(int_val))
                } else if let Some(float_val) = num.as_f64() {
                    if float_val.is_finite() {
                        Ok(Self::Float(float_val))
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
                Ok(Self::String(text.clone()))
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
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(Self::from_json_with_depth(item, limits, next_depth)?);
                }
                Ok(Self::Array(out))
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
                let mut out = BTreeMap::new();
                for (key, val) in entries {
                    out.insert(
                        key.clone(),
                        Self::from_json_with_depth(val, limits, next_depth)?,
                    );
                }
                Ok(Self::Object(out))
            }
        }
    }

    /// Convert into [`serde_json::Value`], failing closed on non-finite floats.
    pub fn to_json(&self) -> Result<Value, EvalError> {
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
                    out.push(item.to_json()?);
                }
                Ok(Value::Array(out))
            }
            Self::Object(entries) => {
                let mut out = Map::with_capacity(entries.len());
                for (key, val) in entries {
                    out.insert(key.clone(), val.to_json()?);
                }
                Ok(Value::Object(out))
            }
        }
    }

    /// Render a clean human-readable representation for `print(...)` and `result_repr`.
    pub fn display_text(&self) -> String {
        match self {
            Self::String(text) => text.clone(),
            other => other.to_string(),
        }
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
    if let Some(inputs) = extra_bindings {
        let mut input_obj = BTreeMap::new();
        for (key, json_val) in inputs {
            let expr_val = ExprValue::from_json(json_val, limits)?;
            input_obj.insert(key.clone(), expr_val.clone());
            if !key.starts_with('_') {
                working_bindings.insert(key.clone(), expr_val);
            }
        }
        working_bindings.insert("oms_input".to_owned(), ExprValue::Object(input_obj));
    }

    let mut stdout_buf = BoundedOutputBuffer::new(max_output_bytes);
    let mut evaluator = eval::Evaluator::new(
        &mut working_bindings,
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
