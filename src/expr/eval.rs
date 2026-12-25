//! Step-bounded, budget-bounded, checked-arithmetic AST evaluator for the pure-Rust sandboxed
//! expression runtime (`CS-36`, `CS-37`).

use std::{cmp::Ordering, collections::BTreeMap, path::Path};

use crate::{
    error::EvalError,
    expr::{
        ExprValue, MAX_SESSION_BINDINGS,
        budget::{ValueBudget, ValueMetrics},
        builtins,
        parser::{BinaryOp, Expr, Stmt, UnaryOp},
    },
    output::BoundedOutputBuffer,
    types::EvalLimits,
};

pub(super) struct Evaluator<'ctx> {
    bindings: &'ctx mut BTreeMap<String, ExprValue>,
    binding_metrics: &'ctx mut BTreeMap<String, ValueMetrics>,
    budget: &'ctx mut ValueBudget,
    stdout: &'ctx mut BoundedOutputBuffer,
    workspace_dir: Option<&'ctx Path>,
    limits: &'ctx EvalLimits,
    steps: usize,
    eval_depth: usize,
    max_eval_depth: usize,
}

impl<'ctx> Evaluator<'ctx> {
    pub(super) fn new(
        bindings: &'ctx mut BTreeMap<String, ExprValue>,
        binding_metrics: &'ctx mut BTreeMap<String, ValueMetrics>,
        budget: &'ctx mut ValueBudget,
        stdout: &'ctx mut BoundedOutputBuffer,
        workspace_dir: Option<&'ctx Path>,
        limits: &'ctx EvalLimits,
    ) -> Self {
        let max_eval_depth = limits.expr_max_ast_depth.saturating_mul(4).max(256);
        Self {
            bindings,
            binding_metrics,
            budget,
            stdout,
            workspace_dir,
            limits,
            steps: 0,
            eval_depth: 0,
            max_eval_depth,
        }
    }

    pub(super) fn eval_program(&mut self, stmts: &[Stmt]) -> Result<ExprValue, EvalError> {
        let mut last = ExprValue::Null;
        let last_index = stmts.len().saturating_sub(1);
        for (index, stmt) in stmts.iter().enumerate() {
            self.tick_step()?;
            match stmt {
                Stmt::Bind { name, value } => {
                    if !self.bindings.contains_key(name)
                        && self.bindings.len() >= MAX_SESSION_BINDINGS
                    {
                        return Err(EvalError::ResourceLimitExceeded {
                            reason: format!(
                                "session variable count exceeded max ({MAX_SESSION_BINDINGS})"
                            ),
                        });
                    }
                    let (evaluated, metrics) = self.eval_expr(value)?;
                    self.budget.check_value_metrics(metrics)?;
                    if index == last_index {
                        self.budget.charge_metrics(metrics)?;
                        self.bindings.insert(name.clone(), evaluated.clone());
                        self.binding_metrics.insert(name.clone(), metrics);
                        last = evaluated;
                    } else {
                        self.bindings.insert(name.clone(), evaluated);
                        self.binding_metrics.insert(name.clone(), metrics);
                    }
                }
                Stmt::Expr(expr) => {
                    let (evaluated, _metrics) = self.eval_expr(expr)?;
                    last = evaluated;
                }
            }
        }
        Ok(last)
    }

    fn tick_step(&mut self) -> Result<(), EvalError> {
        self.steps = self.steps.saturating_add(1);
        if self.steps > self.limits.expr_max_steps {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression evaluation exceeded step budget ({})",
                    self.limits.expr_max_steps
                ),
            });
        }
        Ok(())
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<(ExprValue, ValueMetrics), EvalError> {
        self.tick_step()?;
        let next_depth = self.eval_depth.saturating_add(1);
        if next_depth > self.max_eval_depth {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "expression evaluation recursion exceeded max depth ({})",
                    self.max_eval_depth
                ),
            });
        }
        self.eval_depth = next_depth;
        let result = self.eval_expr_inner(expr);
        self.eval_depth = self.eval_depth.saturating_sub(1);
        result
    }

    fn eval_expr_inner(&mut self, expr: &Expr) -> Result<(ExprValue, ValueMetrics), EvalError> {
        match expr {
            Expr::Null => Ok((ExprValue::Null, self.budget.charge_scalar()?)),
            Expr::Bool(flag) => Ok((ExprValue::Bool(*flag), self.budget.charge_scalar()?)),
            Expr::Int(num) => Ok((ExprValue::Int(*num), self.budget.charge_scalar()?)),
            Expr::Float(num) => Ok((ExprValue::Float(*num), self.budget.charge_scalar()?)),
            Expr::String(text) => {
                if text.len() > self.limits.expr_max_string_bytes {
                    return Err(EvalError::ResourceLimitExceeded {
                        reason: format!(
                            "string length {} exceeds max {}",
                            text.len(),
                            self.limits.expr_max_string_bytes
                        ),
                    });
                }
                let metrics = self.budget.charge_string(text.len())?;
                Ok((ExprValue::String(text.clone()), metrics))
            }
            Expr::Ident(name) => {
                let metrics = if let Some(cached) = self.binding_metrics.get(name) {
                    *cached
                } else {
                    let existing = self.bindings.get(name).ok_or_else(|| {
                        EvalError::ExpressionError(format!("undefined variable '{name}'"))
                    })?;
                    ValueMetrics::measure(existing, self.budget.max_depth())?
                };
                // Charge full deep-clone cost BEFORE calling `.clone()` so exponential doubling
                // (`let x = [x, x]`) fails closed without allocating gigabytes.
                self.budget.charge_metrics(metrics)?;
                let cloned = self.bindings.get(name).cloned().ok_or_else(|| {
                    EvalError::ExpressionError(format!("undefined variable '{name}'"))
                })?;
                Ok((cloned, metrics))
            }
            Expr::Array(items) => {
                if items.len() > self.limits.expr_max_collection_len {
                    return Err(EvalError::ResourceLimitExceeded {
                        reason: format!(
                            "array literal length {} exceeds max {}",
                            items.len(),
                            self.limits.expr_max_collection_len
                        ),
                    });
                }
                let container = self.budget.charge_scalar()?;
                let mut total_nodes = container.nodes;
                let mut total_bytes = container.bytes;
                let mut max_child_depth: usize = 0;
                let mut evaluated = Vec::with_capacity(items.len());
                for item in items {
                    let (val, child_metrics) = self.eval_expr(item)?;
                    total_nodes = total_nodes.saturating_add(child_metrics.nodes);
                    total_bytes = total_bytes.saturating_add(child_metrics.bytes);
                    max_child_depth = max_child_depth.max(child_metrics.depth);
                    let current_depth = max_child_depth.saturating_add(1);
                    self.budget.check_value_metrics(ValueMetrics {
                        nodes: total_nodes,
                        bytes: total_bytes,
                        depth: current_depth,
                    })?;
                    evaluated.push(val);
                }
                let depth = if evaluated.is_empty() {
                    1
                } else {
                    max_child_depth.saturating_add(1)
                };
                let metrics = ValueMetrics {
                    nodes: total_nodes,
                    bytes: total_bytes,
                    depth,
                };
                self.budget.check_value_metrics(metrics)?;
                Ok((ExprValue::Array(evaluated), metrics))
            }
            Expr::Object(entries) => {
                if entries.len() > self.limits.expr_max_collection_len {
                    return Err(EvalError::ResourceLimitExceeded {
                        reason: format!(
                            "object literal size {} exceeds max {}",
                            entries.len(),
                            self.limits.expr_max_collection_len
                        ),
                    });
                }
                let container = self.budget.charge_scalar()?;
                let mut evaluated = BTreeMap::new();
                let mut entry_metrics: BTreeMap<String, ValueMetrics> = BTreeMap::new();
                for (key, value_expr) in entries {
                    if key.len() > self.limits.expr_max_string_bytes {
                        return Err(EvalError::ResourceLimitExceeded {
                            reason: format!(
                                "object key length {} exceeds max {}",
                                key.len(),
                                self.limits.expr_max_string_bytes
                            ),
                        });
                    }
                    self.budget.charge_map_key(key.len())?;
                    let (val, child_metrics) = self.eval_expr(value_expr)?;
                    self.budget
                        .check_depth(child_metrics.depth.saturating_add(1))?;
                    evaluated.insert(key.clone(), val);
                    entry_metrics.insert(key.clone(), child_metrics);
                }
                let mut total_nodes = container.nodes;
                let mut total_bytes = container.bytes;
                let mut max_child_depth: usize = 0;
                for (key, child_metrics) in &entry_metrics {
                    total_nodes = total_nodes.saturating_add(child_metrics.nodes);
                    total_bytes = total_bytes
                        .saturating_add(24)
                        .saturating_add(key.len())
                        .saturating_add(child_metrics.bytes);
                    max_child_depth = max_child_depth.max(child_metrics.depth);
                }
                let depth = if evaluated.is_empty() {
                    1
                } else {
                    max_child_depth.saturating_add(1)
                };
                let metrics = ValueMetrics {
                    nodes: total_nodes,
                    bytes: total_bytes,
                    depth,
                };
                self.budget.check_value_metrics(metrics)?;
                Ok((ExprValue::Object(evaluated), metrics))
            }
            Expr::Unary { op, operand } => {
                let (value, _operand_metrics) = self.eval_expr(operand)?;
                let out = eval_unary(*op, &value)?;
                let metrics = self.budget.charge_scalar()?;
                Ok((out, metrics))
            }
            Expr::Binary { op, left, right } => self.eval_binary(*op, left, right),
            Expr::Conditional {
                condition,
                then_branch,
                else_branch,
            } => {
                let (cond, _cond_metrics) = self.eval_expr(condition)?;
                if cond.is_truthy() {
                    self.eval_expr(then_branch)
                } else {
                    self.eval_expr(else_branch)
                }
            }
            Expr::Member { target, field } => {
                let (base, _base_metrics) = self.eval_expr(target)?;
                match base {
                    ExprValue::Object(mut map) => {
                        let val = map.remove(field).unwrap_or(ExprValue::Null);
                        let metrics = ValueMetrics::measure(&val, self.budget.max_depth())?;
                        Ok((val, metrics))
                    }
                    other => Err(EvalError::ExpressionError(format!(
                        "cannot access property '.{field}' on value of type {}",
                        other.type_name()
                    ))),
                }
            }
            Expr::Index { target, index } => {
                let (base, _base_metrics) = self.eval_expr(target)?;
                let (idx, _idx_metrics) = self.eval_expr(index)?;
                eval_index(base, &idx, self.budget)
            }
            Expr::Call { callee, args } => {
                let mut evaluated_args = Vec::with_capacity(args.len());
                for arg in args {
                    evaluated_args.push(self.eval_expr(arg)?);
                }
                builtins::invoke_builtin(
                    callee,
                    &evaluated_args,
                    self.stdout,
                    self.workspace_dir,
                    self.limits,
                    self.budget,
                )
            }
        }
    }

    fn eval_binary(
        &mut self,
        op: BinaryOp,
        left_expr: &Expr,
        right_expr: &Expr,
    ) -> Result<(ExprValue, ValueMetrics), EvalError> {
        // Short-circuit logical operators.
        if op == BinaryOp::And {
            let (lhs, lhs_metrics) = self.eval_expr(left_expr)?;
            if !lhs.is_truthy() {
                return Ok((lhs, lhs_metrics));
            }
            return self.eval_expr(right_expr);
        }
        if op == BinaryOp::Or {
            let (lhs, lhs_metrics) = self.eval_expr(left_expr)?;
            if lhs.is_truthy() {
                return Ok((lhs, lhs_metrics));
            }
            return self.eval_expr(right_expr);
        }

        let (lhs, lhs_metrics) = self.eval_expr(left_expr)?;
        let (rhs, rhs_metrics) = self.eval_expr(right_expr)?;
        match op {
            BinaryOp::Add => eval_add(
                (lhs, lhs_metrics),
                (rhs, rhs_metrics),
                self.limits,
                self.budget,
            ),
            BinaryOp::Sub => Ok((eval_sub(&lhs, &rhs)?, self.budget.charge_scalar()?)),
            BinaryOp::Mul => eval_mul(&lhs, &rhs, self.limits, self.budget),
            BinaryOp::Div => Ok((eval_div(&lhs, &rhs)?, self.budget.charge_scalar()?)),
            BinaryOp::FloorDiv => Ok((eval_floor_div(&lhs, &rhs)?, self.budget.charge_scalar()?)),
            BinaryOp::Rem => Ok((eval_rem(&lhs, &rhs)?, self.budget.charge_scalar()?)),
            BinaryOp::Pow => Ok((eval_pow(&lhs, &rhs)?, self.budget.charge_scalar()?)),
            BinaryOp::Eq => Ok((
                ExprValue::Bool(values_equal(&lhs, &rhs)),
                self.budget.charge_scalar()?,
            )),
            BinaryOp::Ne => Ok((
                ExprValue::Bool(!values_equal(&lhs, &rhs)),
                self.budget.charge_scalar()?,
            )),
            BinaryOp::Lt => Ok((
                ExprValue::Bool(compare_values(&lhs, &rhs)? == Ordering::Less),
                self.budget.charge_scalar()?,
            )),
            BinaryOp::Le => Ok((
                ExprValue::Bool(compare_values(&lhs, &rhs)? != Ordering::Greater),
                self.budget.charge_scalar()?,
            )),
            BinaryOp::Gt => Ok((
                ExprValue::Bool(compare_values(&lhs, &rhs)? == Ordering::Greater),
                self.budget.charge_scalar()?,
            )),
            BinaryOp::Ge => Ok((
                ExprValue::Bool(compare_values(&lhs, &rhs)? != Ordering::Less),
                self.budget.charge_scalar()?,
            )),
            BinaryOp::And | BinaryOp::Or => Err(EvalError::ExpressionError(
                "unexpected logical operator dispatch".to_owned(),
            )),
        }
    }
}

fn eval_unary(op: UnaryOp, value: &ExprValue) -> Result<ExprValue, EvalError> {
    match op {
        UnaryOp::Not => Ok(ExprValue::Bool(!value.is_truthy())),
        UnaryOp::Pos => match value {
            ExprValue::Int(_) | ExprValue::Float(_) => Ok(value.clone()),
            other => Err(EvalError::ExpressionError(format!(
                "unary '+' not supported for {}",
                other.type_name()
            ))),
        },
        UnaryOp::Neg => match value {
            ExprValue::Int(num) => num
                .checked_neg()
                .map(ExprValue::Int)
                .ok_or_else(|| EvalError::ExpressionError("integer negation overflow".to_owned())),
            ExprValue::Float(num) => Ok(ExprValue::Float(-num)),
            other => Err(EvalError::ExpressionError(format!(
                "unary '-' not supported for {}",
                other.type_name()
            ))),
        },
    }
}

fn eval_add(
    (lhs, lhs_metrics): (ExprValue, ValueMetrics),
    (rhs, rhs_metrics): (ExprValue, ValueMetrics),
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(left), ExprValue::Int(right)) => {
            let sum = left.checked_add(right).ok_or_else(|| {
                EvalError::ExpressionError("integer addition overflow".to_owned())
            })?;
            Ok((ExprValue::Int(sum), budget.charge_scalar()?))
        }
        (ExprValue::Float(left), ExprValue::Float(right)) => {
            Ok((checked_float(left + right)?, budget.charge_scalar()?))
        }
        (ExprValue::Int(left), ExprValue::Float(right)) => Ok((
            checked_float(int_to_f64(left) + right)?,
            budget.charge_scalar()?,
        )),
        (ExprValue::Float(left), ExprValue::Int(right)) => Ok((
            checked_float(left + int_to_f64(right))?,
            budget.charge_scalar()?,
        )),
        (ExprValue::String(left), ExprValue::String(right)) => {
            let total = left.len().saturating_add(right.len());
            if total > limits.expr_max_string_bytes {
                return Err(EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "concatenated string size {total} exceeds max {}",
                        limits.expr_max_string_bytes
                    ),
                });
            }
            let metrics = budget.charge_string(total)?;
            let mut out = String::with_capacity(total);
            out.push_str(&left);
            out.push_str(&right);
            Ok((ExprValue::String(out), metrics))
        }
        (ExprValue::Array(mut left), ExprValue::Array(right)) => {
            let total_len = left.len().saturating_add(right.len());
            if total_len > limits.expr_max_collection_len {
                return Err(EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "concatenated array length {total_len} exceeds max {}",
                        limits.expr_max_collection_len
                    ),
                });
            }
            let container = budget.charge_scalar()?;
            let combined_nodes = lhs_metrics
                .nodes
                .saturating_add(rhs_metrics.nodes)
                .saturating_sub(1);
            let combined_bytes = lhs_metrics
                .bytes
                .saturating_add(rhs_metrics.bytes)
                .saturating_sub(container.bytes);
            let combined_depth = lhs_metrics.depth.max(rhs_metrics.depth).max(1);
            let metrics = ValueMetrics {
                nodes: combined_nodes,
                bytes: combined_bytes,
                depth: combined_depth,
            };
            budget.check_value_metrics(metrics)?;
            left.reserve(right.len());
            left.extend(right);
            Ok((ExprValue::Array(left), metrics))
        }
        (left, right) => Err(EvalError::ExpressionError(format!(
            "cannot add {} and {}",
            left.type_name(),
            right.type_name()
        ))),
    }
}

fn eval_sub(lhs: &ExprValue, rhs: &ExprValue) -> Result<ExprValue, EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(left), ExprValue::Int(right)) => left
            .checked_sub(*right)
            .map(ExprValue::Int)
            .ok_or_else(|| EvalError::ExpressionError("integer subtraction overflow".to_owned())),
        (ExprValue::Float(left), ExprValue::Float(right)) => checked_float(left - right),
        (ExprValue::Int(left), ExprValue::Float(right)) => checked_float(int_to_f64(*left) - right),
        (ExprValue::Float(left), ExprValue::Int(right)) => checked_float(left - int_to_f64(*right)),
        (left, right) => Err(EvalError::ExpressionError(format!(
            "cannot subtract {} from {}",
            right.type_name(),
            left.type_name()
        ))),
    }
}

fn eval_mul(
    lhs: &ExprValue,
    rhs: &ExprValue,
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(left), ExprValue::Int(right)) => {
            let product = left.checked_mul(*right).ok_or_else(|| {
                EvalError::ExpressionError("integer multiplication overflow".to_owned())
            })?;
            Ok((ExprValue::Int(product), budget.charge_scalar()?))
        }
        (ExprValue::Float(left), ExprValue::Float(right)) => {
            Ok((checked_float(left * right)?, budget.charge_scalar()?))
        }
        (ExprValue::Int(left), ExprValue::Float(right)) => Ok((
            checked_float(int_to_f64(*left) * right)?,
            budget.charge_scalar()?,
        )),
        (ExprValue::Float(left), ExprValue::Int(right)) => Ok((
            checked_float(left * int_to_f64(*right))?,
            budget.charge_scalar()?,
        )),
        (ExprValue::String(text), ExprValue::Int(count))
        | (ExprValue::Int(count), ExprValue::String(text)) => {
            if *count <= 0 {
                let metrics = budget.charge_string(0)?;
                return Ok((ExprValue::String(String::new()), metrics));
            }
            let repeat = usize::try_from(*count).map_err(|_| EvalError::ResourceLimitExceeded {
                reason: "string repetition count out of bounds".to_owned(),
            })?;
            let total =
                text.len()
                    .checked_mul(repeat)
                    .ok_or_else(|| EvalError::ResourceLimitExceeded {
                        reason: "string repetition length overflow".to_owned(),
                    })?;
            if total > limits.expr_max_string_bytes {
                return Err(EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "repeated string size {total} exceeds max {}",
                        limits.expr_max_string_bytes
                    ),
                });
            }
            let metrics = budget.charge_string(total)?;
            Ok((ExprValue::String(text.repeat(repeat)), metrics))
        }
        (left, right) => Err(EvalError::ExpressionError(format!(
            "cannot multiply {} and {}",
            left.type_name(),
            right.type_name()
        ))),
    }
}

fn eval_div(lhs: &ExprValue, rhs: &ExprValue) -> Result<ExprValue, EvalError> {
    let left = as_f64(lhs)?;
    let right = as_f64(rhs)?;
    if right == 0.0 {
        return Err(EvalError::ExpressionError("division by zero".to_owned()));
    }
    checked_float(left / right)
}

fn eval_floor_div(lhs: &ExprValue, rhs: &ExprValue) -> Result<ExprValue, EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(left), ExprValue::Int(right)) => {
            if *right == 0 {
                return Err(EvalError::ExpressionError(
                    "integer division by zero".to_owned(),
                ));
            }
            let quotient = left.checked_div(*right).ok_or_else(|| {
                EvalError::ExpressionError("integer division overflow".to_owned())
            })?;
            let remainder = left.checked_rem(*right).ok_or_else(|| {
                EvalError::ExpressionError("integer division overflow".to_owned())
            })?;
            if remainder != 0 && (*left < 0) != (*right < 0) {
                quotient.checked_sub(1).map(ExprValue::Int).ok_or_else(|| {
                    EvalError::ExpressionError("integer division overflow".to_owned())
                })
            } else {
                Ok(ExprValue::Int(quotient))
            }
        }
        (left, right) => {
            let num = as_f64(left)?;
            let denom = as_f64(right)?;
            if denom == 0.0 {
                return Err(EvalError::ExpressionError("division by zero".to_owned()));
            }
            checked_float((num / denom).floor())
        }
    }
}

fn eval_rem(lhs: &ExprValue, rhs: &ExprValue) -> Result<ExprValue, EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(left), ExprValue::Int(right)) => {
            if *right == 0 {
                return Err(EvalError::ExpressionError("modulo by zero".to_owned()));
            }
            left.checked_rem(*right)
                .map(ExprValue::Int)
                .ok_or_else(|| EvalError::ExpressionError("integer modulo overflow".to_owned()))
        }
        (left, right) => {
            let num = as_f64(left)?;
            let denom = as_f64(right)?;
            if denom == 0.0 {
                return Err(EvalError::ExpressionError("modulo by zero".to_owned()));
            }
            checked_float(num % denom)
        }
    }
}

fn eval_pow(lhs: &ExprValue, rhs: &ExprValue) -> Result<ExprValue, EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(base), ExprValue::Int(exp)) if *exp >= 0 => {
            let exp_u32 = u32::try_from(*exp).map_err(|_| {
                EvalError::ExpressionError("exponent exceeds integer power bounds".to_owned())
            })?;
            if exp_u32 > 63 && base.unsigned_abs() > 1 {
                return Err(EvalError::ExpressionError(
                    "integer exponentiation overflow".to_owned(),
                ));
            }
            base.checked_pow(exp_u32)
                .map(ExprValue::Int)
                .ok_or_else(|| {
                    EvalError::ExpressionError("integer exponentiation overflow".to_owned())
                })
        }
        (left, right) => {
            let base = as_f64(left)?;
            let exp = as_f64(right)?;
            checked_float(base.powf(exp))
        }
    }
}

fn eval_index(
    target: ExprValue,
    index: &ExprValue,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    match (target, index) {
        (ExprValue::Array(mut items), ExprValue::Int(raw_idx)) => {
            let resolved = resolve_sequence_index(*raw_idx, items.len())?;
            let item = items.swap_remove(resolved);
            let metrics = ValueMetrics::measure(&item, budget.max_depth())?;
            Ok((item, metrics))
        }
        (ExprValue::Object(mut map), ExprValue::String(key)) => {
            let item = map.remove(key).unwrap_or(ExprValue::Null);
            let metrics = ValueMetrics::measure(&item, budget.max_depth())?;
            Ok((item, metrics))
        }
        (ExprValue::String(text), ExprValue::Int(raw_idx)) => {
            let char_count = text.chars().count();
            let resolved = resolve_sequence_index(*raw_idx, char_count)?;
            let scalar = text.chars().nth(resolved).ok_or_else(|| {
                EvalError::ExpressionError("string index out of bounds".to_owned())
            })?;
            let out = scalar.to_string();
            let metrics = budget.charge_string(out.len())?;
            Ok((ExprValue::String(out), metrics))
        }
        (other, idx) => Err(EvalError::ExpressionError(format!(
            "cannot index {} with {}",
            other.type_name(),
            idx.type_name()
        ))),
    }
}

pub(super) fn resolve_sequence_index(raw_idx: i64, len: usize) -> Result<usize, EvalError> {
    let len_i64 = i64::try_from(len).map_err(|_| EvalError::ResourceLimitExceeded {
        reason: "sequence length out of bounds".to_owned(),
    })?;
    let adjusted = if raw_idx < 0 {
        len_i64
            .checked_add(raw_idx)
            .ok_or_else(|| EvalError::ExpressionError("index out of bounds".to_owned()))?
    } else {
        raw_idx
    };
    if adjusted < 0 || adjusted >= len_i64 {
        return Err(EvalError::ExpressionError(format!(
            "index {raw_idx} out of bounds for length {len}"
        )));
    }
    usize::try_from(adjusted)
        .map_err(|_| EvalError::ExpressionError("index out of bounds".to_owned()))
}

pub(super) fn values_equal(lhs: &ExprValue, rhs: &ExprValue) -> bool {
    match (lhs, rhs) {
        (ExprValue::Null, ExprValue::Null) => true,
        (ExprValue::Bool(left), ExprValue::Bool(right)) => left == right,
        (ExprValue::Int(left), ExprValue::Int(right)) => left == right,
        (ExprValue::Float(left), ExprValue::Float(right)) => {
            left.partial_cmp(right) == Some(Ordering::Equal)
        }
        (ExprValue::Int(left), ExprValue::Float(right)) => {
            int_to_f64(*left).partial_cmp(right) == Some(Ordering::Equal)
        }
        (ExprValue::Float(left), ExprValue::Int(right)) => {
            left.partial_cmp(&int_to_f64(*right)) == Some(Ordering::Equal)
        }
        (ExprValue::String(left), ExprValue::String(right)) => left == right,
        (ExprValue::Array(left), ExprValue::Array(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right.iter())
                    .all(|(l_item, r_item)| values_equal(l_item, r_item))
        }
        (ExprValue::Object(left), ExprValue::Object(right)) => {
            left.len() == right.len()
                && left.iter().all(|(key, l_val)| {
                    right
                        .get(key)
                        .is_some_and(|r_val| values_equal(l_val, r_val))
                })
        }
        _ => false,
    }
}

pub(super) fn compare_values(lhs: &ExprValue, rhs: &ExprValue) -> Result<Ordering, EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(left), ExprValue::Int(right)) => Ok(left.cmp(right)),
        (ExprValue::Float(left), ExprValue::Float(right)) => left
            .partial_cmp(right)
            .ok_or_else(|| EvalError::ExpressionError("cannot compare NaN values".to_owned())),
        (ExprValue::Int(left), ExprValue::Float(right)) => int_to_f64(*left)
            .partial_cmp(right)
            .ok_or_else(|| EvalError::ExpressionError("cannot compare NaN values".to_owned())),
        (ExprValue::Float(left), ExprValue::Int(right)) => left
            .partial_cmp(&int_to_f64(*right))
            .ok_or_else(|| EvalError::ExpressionError("cannot compare NaN values".to_owned())),
        (ExprValue::String(left), ExprValue::String(right)) => Ok(left.cmp(right)),
        (ExprValue::Bool(left), ExprValue::Bool(right)) => Ok(left.cmp(right)),
        (left, right) => Err(EvalError::ExpressionError(format!(
            "cannot order {} against {}",
            left.type_name(),
            right.type_name()
        ))),
    }
}

pub(super) fn as_f64(value: &ExprValue) -> Result<f64, EvalError> {
    match value {
        ExprValue::Int(num) => Ok(int_to_f64(*num)),
        ExprValue::Float(num) => Ok(*num),
        other => Err(EvalError::ExpressionError(format!(
            "expected numeric value, found {}",
            other.type_name()
        ))),
    }
}

pub(super) fn checked_float(value: f64) -> Result<ExprValue, EvalError> {
    if value.is_finite() {
        Ok(ExprValue::Float(value))
    } else {
        Err(EvalError::ExpressionError(
            "floating point operation produced NaN or infinity".to_owned(),
        ))
    }
}

pub(super) fn int_to_f64(value: i64) -> f64 {
    f64::from(i32::try_from(value).unwrap_or(0))
        + if i32::try_from(value).is_ok() {
            0.0
        } else {
            // Exact split into high/low 32-bit components avoids clippy `cast_precision_loss`.
            let high = value >> 32;
            let low = value & 0xffff_ffff;
            let high_f = f64::from(i32::try_from(high).unwrap_or(0)) * 4_294_967_296.0;
            let low_f = f64::from(u32::try_from(low).unwrap_or(0));
            high_f + low_f
        }
}
