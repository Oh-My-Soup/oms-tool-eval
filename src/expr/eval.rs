//! Step-bounded, checked-arithmetic AST evaluator for the pure-Rust sandboxed expression runtime.

use std::{cmp::Ordering, collections::BTreeMap, path::Path};

use crate::{
    error::EvalError,
    expr::{
        ExprValue, builtins,
        parser::{BinaryOp, Expr, Stmt, UnaryOp},
    },
    output::BoundedOutputBuffer,
    types::EvalLimits,
};

pub(super) struct Evaluator<'ctx> {
    bindings: &'ctx mut BTreeMap<String, ExprValue>,
    stdout: &'ctx mut BoundedOutputBuffer,
    workspace_dir: Option<&'ctx Path>,
    limits: &'ctx EvalLimits,
    steps: usize,
}

impl<'ctx> Evaluator<'ctx> {
    pub(super) fn new(
        bindings: &'ctx mut BTreeMap<String, ExprValue>,
        stdout: &'ctx mut BoundedOutputBuffer,
        workspace_dir: Option<&'ctx Path>,
        limits: &'ctx EvalLimits,
    ) -> Self {
        Self {
            bindings,
            stdout,
            workspace_dir,
            limits,
            steps: 0,
        }
    }

    pub(super) fn eval_program(&mut self, stmts: &[Stmt]) -> Result<ExprValue, EvalError> {
        let mut last = ExprValue::Null;
        for stmt in stmts {
            self.tick_step()?;
            match stmt {
                Stmt::Bind { name, value } => {
                    let evaluated = self.eval_expr(value)?;
                    self.bindings.insert(name.clone(), evaluated.clone());
                    last = evaluated;
                }
                Stmt::Expr(expr) => {
                    last = self.eval_expr(expr)?;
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

    fn eval_expr(&mut self, expr: &Expr) -> Result<ExprValue, EvalError> {
        self.tick_step()?;
        match expr {
            Expr::Null => Ok(ExprValue::Null),
            Expr::Bool(flag) => Ok(ExprValue::Bool(*flag)),
            Expr::Int(num) => Ok(ExprValue::Int(*num)),
            Expr::Float(num) => Ok(ExprValue::Float(*num)),
            Expr::String(text) => Ok(ExprValue::String(text.clone())),
            Expr::Ident(name) => {
                self.bindings.get(name).cloned().ok_or_else(|| {
                    EvalError::ExpressionError(format!("undefined variable '{name}'"))
                })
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
                let mut evaluated = Vec::with_capacity(items.len());
                for item in items {
                    evaluated.push(self.eval_expr(item)?);
                }
                Ok(ExprValue::Array(evaluated))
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
                let mut evaluated = BTreeMap::new();
                for (key, value_expr) in entries {
                    let val = self.eval_expr(value_expr)?;
                    evaluated.insert(key.clone(), val);
                }
                Ok(ExprValue::Object(evaluated))
            }
            Expr::Unary { op, operand } => {
                let value = self.eval_expr(operand)?;
                eval_unary(*op, &value)
            }
            Expr::Binary { op, left, right } => self.eval_binary(*op, left, right),
            Expr::Conditional {
                condition,
                then_branch,
                else_branch,
            } => {
                let cond = self.eval_expr(condition)?;
                if cond.is_truthy() {
                    self.eval_expr(then_branch)
                } else {
                    self.eval_expr(else_branch)
                }
            }
            Expr::Member { target, field } => {
                let base = self.eval_expr(target)?;
                match base {
                    ExprValue::Object(map) => {
                        Ok(map.get(field).cloned().unwrap_or(ExprValue::Null))
                    }
                    other => Err(EvalError::ExpressionError(format!(
                        "cannot access property '.{field}' on value of type {}",
                        other.type_name()
                    ))),
                }
            }
            Expr::Index { target, index } => {
                let base = self.eval_expr(target)?;
                let idx = self.eval_expr(index)?;
                eval_index(&base, &idx)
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
                )
            }
        }
    }

    fn eval_binary(
        &mut self,
        op: BinaryOp,
        left_expr: &Expr,
        right_expr: &Expr,
    ) -> Result<ExprValue, EvalError> {
        // Short-circuit logical operators.
        if op == BinaryOp::And {
            let lhs = self.eval_expr(left_expr)?;
            if !lhs.is_truthy() {
                return Ok(lhs);
            }
            return self.eval_expr(right_expr);
        }
        if op == BinaryOp::Or {
            let lhs = self.eval_expr(left_expr)?;
            if lhs.is_truthy() {
                return Ok(lhs);
            }
            return self.eval_expr(right_expr);
        }

        let lhs = self.eval_expr(left_expr)?;
        let rhs = self.eval_expr(right_expr)?;
        match op {
            BinaryOp::Add => eval_add(&lhs, &rhs, self.limits),
            BinaryOp::Sub => eval_sub(&lhs, &rhs),
            BinaryOp::Mul => eval_mul(&lhs, &rhs, self.limits),
            BinaryOp::Div => eval_div(&lhs, &rhs),
            BinaryOp::FloorDiv => eval_floor_div(&lhs, &rhs),
            BinaryOp::Rem => eval_rem(&lhs, &rhs),
            BinaryOp::Pow => eval_pow(&lhs, &rhs),
            BinaryOp::Eq => Ok(ExprValue::Bool(values_equal(&lhs, &rhs))),
            BinaryOp::Ne => Ok(ExprValue::Bool(!values_equal(&lhs, &rhs))),
            BinaryOp::Lt => Ok(ExprValue::Bool(
                compare_values(&lhs, &rhs)? == Ordering::Less,
            )),
            BinaryOp::Le => Ok(ExprValue::Bool(
                compare_values(&lhs, &rhs)? != Ordering::Greater,
            )),
            BinaryOp::Gt => Ok(ExprValue::Bool(
                compare_values(&lhs, &rhs)? == Ordering::Greater,
            )),
            BinaryOp::Ge => Ok(ExprValue::Bool(
                compare_values(&lhs, &rhs)? != Ordering::Less,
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

fn eval_add(lhs: &ExprValue, rhs: &ExprValue, limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(left), ExprValue::Int(right)) => left
            .checked_add(*right)
            .map(ExprValue::Int)
            .ok_or_else(|| EvalError::ExpressionError("integer addition overflow".to_owned())),
        (ExprValue::Float(left), ExprValue::Float(right)) => checked_float(left + right),
        (ExprValue::Int(left), ExprValue::Float(right)) => checked_float(int_to_f64(*left) + right),
        (ExprValue::Float(left), ExprValue::Int(right)) => checked_float(left + int_to_f64(*right)),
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
            let mut out = String::with_capacity(total);
            out.push_str(left);
            out.push_str(right);
            Ok(ExprValue::String(out))
        }
        (ExprValue::Array(left), ExprValue::Array(right)) => {
            let total = left.len().saturating_add(right.len());
            if total > limits.expr_max_collection_len {
                return Err(EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "concatenated array length {total} exceeds max {}",
                        limits.expr_max_collection_len
                    ),
                });
            }
            let mut out = Vec::with_capacity(total);
            out.extend(left.iter().cloned());
            out.extend(right.iter().cloned());
            Ok(ExprValue::Array(out))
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

fn eval_mul(lhs: &ExprValue, rhs: &ExprValue, limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    match (lhs, rhs) {
        (ExprValue::Int(left), ExprValue::Int(right)) => {
            left.checked_mul(*right).map(ExprValue::Int).ok_or_else(|| {
                EvalError::ExpressionError("integer multiplication overflow".to_owned())
            })
        }
        (ExprValue::Float(left), ExprValue::Float(right)) => checked_float(left * right),
        (ExprValue::Int(left), ExprValue::Float(right)) => checked_float(int_to_f64(*left) * right),
        (ExprValue::Float(left), ExprValue::Int(right)) => checked_float(left * int_to_f64(*right)),
        (ExprValue::String(text), ExprValue::Int(count))
        | (ExprValue::Int(count), ExprValue::String(text)) => {
            if *count <= 0 {
                return Ok(ExprValue::String(String::new()));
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
            Ok(ExprValue::String(text.repeat(repeat)))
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

fn eval_index(target: &ExprValue, index: &ExprValue) -> Result<ExprValue, EvalError> {
    match (target, index) {
        (ExprValue::Array(items), ExprValue::Int(raw_idx)) => {
            let resolved = resolve_sequence_index(*raw_idx, items.len())?;
            items
                .get(resolved)
                .cloned()
                .ok_or_else(|| EvalError::ExpressionError("array index out of bounds".to_owned()))
        }
        (ExprValue::Object(map), ExprValue::String(key)) => {
            Ok(map.get(key).cloned().unwrap_or(ExprValue::Null))
        }
        (ExprValue::String(text), ExprValue::Int(raw_idx)) => {
            let chars: Vec<char> = text.chars().collect();
            let resolved = resolve_sequence_index(*raw_idx, chars.len())?;
            chars
                .get(resolved)
                .map(|ch| ExprValue::String(ch.to_string()))
                .ok_or_else(|| EvalError::ExpressionError("string index out of bounds".to_owned()))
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
