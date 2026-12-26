//! Collection and JSON built-in transforms for the pure-Rust sandboxed expression evaluator.

use std::collections::BTreeMap;

use crate::{
    error::EvalError,
    expr::{
        ExprValue,
        budget::{ValueBudget, ValueMetrics, stringify_json_bounded},
        builtins::{expect_exact_args, expect_int, expect_str, scalar},
        eval::{compare_values, values_equal},
    },
    types::EvalLimits,
};

pub(super) fn builtin_json_parse(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("json_parse", args, 1)?;
    let Some((text_val, _)) = checked.first() else {
        return Err(EvalError::ExpressionError("missing JSON text".to_owned()));
    };
    let raw = expect_str("json_parse", text_val)?;
    let parsed: serde_json::Value = serde_json::from_str(raw)
        .map_err(|error| EvalError::ExpressionError(format!("invalid JSON: {error}")))?;
    ExprValue::from_json_bounded(&parsed, limits, budget, 0)
}

pub(super) fn builtin_json_stringify(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("json_stringify", args, 1)?;
    let Some((val, _)) = checked.first() else {
        return Err(EvalError::ExpressionError("missing value".to_owned()));
    };
    let encoded = stringify_json_bounded(val, limits)?;
    let metrics = budget.charge_string(encoded.len())?;
    Ok((ExprValue::String(encoded), metrics))
}

pub(super) fn builtin_keys(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("keys", args, 1)?;
    let Some((ExprValue::Object(map), _)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "keys() expects an object".to_owned(),
        ));
    };
    let container = budget.charge_scalar()?;
    let mut total_nodes = container.nodes;
    let mut total_bytes = container.bytes;
    let mut out = Vec::with_capacity(map.len());
    for key in map.keys() {
        let item_metrics = budget.charge_string(key.len())?;
        total_nodes = total_nodes.saturating_add(item_metrics.nodes);
        total_bytes = total_bytes.saturating_add(item_metrics.bytes);
        out.push(ExprValue::String(key.clone()));
    }
    let metrics = ValueMetrics {
        nodes: total_nodes,
        bytes: total_bytes,
        depth: 1,
    };
    budget.check_value_metrics(metrics)?;
    Ok((ExprValue::Array(out), metrics))
}

pub(super) fn builtin_values(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("values", args, 1)?;
    let Some((ExprValue::Object(map), _)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "values() expects an object".to_owned(),
        ));
    };
    let container = budget.charge_scalar()?;
    let mut total_nodes = container.nodes;
    let mut total_bytes = container.bytes;
    let mut max_child_depth: usize = 0;
    let mut out = Vec::with_capacity(map.len());
    for val in map.values() {
        let child = ValueMetrics::measure(val, budget.max_depth())?;
        budget.charge_metrics(child)?;
        total_nodes = total_nodes.saturating_add(child.nodes);
        total_bytes = total_bytes.saturating_add(child.bytes);
        max_child_depth = max_child_depth.max(child.depth);
        out.push(val.clone());
    }
    let metrics = ValueMetrics {
        nodes: total_nodes,
        bytes: total_bytes,
        depth: if out.is_empty() {
            1
        } else {
            max_child_depth.saturating_add(1)
        },
    };
    budget.check_value_metrics(metrics)?;
    Ok((ExprValue::Array(out), metrics))
}

pub(super) fn builtin_has(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("has", args, 2)?;
    let (Some((ExprValue::Object(map), _)), Some((key_val, _))) = (checked.first(), checked.get(1))
    else {
        return Err(EvalError::ExpressionError(
            "has() expects (object, key)".to_owned(),
        ));
    };
    Ok(ExprValue::Bool(
        map.contains_key(expect_str("has", key_val)?),
    ))
}

pub(super) fn builtin_get(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    if args.len() != 2 && args.len() != 3 {
        return Err(EvalError::ExpressionError(
            "get() expects (object, key) or (object, key, default)".to_owned(),
        ));
    }
    let (Some((ExprValue::Object(map), _)), Some((key_val, _))) = (args.first(), args.get(1))
    else {
        return Err(EvalError::ExpressionError(
            "get() expects an object and key string".to_owned(),
        ));
    };
    let key = expect_str("get", key_val)?;
    if let Some(found) = map.get(key) {
        let metrics = ValueMetrics::measure(found, budget.max_depth())?;
        budget.charge_metrics(metrics)?;
        return Ok((found.clone(), metrics));
    }
    if let Some((default_val, default_metrics)) = args.get(2) {
        budget.charge_metrics(*default_metrics)?;
        return Ok((default_val.clone(), *default_metrics));
    }
    scalar(ExprValue::Null, budget)
}

pub(super) fn builtin_merge(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("merge", args, 2)?;
    let (
        Some((ExprValue::Object(left), left_metrics)),
        Some((ExprValue::Object(right), right_metrics)),
    ) = (checked.first(), checked.get(1))
    else {
        return Err(EvalError::ExpressionError(
            "merge() expects two objects".to_owned(),
        ));
    };
    budget.charge_metrics(*left_metrics)?;
    budget.charge_metrics(*right_metrics)?;
    let mut merged: BTreeMap<String, ExprValue> = left.clone();
    for (key, val) in right {
        if !merged.contains_key(key) && merged.len() >= limits.expr_max_collection_len {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "merged object key count exceeds max {}",
                    limits.expr_max_collection_len
                ),
            });
        }
        merged.insert(key.clone(), val.clone());
    }
    let merged_val = ExprValue::Object(merged);
    let metrics = ValueMetrics::measure(&merged_val, budget.max_depth())?;
    budget.check_value_metrics(metrics)?;
    Ok((merged_val, metrics))
}

pub(super) fn builtin_sort(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("sort", args, 1)?;
    let Some((ExprValue::Array(items), arr_metrics)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "sort() expects an array".to_owned(),
        ));
    };
    budget.charge_metrics(*arr_metrics)?;
    let mut sorted = items.clone();
    let mut cmp_err: Option<EvalError> = None;
    sorted.sort_by(|lhs, rhs| {
        if cmp_err.is_some() {
            return std::cmp::Ordering::Equal;
        }
        match compare_values(lhs, rhs) {
            Ok(ord) => ord,
            Err(err) => {
                cmp_err = Some(err);
                std::cmp::Ordering::Equal
            }
        }
    });
    if let Some(err) = cmp_err {
        return Err(err);
    }
    Ok((ExprValue::Array(sorted), *arr_metrics))
}

pub(super) fn builtin_reverse(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("reverse", args, 1)?;
    match checked.first() {
        Some((ExprValue::Array(items), arr_metrics)) => {
            budget.charge_metrics(*arr_metrics)?;
            let mut out = items.clone();
            out.reverse();
            Ok((ExprValue::Array(out), *arr_metrics))
        }
        Some((ExprValue::String(text), _)) => {
            let metrics = budget.charge_string(text.len())?;
            Ok((ExprValue::String(text.chars().rev().collect()), metrics))
        }
        Some((other, _)) => Err(EvalError::ExpressionError(format!(
            "reverse() not supported for {}",
            other.type_name()
        ))),
        None => Err(EvalError::ExpressionError("missing argument".to_owned())),
    }
}

pub(super) fn builtin_unique(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("unique", args, 1)?;
    let Some((ExprValue::Array(items), _)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "unique() expects an array".to_owned(),
        ));
    };
    let container = budget.charge_scalar()?;
    let mut total_nodes = container.nodes;
    let mut total_bytes = container.bytes;
    let mut max_child_depth: usize = 0;
    let mut out: Vec<ExprValue> = Vec::new();
    for item in items {
        if !out.iter().any(|existing| values_equal(existing, item)) {
            let child = ValueMetrics::measure(item, budget.max_depth())?;
            budget.charge_metrics(child)?;
            total_nodes = total_nodes.saturating_add(child.nodes);
            total_bytes = total_bytes.saturating_add(child.bytes);
            max_child_depth = max_child_depth.max(child.depth);
            out.push(item.clone());
        }
    }
    let metrics = ValueMetrics {
        nodes: total_nodes,
        bytes: total_bytes,
        depth: if out.is_empty() {
            1
        } else {
            max_child_depth.saturating_add(1)
        },
    };
    budget.check_value_metrics(metrics)?;
    Ok((ExprValue::Array(out), metrics))
}

pub(super) fn builtin_range(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let (start, end) = match args {
        [(end_val, _)] => (0i64, expect_int("range", end_val)?),
        [(start_val, _), (end_val, _)] => (
            expect_int("range", start_val)?,
            expect_int("range", end_val)?,
        ),
        _ => {
            return Err(EvalError::ExpressionError(
                "range() expects (end) or (start, end)".to_owned(),
            ));
        }
    };
    if end <= start {
        let container = budget.charge_scalar()?;
        return Ok((
            ExprValue::Array(Vec::new()),
            ValueMetrics {
                nodes: container.nodes,
                bytes: container.bytes,
                depth: 1,
            },
        ));
    }
    let span = end
        .checked_sub(start)
        .ok_or_else(|| EvalError::ResourceLimitExceeded {
            reason: "range() span overflow".to_owned(),
        })?;
    let count = usize::try_from(span).map_err(|_| EvalError::ResourceLimitExceeded {
        reason: "range() length exceeds bounds".to_owned(),
    })?;
    if count > limits.expr_max_collection_len {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "range() length {count} exceeds max {}",
                limits.expr_max_collection_len
            ),
        });
    }
    let scalar_cost = ValueMetrics::scalar();
    let total_nodes = count.saturating_add(1);
    let total_bytes = total_nodes.saturating_mul(scalar_cost.bytes);
    let metrics = ValueMetrics {
        nodes: total_nodes,
        bytes: total_bytes,
        depth: 1,
    };
    budget.charge_metrics(metrics)?;
    let mut out = Vec::with_capacity(count);
    let mut current = start;
    while current < end {
        out.push(ExprValue::Int(current));
        current = current.saturating_add(1);
    }
    Ok((ExprValue::Array(out), metrics))
}

pub(super) fn builtin_pluck(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("pluck", args, 2)?;
    let (Some((ExprValue::Array(items), _)), Some((field_val, _))) =
        (checked.first(), checked.get(1))
    else {
        return Err(EvalError::ExpressionError(
            "pluck() expects (array_of_objects, field_name)".to_owned(),
        ));
    };
    let field = expect_str("pluck", field_val)?;
    let container = budget.charge_scalar()?;
    let mut total_nodes = container.nodes;
    let mut total_bytes = container.bytes;
    let mut max_child_depth: usize = 0;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let picked = match item {
            ExprValue::Object(map) => map.get(field),
            _ => None,
        };
        if let Some(found) = picked {
            let child = ValueMetrics::measure(found, budget.max_depth())?;
            budget.charge_metrics(child)?;
            total_nodes = total_nodes.saturating_add(child.nodes);
            total_bytes = total_bytes.saturating_add(child.bytes);
            max_child_depth = max_child_depth.max(child.depth);
            out.push(found.clone());
        } else {
            let child = budget.charge_scalar()?;
            total_nodes = total_nodes.saturating_add(child.nodes);
            total_bytes = total_bytes.saturating_add(child.bytes);
            out.push(ExprValue::Null);
        }
    }
    let metrics = ValueMetrics {
        nodes: total_nodes,
        bytes: total_bytes,
        depth: if out.is_empty() {
            1
        } else {
            max_child_depth.saturating_add(1)
        },
    };
    budget.check_value_metrics(metrics)?;
    Ok((ExprValue::Array(out), metrics))
}

pub(super) fn builtin_filter_eq(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("filter_eq", args, 3)?;
    let (Some((ExprValue::Array(items), _)), Some((field_val, _)), Some((expected, _))) =
        (checked.first(), checked.get(1), checked.get(2))
    else {
        return Err(EvalError::ExpressionError(
            "filter_eq() expects (array_of_objects, field_name, value)".to_owned(),
        ));
    };
    let field = expect_str("filter_eq", field_val)?;
    let container = budget.charge_scalar()?;
    let mut total_nodes = container.nodes;
    let mut total_bytes = container.bytes;
    let mut max_child_depth: usize = 0;
    let mut out = Vec::new();
    for item in items {
        if let ExprValue::Object(map) = item {
            if map
                .get(field)
                .is_some_and(|val| values_equal(val, expected))
            {
                let child = ValueMetrics::measure(item, budget.max_depth())?;
                budget.charge_metrics(child)?;
                total_nodes = total_nodes.saturating_add(child.nodes);
                total_bytes = total_bytes.saturating_add(child.bytes);
                max_child_depth = max_child_depth.max(child.depth);
                out.push(item.clone());
            }
        }
    }
    let metrics = ValueMetrics {
        nodes: total_nodes,
        bytes: total_bytes,
        depth: if out.is_empty() {
            1
        } else {
            max_child_depth.saturating_add(1)
        },
    };
    budget.check_value_metrics(metrics)?;
    Ok((ExprValue::Array(out), metrics))
}
