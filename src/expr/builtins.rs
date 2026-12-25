//! Built-in pure functions and workspace-confined `oms_read`/`oms_json` helpers for `expr`.

use std::path::Path;

use oms_platform_fs_safe::ConfinedRoot;

use crate::{
    error::EvalError,
    expr::{
        ExprValue,
        budget::{
            BoundedUtf8Writer, ValueBudget, ValueMetrics, push_bounded_char, push_bounded_str,
            stringify_display_bounded, write_display_bounded, write_display_to_output_buffer,
        },
        collections::{
            builtin_filter_eq, builtin_get, builtin_has, builtin_json_parse,
            builtin_json_stringify, builtin_keys, builtin_merge, builtin_pluck, builtin_range,
            builtin_reverse, builtin_sort, builtin_unique, builtin_values,
        },
        eval::{as_f64, checked_float, compare_values, int_to_f64, values_equal},
    },
    output::{BoundedOutputBuffer, truncate_with_notice},
    types::EvalLimits,
};

pub(super) fn invoke_builtin(
    name: &str,
    args: &[(ExprValue, ValueMetrics)],
    stdout: &mut BoundedOutputBuffer,
    workspace_dir: Option<&Path>,
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    match name {
        "print" => builtin_print(args, stdout, limits, budget),
        "len" => scalar(builtin_len(args)?, budget),
        "type_of" => builtin_type_of(args, budget),
        "to_string" => builtin_to_string(args, limits, budget),
        "to_int" => scalar(builtin_to_int(args)?, budget),
        "to_float" => scalar(builtin_to_float(args)?, budget),
        "to_bool" => scalar(builtin_to_bool(args)?, budget),
        "abs" => scalar(builtin_abs(args)?, budget),
        "min" => builtin_min_max(args, false, budget),
        "max" => builtin_min_max(args, true, budget),
        "floor" => scalar(builtin_float_unary(args, f64::floor)?, budget),
        "ceil" => scalar(builtin_float_unary(args, f64::ceil)?, budget),
        "round" => scalar(builtin_float_unary(args, f64::round)?, budget),
        "sqrt" => scalar(builtin_sqrt(args)?, budget),
        "sum" => scalar(builtin_sum(args)?, budget),
        "avg" => scalar(builtin_avg(args)?, budget),
        "lower" => builtin_str_case(args, "lower", false, limits, budget),
        "upper" => builtin_str_case(args, "upper", true, limits, budget),
        "trim" => builtin_str_trim(args, "trim", str::trim, limits, budget),
        "trim_start" => builtin_str_trim(args, "trim_start", str::trim_start, limits, budget),
        "trim_end" => builtin_str_trim(args, "trim_end", str::trim_end, limits, budget),
        "lines" => builtin_lines(args, limits, budget),
        "split" => builtin_split(args, limits, budget),
        "join" => builtin_join(args, limits, budget),
        "replace" => builtin_replace(args, limits, budget),
        "contains" => scalar(builtin_contains(args)?, budget),
        "starts_with" => scalar(builtin_starts_ends(args, true)?, budget),
        "ends_with" => scalar(builtin_starts_ends(args, false)?, budget),
        "substr" => builtin_substr(args, limits, budget),
        "json_parse" => builtin_json_parse(args, limits, budget),
        "json_stringify" => builtin_json_stringify(args, limits, budget),
        "keys" => builtin_keys(args, budget),
        "values" => builtin_values(args, budget),
        "has" => scalar(builtin_has(args)?, budget),
        "get" => builtin_get(args, budget),
        "merge" => builtin_merge(args, limits, budget),
        "sort" => builtin_sort(args, budget),
        "reverse" => builtin_reverse(args, budget),
        "unique" => builtin_unique(args, budget),
        "range" => builtin_range(args, limits, budget),
        "pluck" => builtin_pluck(args, budget),
        "filter_eq" => builtin_filter_eq(args, budget),
        "oms_read" => builtin_oms_read(args, workspace_dir, limits, budget),
        "oms_json" => builtin_oms_json(args, workspace_dir, limits, budget),
        "oms_truncate" => builtin_oms_truncate(args, limits, budget),
        "oms_workspace" => builtin_oms_workspace(args, workspace_dir, budget),
        unknown => Err(EvalError::ExpressionError(format!(
            "unknown function '{unknown}'"
        ))),
    }
}

pub(super) fn scalar(
    value: ExprValue,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let metrics = budget.charge_scalar()?;
    Ok((value, metrics))
}

pub(super) fn expect_exact_args<'args>(
    name: &str,
    args: &'args [(ExprValue, ValueMetrics)],
    expected: usize,
) -> Result<&'args [(ExprValue, ValueMetrics)], EvalError> {
    if args.len() != expected {
        return Err(EvalError::ExpressionError(format!(
            "{name}() expects {expected} argument(s), got {}",
            args.len()
        )));
    }
    Ok(args)
}

pub(super) fn expect_str<'val>(name: &str, value: &'val ExprValue) -> Result<&'val str, EvalError> {
    match value {
        ExprValue::String(text) => Ok(text.as_str()),
        other => Err(EvalError::ExpressionError(format!(
            "{name}() expected string argument, found {}",
            other.type_name()
        ))),
    }
}

pub(super) fn expect_int(name: &str, value: &ExprValue) -> Result<i64, EvalError> {
    match value {
        ExprValue::Int(num) => Ok(*num),
        other => Err(EvalError::ExpressionError(format!(
            "{name}() expected integer argument, found {}",
            other.type_name()
        ))),
    }
}

fn builtin_print(
    args: &[(ExprValue, ValueMetrics)],
    stdout: &mut BoundedOutputBuffer,
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    for (index, (item, _metrics)) in args.iter().enumerate() {
        if stdout.is_truncated() {
            break;
        }
        if index > 0 {
            stdout.push_str(" ");
        }
        write_display_to_output_buffer(item, stdout, limits.expr_max_ast_depth);
    }
    stdout.push_str("\n");
    scalar(ExprValue::Null, budget)
}

fn builtin_len(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("len", args, 1)?;
    let count = match checked.first().map(|(val, _)| val) {
        Some(ExprValue::String(text)) => text.chars().count(),
        Some(ExprValue::Array(items)) => items.len(),
        Some(ExprValue::Object(map)) => map.len(),
        Some(other) => {
            return Err(EvalError::ExpressionError(format!(
                "len() not supported for {}",
                other.type_name()
            )));
        }
        None => 0,
    };
    let count_i64 = i64::try_from(count).map_err(|_| EvalError::ResourceLimitExceeded {
        reason: "len overflow".to_owned(),
    })?;
    Ok(ExprValue::Int(count_i64))
}

fn builtin_type_of(
    args: &[(ExprValue, ValueMetrics)],
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("type_of", args, 1)?;
    let tag = checked.first().map_or("null", |(val, _)| val.type_name());
    let metrics = budget.charge_string(tag.len())?;
    Ok((ExprValue::String(tag.to_owned()), metrics))
}

fn builtin_to_string(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("to_string", args, 1)?;
    let rendered = match checked.first() {
        Some((val, _)) => stringify_display_bounded(val, limits)?,
        None => String::new(),
    };
    let metrics = budget.charge_string(rendered.len())?;
    Ok((ExprValue::String(rendered), metrics))
}

fn builtin_to_int(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("to_int", args, 1)?;
    match checked.first().map(|(val, _)| val) {
        Some(ExprValue::Int(num)) => Ok(ExprValue::Int(*num)),
        Some(ExprValue::Bool(flag)) => Ok(ExprValue::Int(i64::from(*flag))),
        Some(ExprValue::String(text)) => text
            .trim()
            .parse::<i64>()
            .map(ExprValue::Int)
            .map_err(|_| EvalError::ExpressionError(format!("cannot parse '{text}' as int"))),
        Some(ExprValue::Float(num)) => {
            let truncated = num.trunc();
            let text = format!("{truncated:.0}");
            text.parse::<i64>()
                .map(ExprValue::Int)
                .map_err(|_| EvalError::ExpressionError("float out of integer range".to_owned()))
        }
        Some(other) => Err(EvalError::ExpressionError(format!(
            "cannot convert {} to int",
            other.type_name()
        ))),
        None => Err(EvalError::ExpressionError("missing argument".to_owned())),
    }
}

fn builtin_to_float(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("to_float", args, 1)?;
    match checked.first().map(|(val, _)| val) {
        Some(ExprValue::Int(num)) => Ok(ExprValue::Float(int_to_f64(*num))),
        Some(ExprValue::Float(num)) => Ok(ExprValue::Float(*num)),
        Some(ExprValue::String(text)) => {
            let parsed = text.trim().parse::<f64>().map_err(|_| {
                EvalError::ExpressionError(format!("cannot parse '{text}' as float"))
            })?;
            checked_float(parsed)
        }
        Some(other) => Err(EvalError::ExpressionError(format!(
            "cannot convert {} to float",
            other.type_name()
        ))),
        None => Err(EvalError::ExpressionError("missing argument".to_owned())),
    }
}

fn builtin_to_bool(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("to_bool", args, 1)?;
    Ok(ExprValue::Bool(
        checked.first().is_some_and(|(val, _)| val.is_truthy()),
    ))
}

fn builtin_abs(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("abs", args, 1)?;
    match checked.first().map(|(val, _)| val) {
        Some(ExprValue::Int(num)) => num
            .checked_abs()
            .map(ExprValue::Int)
            .ok_or_else(|| EvalError::ExpressionError("abs() integer overflow".to_owned())),
        Some(ExprValue::Float(num)) => Ok(ExprValue::Float(num.abs())),
        Some(other) => Err(EvalError::ExpressionError(format!(
            "abs() expected number, found {}",
            other.type_name()
        ))),
        None => Err(EvalError::ExpressionError("missing argument".to_owned())),
    }
}

fn builtin_min_max(
    args: &[(ExprValue, ValueMetrics)],
    want_max: bool,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let name = if want_max { "max" } else { "min" };
    let best_ref: &ExprValue = match args {
        [(ExprValue::Array(list), _)] => {
            let mut best = list.first().ok_or_else(|| {
                EvalError::ExpressionError(format!("{name}() cannot operate on an empty array"))
            })?;
            for candidate in list.iter().skip(1) {
                let ord = compare_values(candidate, best)?;
                let is_better = if want_max { ord.is_gt() } else { ord.is_lt() };
                if is_better {
                    best = candidate;
                }
            }
            best
        }
        multiple if !multiple.is_empty() => {
            let mut best = multiple.first().map(|(val, _)| val).ok_or_else(|| {
                EvalError::ExpressionError(format!("{name}() requires at least one item"))
            })?;
            for (candidate, _) in multiple.iter().skip(1) {
                let ord = compare_values(candidate, best)?;
                let is_better = if want_max { ord.is_gt() } else { ord.is_lt() };
                if is_better {
                    best = candidate;
                }
            }
            best
        }
        _ => {
            return Err(EvalError::ExpressionError(format!(
                "{name}() requires at least one item"
            )));
        }
    };
    let metrics = ValueMetrics::measure(best_ref, budget.max_depth())?;
    budget.charge_metrics(metrics)?;
    Ok((best_ref.clone(), metrics))
}

fn builtin_float_unary(
    args: &[(ExprValue, ValueMetrics)],
    op: fn(f64) -> f64,
) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("math", args, 1)?;
    let (num, _) = checked
        .first()
        .ok_or_else(|| EvalError::ExpressionError("missing numeric argument".to_owned()))?;
    checked_float(op(as_f64(num)?))
}

fn builtin_sqrt(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("sqrt", args, 1)?;
    let (num, _) = checked
        .first()
        .ok_or_else(|| EvalError::ExpressionError("missing numeric argument".to_owned()))?;
    let val = as_f64(num)?;
    if val < 0.0 {
        return Err(EvalError::ExpressionError(
            "sqrt() domain error: negative input".to_owned(),
        ));
    }
    checked_float(val.sqrt())
}

fn builtin_sum(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("sum", args, 1)?;
    let Some((ExprValue::Array(items), _)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "sum() expects an array of numbers".to_owned(),
        ));
    };
    let mut all_ints = true;
    let mut int_acc: i64 = 0;
    let mut float_acc: f64 = 0.0;
    for item in items {
        match item {
            ExprValue::Int(num) => {
                if all_ints {
                    if let Some(next) = int_acc.checked_add(*num) {
                        int_acc = next;
                    } else {
                        all_ints = false;
                        float_acc = int_to_f64(int_acc) + int_to_f64(*num);
                    }
                } else {
                    float_acc += int_to_f64(*num);
                }
            }
            ExprValue::Float(num) => {
                if all_ints {
                    all_ints = false;
                    float_acc = int_to_f64(int_acc) + *num;
                } else {
                    float_acc += *num;
                }
            }
            other => {
                return Err(EvalError::ExpressionError(format!(
                    "sum() encountered non-numeric element {}",
                    other.type_name()
                )));
            }
        }
    }
    if all_ints {
        Ok(ExprValue::Int(int_acc))
    } else {
        checked_float(float_acc)
    }
}

fn builtin_avg(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("avg", args, 1)?;
    let Some((ExprValue::Array(items), _)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "avg() expects a non-empty array of numbers".to_owned(),
        ));
    };
    if items.is_empty() {
        return Err(EvalError::ExpressionError(
            "avg() cannot divide by empty array".to_owned(),
        ));
    }
    let total = builtin_sum(args)?;
    let count_i64 = i64::try_from(items.len()).map_err(|_| EvalError::ResourceLimitExceeded {
        reason: "avg count overflow".to_owned(),
    })?;
    checked_float(as_f64(&total)? / int_to_f64(count_i64))
}

fn builtin_str_case(
    args: &[(ExprValue, ValueMetrics)],
    name: &str,
    to_upper: bool,
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args(name, args, 1)?;
    let (text_val, _) = checked
        .first()
        .ok_or_else(|| EvalError::ExpressionError("missing string argument".to_owned()))?;
    let text = expect_str(name, text_val)?;
    let max_bytes = limits.expr_max_string_bytes;
    let mut out = String::new();
    for (byte_idx, scalar) in text.char_indices() {
        if to_upper {
            for mapped in scalar.to_uppercase() {
                push_bounded_char(&mut out, mapped, max_bytes, name)?;
            }
        } else if scalar == 'Σ' {
            let before = text.get(..byte_idx).unwrap_or_default();
            let after = text
                .get(byte_idx.saturating_add(scalar.len_utf8())..)
                .unwrap_or_default();
            let preceded_by_cased = before.chars().next_back().is_some_and(char::is_alphabetic);
            let followed_by_cased = after.chars().next().is_some_and(char::is_alphabetic);
            let mapped = if preceded_by_cased && !followed_by_cased {
                'ς'
            } else {
                'σ'
            };
            push_bounded_char(&mut out, mapped, max_bytes, name)?;
        } else {
            for mapped in scalar.to_lowercase() {
                push_bounded_char(&mut out, mapped, max_bytes, name)?;
            }
        }
    }
    let metrics = budget.charge_string(out.len())?;
    Ok((ExprValue::String(out), metrics))
}

fn builtin_str_trim(
    args: &[(ExprValue, ValueMetrics)],
    name: &str,
    op: fn(&str) -> &str,
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args(name, args, 1)?;
    let (text_val, _) = checked
        .first()
        .ok_or_else(|| EvalError::ExpressionError("missing string argument".to_owned()))?;
    let trimmed = op(expect_str(name, text_val)?);
    if trimmed.len() > limits.expr_max_string_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "{name}() result exceeded max string bytes ({})",
                limits.expr_max_string_bytes
            ),
        });
    }
    let metrics = budget.charge_string(trimmed.len())?;
    Ok((ExprValue::String(trimmed.to_owned()), metrics))
}

fn builtin_lines(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("lines", args, 1)?;
    let (text_val, _) = checked
        .first()
        .ok_or_else(|| EvalError::ExpressionError("missing string argument".to_owned()))?;
    let container = budget.charge_scalar()?;
    let mut total_nodes = container.nodes;
    let mut total_bytes = container.bytes;
    let mut out = Vec::new();
    for line in expect_str("lines", text_val)?.lines() {
        if out.len() >= limits.expr_max_collection_len {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "lines() exceeded max collection length ({})",
                    limits.expr_max_collection_len
                ),
            });
        }
        let item_metrics = budget.charge_string(line.len())?;
        total_nodes = total_nodes.saturating_add(item_metrics.nodes);
        total_bytes = total_bytes.saturating_add(item_metrics.bytes);
        out.push(ExprValue::String(line.to_owned()));
    }
    let metrics = ValueMetrics {
        nodes: total_nodes,
        bytes: total_bytes,
        depth: 1,
    };
    budget.check_value_metrics(metrics)?;
    Ok((ExprValue::Array(out), metrics))
}

fn builtin_split(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("split", args, 2)?;
    let (Some((haystack_val, _)), Some((sep_val, _))) = (checked.first(), checked.get(1)) else {
        return Err(EvalError::ExpressionError(
            "split() requires (text, separator)".to_owned(),
        ));
    };
    let haystack = expect_str("split", haystack_val)?;
    let sep = expect_str("split", sep_val)?;
    let container = budget.charge_scalar()?;
    let mut total_nodes = container.nodes;
    let mut total_bytes = container.bytes;
    let mut parts = Vec::new();
    for piece in haystack.split(sep) {
        if parts.len() >= limits.expr_max_collection_len {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "split() exceeded max collection length ({})",
                    limits.expr_max_collection_len
                ),
            });
        }
        let item_metrics = budget.charge_string(piece.len())?;
        total_nodes = total_nodes.saturating_add(item_metrics.nodes);
        total_bytes = total_bytes.saturating_add(item_metrics.bytes);
        parts.push(ExprValue::String(piece.to_owned()));
    }
    let metrics = ValueMetrics {
        nodes: total_nodes,
        bytes: total_bytes,
        depth: 1,
    };
    budget.check_value_metrics(metrics)?;
    Ok((ExprValue::Array(parts), metrics))
}

fn builtin_join(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("join", args, 2)?;
    let (Some((ExprValue::Array(items), _)), Some((sep_val, _))) =
        (checked.first(), checked.get(1))
    else {
        return Err(EvalError::ExpressionError(
            "join() expects (array, separator)".to_owned(),
        ));
    };
    let sep = expect_str("join", sep_val)?;
    let mut writer = BoundedUtf8Writer::new(limits.expr_max_string_bytes);
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            writer.push_str(sep, "join")?;
        }
        write_display_bounded(item, &mut writer, limits.expr_max_ast_depth, "join")?;
    }
    let out = writer.into_string("join")?;
    let metrics = budget.charge_string(out.len())?;
    Ok((ExprValue::String(out), metrics))
}

fn builtin_replace(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("replace", args, 3)?;
    let (Some((text_val, _)), Some((from_val, _)), Some((to_val, _))) =
        (checked.first(), checked.get(1), checked.get(2))
    else {
        return Err(EvalError::ExpressionError(
            "replace() expects (text, from, to)".to_owned(),
        ));
    };
    let text = expect_str("replace", text_val)?;
    let from = expect_str("replace", from_val)?;
    let to = expect_str("replace", to_val)?;
    let max_bytes = limits.expr_max_string_bytes;
    let mut out = String::new();
    let mut last_end: usize = 0;
    for (start, matched) in text.match_indices(from) {
        let prefix = text.get(last_end..start).unwrap_or_default();
        push_bounded_str(&mut out, prefix, max_bytes, "replace")?;
        push_bounded_str(&mut out, to, max_bytes, "replace")?;
        last_end = start.saturating_add(matched.len());
    }
    let tail = text.get(last_end..).unwrap_or_default();
    push_bounded_str(&mut out, tail, max_bytes, "replace")?;
    let metrics = budget.charge_string(out.len())?;
    Ok((ExprValue::String(out), metrics))
}

fn builtin_contains(args: &[(ExprValue, ValueMetrics)]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("contains", args, 2)?;
    let (Some((container, _)), Some((needle, _))) = (checked.first(), checked.get(1)) else {
        return Err(EvalError::ExpressionError(
            "contains() expects (container, needle)".to_owned(),
        ));
    };
    match container {
        ExprValue::String(text) => Ok(ExprValue::Bool(
            text.contains(expect_str("contains", needle)?),
        )),
        ExprValue::Array(items) => Ok(ExprValue::Bool(
            items.iter().any(|item| values_equal(item, needle)),
        )),
        ExprValue::Object(map) => Ok(ExprValue::Bool(
            map.contains_key(expect_str("contains", needle)?),
        )),
        other => Err(EvalError::ExpressionError(format!(
            "contains() not supported on {}",
            other.type_name()
        ))),
    }
}

fn builtin_starts_ends(
    args: &[(ExprValue, ValueMetrics)],
    starts: bool,
) -> Result<ExprValue, EvalError> {
    let name = if starts { "starts_with" } else { "ends_with" };
    let checked = expect_exact_args(name, args, 2)?;
    let (Some((text_val, _)), Some((fix_val, _))) = (checked.first(), checked.get(1)) else {
        return Err(EvalError::ExpressionError(format!(
            "{name}() requires 2 string arguments"
        )));
    };
    let text = expect_str(name, text_val)?;
    let fix = expect_str(name, fix_val)?;
    Ok(ExprValue::Bool(if starts {
        text.starts_with(fix)
    } else {
        text.ends_with(fix)
    }))
}

fn builtin_substr(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    if args.len() != 2 && args.len() != 3 {
        return Err(EvalError::ExpressionError(
            "substr() expects (text, start) or (text, start, length)".to_owned(),
        ));
    }
    let Some((text_val, _)) = args.first() else {
        return Err(EvalError::ExpressionError("missing text".to_owned()));
    };
    let Some((start_val, _)) = args.get(1) else {
        return Err(EvalError::ExpressionError("missing start".to_owned()));
    };
    let text = expect_str("substr", text_val)?;
    let start_i64 = expect_int("substr", start_val)?;
    let start = usize::try_from(start_i64.max(0)).unwrap_or(usize::MAX);
    let slice: String = match args.get(2) {
        Some((len_val, _)) => {
            let len_i64 = expect_int("substr", len_val)?;
            let count = usize::try_from(len_i64.max(0)).unwrap_or(0);
            text.chars().skip(start).take(count).collect()
        }
        None => text.chars().skip(start).collect(),
    };
    if slice.len() > limits.expr_max_string_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "substr() result exceeded max string bytes ({})",
                limits.expr_max_string_bytes
            ),
        });
    }
    let metrics = budget.charge_string(slice.len())?;
    Ok((ExprValue::String(slice), metrics))
}

fn builtin_oms_read(
    args: &[(ExprValue, ValueMetrics)],
    workspace_dir: Option<&Path>,
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    if args.is_empty() || args.len() > 3 {
        return Err(EvalError::ExpressionError(
            "oms_read() expects (path[, offset[, limit]])".to_owned(),
        ));
    }
    let workspace = workspace_dir.ok_or_else(|| {
        EvalError::CapabilityDenied("oms_read() requires a configured workspace root".to_owned())
    })?;
    let Some((path_val, _)) = args.first() else {
        return Err(EvalError::ExpressionError("missing path".to_owned()));
    };
    let rel_path = expect_str("oms_read", path_val)?;
    let root = ConfinedRoot::open(workspace).map_err(|error| {
        EvalError::CapabilityDenied(format!("failed opening confined workspace root: {error}"))
    })?;
    let read = root
        .read_file_bounded(rel_path, limits.max_read_file_bytes)
        .map_err(|error| {
            EvalError::CapabilityDenied(format!("oms_read('{rel_path}') denied: {error}"))
        })?;
    if read.truncated {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "file '{rel_path}' exceeds max_read_file_bytes ({})",
                limits.max_read_file_bytes
            ),
        });
    }
    let mut text = String::from_utf8(read.bytes).map_err(|error| {
        EvalError::ExpressionError(format!(
            "oms_read('{rel_path}') is not valid UTF-8: {error}"
        ))
    })?;

    let offset = match args.get(1) {
        Some((val, _)) => expect_int("oms_read", val)?,
        None => 1,
    };
    let limit = match args.get(2) {
        Some((ExprValue::Null, _)) | None => None,
        Some((val, _)) => Some(expect_int("oms_read", val)?),
    };
    if offset > 1 || limit.is_some() {
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let start = usize::try_from(offset.saturating_sub(1).max(0)).unwrap_or(usize::MAX);
        let end = match limit {
            Some(count) => start
                .saturating_add(usize::try_from(count.max(0)).unwrap_or(0))
                .min(lines.len()),
            None => lines.len(),
        };
        text = lines.get(start..end).unwrap_or_default().concat();
    }
    if text.len() > limits.expr_max_string_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "oms_read('{rel_path}') size {} exceeds expr_max_string_bytes ({})",
                text.len(),
                limits.expr_max_string_bytes
            ),
        });
    }
    let metrics = budget.charge_string(text.len())?;
    Ok((ExprValue::String(text), metrics))
}

fn builtin_oms_json(
    args: &[(ExprValue, ValueMetrics)],
    workspace_dir: Option<&Path>,
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let checked = expect_exact_args("oms_json", args, 1)?;
    let (text_val, text_metrics) = builtin_oms_read(checked, workspace_dir, limits, budget)?;
    builtin_json_parse(&[(text_val, text_metrics)], limits, budget)
}

fn builtin_oms_truncate(
    args: &[(ExprValue, ValueMetrics)],
    limits: &EvalLimits,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    if args.is_empty() || args.len() > 2 {
        return Err(EvalError::ExpressionError(
            "oms_truncate() expects (text[, max_bytes])".to_owned(),
        ));
    }
    let Some((text_val, _)) = args.first() else {
        return Err(EvalError::ExpressionError("missing text".to_owned()));
    };
    let cap = match args.get(1) {
        Some((val, _)) => {
            let num = expect_int("oms_truncate", val)?;
            usize::try_from(num.max(1))
                .unwrap_or(limits.default_max_output_bytes)
                .min(limits.max_output_bytes_cap)
                .min(limits.expr_max_string_bytes)
        }
        None => limits
            .default_max_output_bytes
            .min(limits.expr_max_string_bytes),
    };
    // Stream at most `cap + 1` bytes so giant containers are never fully materialized.
    let mut probe = BoundedOutputBuffer::new(cap.saturating_add(1));
    write_display_to_output_buffer(text_val, &mut probe, limits.expr_max_ast_depth);
    let (sampled, probe_truncated) = probe.into_parts();
    let clipped = if probe_truncated || sampled.len() > cap {
        let mut padded = sampled;
        if padded.len() <= cap {
            padded.push(' ');
        }
        truncate_with_notice(&padded, cap).0
    } else {
        sampled
    };
    let metrics = budget.charge_string(clipped.len())?;
    Ok((ExprValue::String(clipped), metrics))
}

fn builtin_oms_workspace(
    args: &[(ExprValue, ValueMetrics)],
    workspace_dir: Option<&Path>,
    budget: &mut ValueBudget,
) -> Result<(ExprValue, ValueMetrics), EvalError> {
    let _checked = expect_exact_args("oms_workspace", args, 0)?;
    match workspace_dir {
        Some(dir) => {
            let text = dir.to_string_lossy().into_owned();
            let metrics = budget.charge_string(text.len())?;
            Ok((ExprValue::String(text), metrics))
        }
        None => scalar(ExprValue::Null, budget),
    }
}
