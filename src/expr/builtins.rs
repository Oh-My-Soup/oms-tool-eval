//! Built-in pure functions and workspace-confined `oms_read`/`oms_json` helpers for `expr`.

use std::path::Path;

use oms_platform_fs_safe::ConfinedRoot;

use crate::{
    error::EvalError,
    expr::{
        ExprValue,
        eval::{as_f64, checked_float, compare_values, int_to_f64, values_equal},
    },
    output::{BoundedOutputBuffer, truncate_with_notice},
    types::EvalLimits,
};

pub(super) fn invoke_builtin(
    name: &str,
    args: &[ExprValue],
    stdout: &mut BoundedOutputBuffer,
    workspace_dir: Option<&Path>,
    limits: &EvalLimits,
) -> Result<ExprValue, EvalError> {
    match name {
        "print" => Ok(builtin_print(args, stdout)),
        "len" => builtin_len(args),
        "type_of" => builtin_type_of(args),
        "to_string" => builtin_to_string(args, limits),
        "to_int" => builtin_to_int(args),
        "to_float" => builtin_to_float(args),
        "to_bool" => builtin_to_bool(args),
        "abs" => builtin_abs(args),
        "min" => builtin_min_max(args, false),
        "max" => builtin_min_max(args, true),
        "floor" => builtin_float_unary(args, f64::floor),
        "ceil" => builtin_float_unary(args, f64::ceil),
        "round" => builtin_float_unary(args, f64::round),
        "sqrt" => builtin_sqrt(args),
        "sum" => builtin_sum(args),
        "avg" => builtin_avg(args),
        "lower" => builtin_str_unary(args, str::to_lowercase),
        "upper" => builtin_str_unary(args, str::to_uppercase),
        "trim" => builtin_str_unary(args, |text| text.trim().to_owned()),
        "trim_start" => builtin_str_unary(args, |text| text.trim_start().to_owned()),
        "trim_end" => builtin_str_unary(args, |text| text.trim_end().to_owned()),
        "lines" => builtin_lines(args, limits),
        "split" => builtin_split(args, limits),
        "join" => builtin_join(args, limits),
        "replace" => builtin_replace(args, limits),
        "contains" => builtin_contains(args),
        "starts_with" => builtin_starts_ends(args, true),
        "ends_with" => builtin_starts_ends(args, false),
        "substr" => builtin_substr(args),
        "json_parse" => builtin_json_parse(args, limits),
        "json_stringify" => builtin_json_stringify(args, limits),
        "keys" => builtin_keys(args),
        "values" => builtin_values(args),
        "has" => builtin_has(args),
        "get" => builtin_get(args),
        "merge" => builtin_merge(args, limits),
        "sort" => builtin_sort(args),
        "reverse" => builtin_reverse(args),
        "unique" => builtin_unique(args),
        "range" => builtin_range(args, limits),
        "pluck" => builtin_pluck(args),
        "filter_eq" => builtin_filter_eq(args),
        "oms_read" => builtin_oms_read(args, workspace_dir, limits),
        "oms_json" => builtin_oms_json(args, workspace_dir, limits),
        "oms_truncate" => builtin_oms_truncate(args, limits),
        "oms_workspace" => builtin_oms_workspace(args, workspace_dir),
        unknown => Err(EvalError::ExpressionError(format!(
            "unknown function '{unknown}'"
        ))),
    }
}

fn expect_exact_args<'args>(
    name: &str,
    args: &'args [ExprValue],
    expected: usize,
) -> Result<&'args [ExprValue], EvalError> {
    if args.len() != expected {
        return Err(EvalError::ExpressionError(format!(
            "{name}() expects {expected} argument(s), got {}",
            args.len()
        )));
    }
    Ok(args)
}

fn expect_str<'val>(name: &str, value: &'val ExprValue) -> Result<&'val str, EvalError> {
    match value {
        ExprValue::String(text) => Ok(text.as_str()),
        other => Err(EvalError::ExpressionError(format!(
            "{name}() expected string argument, found {}",
            other.type_name()
        ))),
    }
}

fn expect_int(name: &str, value: &ExprValue) -> Result<i64, EvalError> {
    match value {
        ExprValue::Int(num) => Ok(*num),
        other => Err(EvalError::ExpressionError(format!(
            "{name}() expected integer argument, found {}",
            other.type_name()
        ))),
    }
}

fn builtin_print(args: &[ExprValue], stdout: &mut BoundedOutputBuffer) -> ExprValue {
    for (index, item) in args.iter().enumerate() {
        if index > 0 {
            stdout.push_str(" ");
        }
        stdout.push_str(&item.display_text());
    }
    stdout.push_str("\n");
    ExprValue::Null
}

fn builtin_len(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("len", args, 1)?;
    let count = match checked.first() {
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

fn builtin_type_of(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("type_of", args, 1)?;
    let tag = checked.first().map_or("null", ExprValue::type_name);
    Ok(ExprValue::String(tag.to_owned()))
}

fn builtin_to_string(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("to_string", args, 1)?;
    let rendered = checked
        .first()
        .map_or_else(String::new, ExprValue::display_text);
    if rendered.len() > limits.expr_max_string_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "string length {} exceeds max {}",
                rendered.len(),
                limits.expr_max_string_bytes
            ),
        });
    }
    Ok(ExprValue::String(rendered))
}

fn builtin_to_int(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("to_int", args, 1)?;
    match checked.first() {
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

fn builtin_to_float(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("to_float", args, 1)?;
    match checked.first() {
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

fn builtin_to_bool(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("to_bool", args, 1)?;
    Ok(ExprValue::Bool(
        checked.first().is_some_and(ExprValue::is_truthy),
    ))
}

fn builtin_abs(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("abs", args, 1)?;
    match checked.first() {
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

fn builtin_min_max(args: &[ExprValue], want_max: bool) -> Result<ExprValue, EvalError> {
    let name = if want_max { "max" } else { "min" };
    let items: &[ExprValue] = match args {
        [ExprValue::Array(list)] => list.as_slice(),
        multiple if !multiple.is_empty() => multiple,
        _ => {
            return Err(EvalError::ExpressionError(format!(
                "{name}() requires at least one item"
            )));
        }
    };
    let mut best = items.first().cloned().ok_or_else(|| {
        EvalError::ExpressionError(format!("{name}() cannot operate on an empty array"))
    })?;
    for candidate in items.iter().skip(1) {
        let ord = compare_values(candidate, &best)?;
        let is_better = if want_max { ord.is_gt() } else { ord.is_lt() };
        if is_better {
            best = candidate.clone();
        }
    }
    Ok(best)
}

fn builtin_float_unary(args: &[ExprValue], op: fn(f64) -> f64) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("math", args, 1)?;
    let num = checked
        .first()
        .ok_or_else(|| EvalError::ExpressionError("missing numeric argument".to_owned()))?;
    checked_float(op(as_f64(num)?))
}

fn builtin_sqrt(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("sqrt", args, 1)?;
    let num = checked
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

fn builtin_sum(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("sum", args, 1)?;
    let Some(ExprValue::Array(items)) = checked.first() else {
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

fn builtin_avg(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("avg", args, 1)?;
    let Some(ExprValue::Array(items)) = checked.first() else {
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

fn builtin_str_unary(args: &[ExprValue], op: fn(&str) -> String) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("string", args, 1)?;
    let text = checked
        .first()
        .ok_or_else(|| EvalError::ExpressionError("missing string argument".to_owned()))?;
    Ok(ExprValue::String(op(expect_str("string", text)?)))
}

fn builtin_lines(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("lines", args, 1)?;
    let text = checked
        .first()
        .ok_or_else(|| EvalError::ExpressionError("missing string argument".to_owned()))?;
    let mut out = Vec::new();
    for line in expect_str("lines", text)?.lines() {
        if out.len() >= limits.expr_max_collection_len {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "lines() exceeded max collection length ({})",
                    limits.expr_max_collection_len
                ),
            });
        }
        out.push(ExprValue::String(line.to_owned()));
    }
    Ok(ExprValue::Array(out))
}

fn builtin_split(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("split", args, 2)?;
    let (Some(haystack_val), Some(sep_val)) = (checked.first(), checked.get(1)) else {
        return Err(EvalError::ExpressionError(
            "split() requires (text, separator)".to_owned(),
        ));
    };
    let haystack = expect_str("split", haystack_val)?;
    let sep = expect_str("split", sep_val)?;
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
        parts.push(ExprValue::String(piece.to_owned()));
    }
    Ok(ExprValue::Array(parts))
}

fn builtin_join(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("join", args, 2)?;
    let (Some(ExprValue::Array(items)), Some(sep_val)) = (checked.first(), checked.get(1)) else {
        return Err(EvalError::ExpressionError(
            "join() expects (array, separator)".to_owned(),
        ));
    };
    let sep = expect_str("join", sep_val)?;
    let mut out = String::new();
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push_str(sep);
        }
        out.push_str(&item.display_text());
        if out.len() > limits.expr_max_string_bytes {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "join() result exceeded max string bytes ({})",
                    limits.expr_max_string_bytes
                ),
            });
        }
    }
    Ok(ExprValue::String(out))
}

fn builtin_replace(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("replace", args, 3)?;
    let (Some(text_val), Some(from_val), Some(to_val)) =
        (checked.first(), checked.get(1), checked.get(2))
    else {
        return Err(EvalError::ExpressionError(
            "replace() expects (text, from, to)".to_owned(),
        ));
    };
    let text = expect_str("replace", text_val)?;
    let from = expect_str("replace", from_val)?;
    let to = expect_str("replace", to_val)?;
    let replaced = text.replace(from, to);
    if replaced.len() > limits.expr_max_string_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "replace() result exceeded max string bytes ({})",
                limits.expr_max_string_bytes
            ),
        });
    }
    Ok(ExprValue::String(replaced))
}

fn builtin_contains(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("contains", args, 2)?;
    let (Some(container), Some(needle)) = (checked.first(), checked.get(1)) else {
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

fn builtin_starts_ends(args: &[ExprValue], starts: bool) -> Result<ExprValue, EvalError> {
    let name = if starts { "starts_with" } else { "ends_with" };
    let checked = expect_exact_args(name, args, 2)?;
    let (Some(text_val), Some(fix_val)) = (checked.first(), checked.get(1)) else {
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

fn builtin_substr(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    if args.len() != 2 && args.len() != 3 {
        return Err(EvalError::ExpressionError(
            "substr() expects (text, start) or (text, start, length)".to_owned(),
        ));
    }
    let Some(text_val) = args.first() else {
        return Err(EvalError::ExpressionError("missing text".to_owned()));
    };
    let Some(start_val) = args.get(1) else {
        return Err(EvalError::ExpressionError("missing start".to_owned()));
    };
    let text = expect_str("substr", text_val)?;
    let start_i64 = expect_int("substr", start_val)?;
    let start = usize::try_from(start_i64.max(0)).unwrap_or(usize::MAX);
    let chars: Vec<char> = text.chars().collect();
    if start >= chars.len() {
        return Ok(ExprValue::String(String::new()));
    }
    let end = match args.get(2) {
        Some(len_val) => {
            let len_i64 = expect_int("substr", len_val)?;
            let count = usize::try_from(len_i64.max(0)).unwrap_or(0);
            start.saturating_add(count).min(chars.len())
        }
        None => chars.len(),
    };
    let slice: String = chars.get(start..end).unwrap_or_default().iter().collect();
    Ok(ExprValue::String(slice))
}

fn builtin_json_parse(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("json_parse", args, 1)?;
    let Some(text_val) = checked.first() else {
        return Err(EvalError::ExpressionError("missing JSON text".to_owned()));
    };
    let raw = expect_str("json_parse", text_val)?;
    let parsed: serde_json::Value = serde_json::from_str(raw)
        .map_err(|error| EvalError::ExpressionError(format!("invalid JSON: {error}")))?;
    ExprValue::from_json(&parsed, limits)
}

fn builtin_json_stringify(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("json_stringify", args, 1)?;
    let Some(val) = checked.first() else {
        return Err(EvalError::ExpressionError("missing value".to_owned()));
    };
    let json = val.to_json()?;
    let encoded = serde_json::to_string(&json).map_err(|error| {
        EvalError::ExpressionError(format!("JSON serialization failed: {error}"))
    })?;
    if encoded.len() > limits.expr_max_string_bytes {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "json_stringify() length {} exceeds max {}",
                encoded.len(),
                limits.expr_max_string_bytes
            ),
        });
    }
    Ok(ExprValue::String(encoded))
}

fn builtin_keys(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("keys", args, 1)?;
    let Some(ExprValue::Object(map)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "keys() expects an object".to_owned(),
        ));
    };
    Ok(ExprValue::Array(
        map.keys().cloned().map(ExprValue::String).collect(),
    ))
}

fn builtin_values(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("values", args, 1)?;
    let Some(ExprValue::Object(map)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "values() expects an object".to_owned(),
        ));
    };
    Ok(ExprValue::Array(map.values().cloned().collect()))
}

fn builtin_has(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("has", args, 2)?;
    let (Some(ExprValue::Object(map)), Some(key_val)) = (checked.first(), checked.get(1)) else {
        return Err(EvalError::ExpressionError(
            "has() expects (object, key)".to_owned(),
        ));
    };
    Ok(ExprValue::Bool(
        map.contains_key(expect_str("has", key_val)?),
    ))
}

fn builtin_get(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    if args.len() != 2 && args.len() != 3 {
        return Err(EvalError::ExpressionError(
            "get() expects (object, key) or (object, key, default)".to_owned(),
        ));
    }
    let (Some(ExprValue::Object(map)), Some(key_val)) = (args.first(), args.get(1)) else {
        return Err(EvalError::ExpressionError(
            "get() expects an object and key string".to_owned(),
        ));
    };
    let key = expect_str("get", key_val)?;
    Ok(map
        .get(key)
        .cloned()
        .or_else(|| args.get(2).cloned())
        .unwrap_or(ExprValue::Null))
}

fn builtin_merge(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("merge", args, 2)?;
    let (Some(ExprValue::Object(left)), Some(ExprValue::Object(right))) =
        (checked.first(), checked.get(1))
    else {
        return Err(EvalError::ExpressionError(
            "merge() expects two objects".to_owned(),
        ));
    };
    let mut merged = left.clone();
    for (key, val) in right {
        merged.insert(key.clone(), val.clone());
    }
    if merged.len() > limits.expr_max_collection_len {
        return Err(EvalError::ResourceLimitExceeded {
            reason: format!(
                "merged object key count {} exceeds max {}",
                merged.len(),
                limits.expr_max_collection_len
            ),
        });
    }
    Ok(ExprValue::Object(merged))
}

fn builtin_sort(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("sort", args, 1)?;
    let Some(ExprValue::Array(items)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "sort() expects an array".to_owned(),
        ));
    };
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
    Ok(ExprValue::Array(sorted))
}

fn builtin_reverse(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("reverse", args, 1)?;
    match checked.first() {
        Some(ExprValue::Array(items)) => {
            let mut out = items.clone();
            out.reverse();
            Ok(ExprValue::Array(out))
        }
        Some(ExprValue::String(text)) => Ok(ExprValue::String(text.chars().rev().collect())),
        Some(other) => Err(EvalError::ExpressionError(format!(
            "reverse() not supported for {}",
            other.type_name()
        ))),
        None => Err(EvalError::ExpressionError("missing argument".to_owned())),
    }
}

fn builtin_unique(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("unique", args, 1)?;
    let Some(ExprValue::Array(items)) = checked.first() else {
        return Err(EvalError::ExpressionError(
            "unique() expects an array".to_owned(),
        ));
    };
    let mut out: Vec<ExprValue> = Vec::new();
    for item in items {
        if !out.iter().any(|existing| values_equal(existing, item)) {
            out.push(item.clone());
        }
    }
    Ok(ExprValue::Array(out))
}

fn builtin_range(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    let (start, end) = match args {
        [end_val] => (0i64, expect_int("range", end_val)?),
        [start_val, end_val] => (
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
        return Ok(ExprValue::Array(Vec::new()));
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
    let mut out = Vec::with_capacity(count);
    let mut current = start;
    while current < end {
        out.push(ExprValue::Int(current));
        current = current.saturating_add(1);
    }
    Ok(ExprValue::Array(out))
}

fn builtin_pluck(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("pluck", args, 2)?;
    let (Some(ExprValue::Array(items)), Some(field_val)) = (checked.first(), checked.get(1)) else {
        return Err(EvalError::ExpressionError(
            "pluck() expects (array_of_objects, field_name)".to_owned(),
        ));
    };
    let field = expect_str("pluck", field_val)?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            ExprValue::Object(map) => out.push(map.get(field).cloned().unwrap_or(ExprValue::Null)),
            _ => out.push(ExprValue::Null),
        }
    }
    Ok(ExprValue::Array(out))
}

fn builtin_filter_eq(args: &[ExprValue]) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("filter_eq", args, 3)?;
    let (Some(ExprValue::Array(items)), Some(field_val), Some(expected)) =
        (checked.first(), checked.get(1), checked.get(2))
    else {
        return Err(EvalError::ExpressionError(
            "filter_eq() expects (array_of_objects, field_name, value)".to_owned(),
        ));
    };
    let field = expect_str("filter_eq", field_val)?;
    let mut out = Vec::new();
    for item in items {
        if let ExprValue::Object(map) = item {
            if map
                .get(field)
                .is_some_and(|val| values_equal(val, expected))
            {
                out.push(item.clone());
            }
        }
    }
    Ok(ExprValue::Array(out))
}

fn builtin_oms_read(
    args: &[ExprValue],
    workspace_dir: Option<&Path>,
    limits: &EvalLimits,
) -> Result<ExprValue, EvalError> {
    if args.is_empty() || args.len() > 3 {
        return Err(EvalError::ExpressionError(
            "oms_read() expects (path[, offset[, limit]])".to_owned(),
        ));
    }
    let workspace = workspace_dir.ok_or_else(|| {
        EvalError::CapabilityDenied("oms_read() requires a configured workspace root".to_owned())
    })?;
    let Some(path_val) = args.first() else {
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
        Some(val) => expect_int("oms_read", val)?,
        None => 1,
    };
    let limit = match args.get(2) {
        Some(ExprValue::Null) | None => None,
        Some(val) => Some(expect_int("oms_read", val)?),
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
    Ok(ExprValue::String(text))
}

fn builtin_oms_json(
    args: &[ExprValue],
    workspace_dir: Option<&Path>,
    limits: &EvalLimits,
) -> Result<ExprValue, EvalError> {
    let checked = expect_exact_args("oms_json", args, 1)?;
    let text_val = builtin_oms_read(checked, workspace_dir, limits)?;
    builtin_json_parse(&[text_val], limits)
}

fn builtin_oms_truncate(args: &[ExprValue], limits: &EvalLimits) -> Result<ExprValue, EvalError> {
    if args.is_empty() || args.len() > 2 {
        return Err(EvalError::ExpressionError(
            "oms_truncate() expects (text[, max_bytes])".to_owned(),
        ));
    }
    let Some(text_val) = args.first() else {
        return Err(EvalError::ExpressionError("missing text".to_owned()));
    };
    let text = text_val.display_text();
    let cap = match args.get(1) {
        Some(val) => {
            let num = expect_int("oms_truncate", val)?;
            usize::try_from(num.max(1))
                .unwrap_or(limits.default_max_output_bytes)
                .min(limits.max_output_bytes_cap)
        }
        None => limits.default_max_output_bytes,
    };
    let (clipped, _) = truncate_with_notice(&text, cap);
    Ok(ExprValue::String(clipped))
}

fn builtin_oms_workspace(
    args: &[ExprValue],
    workspace_dir: Option<&Path>,
) -> Result<ExprValue, EvalError> {
    let _checked = expect_exact_args("oms_workspace", args, 0)?;
    match workspace_dir {
        Some(dir) => Ok(ExprValue::String(dir.to_string_lossy().into_owned())),
        None => Ok(ExprValue::Null),
    }
}
