//! Behavior-named tests for the pure-Rust sandboxed expression evaluator, `EvalTool`,
//! fallback policy, and `oms-module.toml` manifest compatibility.

use std::{collections::BTreeMap, fs, sync::Arc};

use oms_contracts::{
    BranchId, CapabilitySpec, FsConstraints, LogicalCallId, ModuleManifest, ModuleTransport,
    ResourceHandleId, SchedulingClass, SessionId, ToolInvocation, TrustClass, TurnId,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, SdkError, Tool,
    ToolExecutionContext,
};
use oms_tool_eval::{
    EVAL_PYTHON_PROGRAM_HANDLE, EVAL_TOOL_ID, EvalConfig, EvalError, EvalExecutionStatus,
    EvalKernelManager, EvalLanguage, EvalLimits, EvalRequest, EvalTool, MODULE_ID, MODULE_VERSION,
    MissingInterpreterPolicy, PUBLISHER_ID, WORKSPACE_ROOT_HANDLE, build_rpc_server,
    handshake_info, module_manifest_toml,
};
use oms_wire::WireLimits;
use serde_json::json;

fn make_tool_ctx(call_id: u64) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("unit-test")),
        progress: ProgressReporter::noop(LogicalCallId::new(call_id)),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    }
}

fn make_invocation(
    session_id: u64,
    branch_id: u64,
    call_id: u64,
    arguments_json: serde_json::Value,
    granted_capabilities: Vec<CapabilitySpec>,
) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(call_id),
        tool_id: EVAL_TOOL_ID.to_owned(),
        arguments_json,
        session_id: SessionId::new(session_id),
        branch_id: BranchId::new(branch_id),
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities,
    }
}

#[tokio::test]
async fn arithmetic_precedence_checked_math_and_division_by_zero() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    let res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                "2 + 3 * 4 ** 2 - 10 // 3 + (-7) // 2",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!res.is_error());
    // 2 + 48 - 3 + (-4) = 43
    assert_eq!(res.result, Some(json!(43)));

    let div_zero = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                "10 / 0",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(div_zero.is_error());
    match div_zero.status {
        EvalExecutionStatus::RuntimeError(err) => {
            assert!(err.message.contains("division by zero"), "{err:?}");
        }
        other => panic!("expected runtime error for division by zero, got {other:?}"),
    }
}

#[tokio::test]
async fn integer_overflow_and_huge_exponent_fail_closed_without_panicking() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    for expr in [
        "9223372036854775807 + 1",
        "9223372036854775807 * 2",
        "2 ** 100",
        "(-9223372036854775807 - 1) // -1",
    ] {
        let outcome = manager
            .execute(
                EvalRequest::new(
                    SessionId::initial(),
                    BranchId::initial(),
                    EvalLanguage::Expr,
                    expr,
                ),
                CancelSignal::never(),
            )
            .await
            .unwrap();
        assert!(outcome.is_error(), "expected overflow error for `{expr}`");
    }
}

#[tokio::test]
async fn string_transforms_json_roundtrip_and_pipeline_chaining() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    let code = r#"
        let raw = "  Hello, OMS World!  ";
        let cleaned = raw |> trim() |> lower() |> replace("oms", "wave2");
        let parsed = json_parse('{"items":[{"name":"alpha","score":10},{"name":"beta","score":25}]}');
        let names = parsed.items |> pluck("name") |> join(" | ");
        let total = parsed.items |> pluck("score") |> sum();
        {"cleaned": cleaned, "names": names, "total": total, "has_wave": contains(cleaned, "wave2")}
    "#;

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                code,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();

    assert!(!outcome.is_error(), "{outcome:?}");
    assert_eq!(
        outcome.result,
        Some(json!({
            "cleaned": "hello, wave2 world!",
            "names": "alpha | beta",
            "total": 35,
            "has_wave": true,
        }))
    );
}

#[tokio::test]
async fn collection_operations_negative_indexing_and_object_transforms() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    let code = r#"
        let nums = [3, 1, 2, 1, 5];
        let dedup = nums |> unique() |> sort();
        let last_val = dedup[-1];
        let merged = merge({"a": 1, "b": 2}, {"b": 99, "c": 3});
        let rows = [{"kind": "ok", "v": 4}, {"kind": "err", "v": 9}, {"kind": "ok", "v": 6}];
        let ok_sum = filter_eq(rows, "kind", "ok") |> pluck("v") |> sum();
        {"dedup": dedup, "last": last_val, "b": merged["b"], "keys": keys(merged), "ok_sum": ok_sum}
    "#;

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                code,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();

    assert!(!outcome.is_error(), "{outcome:?}");
    assert_eq!(
        outcome.result,
        Some(json!({
            "dedup": [1, 2, 3, 5],
            "last": 5,
            "b": 99,
            "keys": ["a", "b", "c"],
            "ok_sum": 10,
        }))
    );
}

#[tokio::test]
async fn persistent_expr_session_state_isolates_branches_and_resets_cleanly() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    let first = manager
        .execute(
            EvalRequest::new(
                SessionId::new(10),
                BranchId::new(1),
                EvalLanguage::Expr,
                "let counter = 41",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(first.result, Some(json!(41)));
    assert_eq!(first.execution_count, 1);

    // Second call in same session/branch sees persisted `counter`.
    let second = manager
        .execute(
            EvalRequest::new(
                SessionId::new(10),
                BranchId::new(1),
                EvalLanguage::Expr,
                "counter = counter + 1; counter",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(second.result, Some(json!(42)));
    assert_eq!(second.execution_count, 2);

    // Different branch MUST NOT see `counter`.
    let other_branch = manager
        .execute(
            EvalRequest::new(
                SessionId::new(10),
                BranchId::new(2),
                EvalLanguage::Expr,
                "counter",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(other_branch.is_error());

    // Reset wipes the original session cleanly.
    let after_reset = manager
        .execute(
            EvalRequest::new(
                SessionId::new(10),
                BranchId::new(1),
                EvalLanguage::Expr,
                "counter",
            )
            .with_reset(true),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(after_reset.is_error());
    assert!(after_reset.restarted);
}

#[tokio::test]
async fn failed_expr_cell_rolls_back_bindings_without_corrupting_session() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                "let stable = 7",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();

    let failed = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                "stable = 999; 1 / 0",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(failed.is_error());

    let check = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                "stable",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(check.result, Some(json!(7)));
}

#[tokio::test]
async fn expr_oms_read_and_oms_json_confine_to_workspace_and_block_traversal() {
    let workspace = tempfile::tempdir().unwrap();
    fs::create_dir_all(workspace.path().join("data")).unwrap();
    fs::write(
        workspace.path().join("data/lines.txt"),
        "line-one\nline-two\nline-three\n",
    )
    .unwrap();
    fs::write(
        workspace.path().join("data/config.json"),
        r#"{"project":"oms","workers":4}"#,
    )
    .unwrap();

    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    let read_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                r#"{"slice": oms_read("data/lines.txt", 2, 1), "cfg": oms_json("data/config.json")}"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!read_res.is_error(), "{read_res:?}");
    assert_eq!(
        read_res.result,
        Some(json!({
            "slice": "line-two\n",
            "cfg": {"project": "oms", "workers": 4}
        }))
    );

    for escape in [
        r#"oms_read("../escape.txt")"#,
        r#"oms_read("/etc/passwd")"#,
        r#"oms_read("data/../../secret")"#,
    ] {
        let denied = manager
            .execute(
                EvalRequest::new(
                    SessionId::initial(),
                    BranchId::initial(),
                    EvalLanguage::Expr,
                    escape,
                ),
                CancelSignal::never(),
            )
            .await
            .unwrap();
        assert!(
            denied.is_error(),
            "expected traversal denial for `{escape}`"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn expr_oms_read_rejects_escaping_symlink_outside_workspace() {
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let secret_file = outside.path().join("secret.txt");
    fs::write(&secret_file, "top-secret-material").unwrap();
    std::os::unix::fs::symlink(&secret_file, workspace.path().join("link.txt")).unwrap();

    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();
    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                r#"oms_read("link.txt")"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(outcome.is_error(), "symlink escape must be denied");
    assert!(!outcome.stdout.contains("top-secret-material"));
}

#[tokio::test]
async fn expr_enforces_ast_depth_step_budget_string_and_collection_bounds() {
    let workspace = tempfile::tempdir().unwrap();
    let limits = EvalLimits {
        expr_max_ast_depth: 8,
        expr_max_steps: 50,
        expr_max_collection_len: 16,
        expr_max_string_bytes: 32,
        ..EvalLimits::default()
    };

    let manager =
        EvalKernelManager::new(EvalConfig::new(workspace.path()).with_limits(limits)).unwrap();

    // Deep nesting exceeds AST depth cap.
    let deep = format!("{}1{}", "(".repeat(20), ")".repeat(20));
    let deep_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                deep,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(deep_res.is_error());

    // Oversized range exceeds collection cap.
    let big_range = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                "range(0, 100)",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(big_range.is_error());

    // String multiplication bomb exceeds string byte cap.
    let big_str = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                r#""abcd" * 20"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(big_str.is_error());

    // Long sum chain exceeds evaluation step cap.
    let many_ops = (0..40).map(|_| "1").collect::<Vec<_>>().join(" + ");
    let step_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                many_ops,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(step_res.is_error());
}

#[tokio::test]
async fn expr_print_captures_and_truncates_utf8_safely_at_byte_limit() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                r#"print("héllo-wörld-🚀-extra"); 123"#,
            )
            .with_max_output_bytes(10),
            CancelSignal::never(),
        )
        .await
        .unwrap();

    assert!(!outcome.is_error());
    assert!(outcome.truncated);
    assert!(outcome.stdout.len() <= 10);
    assert_eq!(outcome.result, Some(json!(123)));
}

#[tokio::test]
async fn eval_tool_descriptor_capabilities_footprint_and_expr_execution() {
    let workspace = tempfile::tempdir().unwrap();
    let tool = EvalTool::new(EvalConfig::new(workspace.path())).unwrap();

    let desc = tool.descriptor();
    assert_eq!(desc.tool_id, EVAL_TOOL_ID);
    assert_eq!(desc.scheduling_class, SchedulingClass::Exec);
    assert!(desc.input_schema_json["properties"]["language"].is_object());

    // Pure-Rust `expr` needs only FsRead (no ProcessSpawn).
    let expr_caps = tool
        .invocation_capabilities(&json!({"language": "expr", "code": "2 + 2"}))
        .unwrap();
    assert!(
        !expr_caps
            .iter()
            .any(|cap| matches!(cap, CapabilitySpec::ProcessSpawn { .. }))
    );

    // Python requires ProcessSpawn with `eval-python` and `allow_network: false`.
    let py_caps = tool
        .invocation_capabilities(&json!({"language": "py", "code": "1 + 1"}))
        .unwrap();
    assert!(py_caps.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::ProcessSpawn {
            allowed_program_handles,
            allow_network: false
        } if allowed_program_handles
            .iter()
            .any(|handle| handle.as_str() == EVAL_PYTHON_PROGRAM_HANDLE)
    )));

    let footprint = tool
        .invocation_footprint(&json!({"language": "python", "code": "1 + 1"}))
        .unwrap();
    assert_eq!(footprint.exclusive_lock_keys, vec!["eval-kernel:python"]);

    // Execute through `Tool::execute` with structured bindings.
    let mut bindings = BTreeMap::new();
    bindings.insert("factor".to_owned(), json!(6));
    let output = tool
        .execute(
            make_invocation(
                1,
                1,
                10,
                json!({
                    "language": "expr",
                    "title": "multiply binding",
                    "code": "factor * 7",
                    "bindings": bindings
                }),
                Vec::new(),
            ),
            make_tool_ctx(10),
        )
        .await
        .unwrap();

    assert!(!output.is_error);
    assert_eq!(output.details_json["result"], json!(42));
    assert_eq!(output.details_json["language"], json!("expr"));
}

#[tokio::test]
async fn eval_tool_rejects_missing_capability_grants_and_unknown_fields() {
    let workspace = tempfile::tempdir().unwrap();
    let tool = EvalTool::new(EvalConfig::new(workspace.path())).unwrap();

    // Unknown schema property fails closed.
    let bad_args = tool
        .execute(
            make_invocation(
                1,
                1,
                1,
                json!({"language": "expr", "code": "1", "unexpected": true}),
                Vec::new(),
            ),
            make_tool_ctx(1),
        )
        .await;
    assert!(matches!(bad_args, Err(SdkError::InvalidArgument(_))));

    // Passing only FsRead (without ProcessSpawn) for Python fails closed with CapabilityDenied.
    let read_only_grant = vec![CapabilitySpec::FsRead {
        root_handle: ResourceHandleId::new(WORKSPACE_ROOT_HANDLE).unwrap(),
        subpath: None,
        constraints: FsConstraints::default(),
    }];
    let denied = tool
        .execute(
            make_invocation(
                1,
                1,
                2,
                json!({"language": "python", "code": "1 + 1"}),
                read_only_grant,
            ),
            make_tool_ctx(2),
        )
        .await;
    assert!(matches!(denied, Err(SdkError::CapabilityDenied(_))));
}

#[tokio::test]
async fn missing_interpreter_fails_closed_by_default_and_falls_back_to_expr_when_opted_in() {
    let workspace = tempfile::tempdir().unwrap();
    let nonexistent_bin = workspace.path().join("does-not-exist-python");

    let strict_mgr = EvalKernelManager::new(
        EvalConfig::new(workspace.path()).with_python_interpreter(&nonexistent_bin),
    )
    .unwrap();
    let err = strict_mgr
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "20 + 22",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, EvalError::InterpreterUnavailable { .. }));

    let fallback_mgr = EvalKernelManager::new(
        EvalConfig::new(workspace.path())
            .with_python_interpreter(&nonexistent_bin)
            .with_missing_interpreter_policy(MissingInterpreterPolicy::FallbackToExpr),
    )
    .unwrap();
    let outcome = fallback_mgr
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "20 + 22",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error());
    assert_eq!(outcome.language, EvalLanguage::Expr);
    assert_eq!(outcome.result, Some(json!(42)));
}

#[test]
fn embedded_module_manifest_parses_and_matches_rpc_handshake() {
    let manifest = ModuleManifest::from_toml_str(module_manifest_toml()).unwrap();
    manifest.check_host_compatibility().unwrap();
    assert_eq!(manifest.module_id.as_str(), MODULE_ID);
    assert_eq!(manifest.publisher_id.as_str(), PUBLISHER_ID);
    assert_eq!(manifest.trust_class, TrustClass::ConfinedNative);
    assert_eq!(manifest.transport, ModuleTransport::NativeRpcStdio);
    assert!(manifest.entrypoint.is_some());

    let limits = WireLimits::default();
    let info = handshake_info(&limits);
    assert_eq!(info.module_id, MODULE_ID);
    assert_eq!(info.module_version, MODULE_VERSION);

    let workspace = tempfile::tempdir().unwrap();
    let tool = Arc::new(EvalTool::new(EvalConfig::new(workspace.path())).unwrap());
    let _server = build_rpc_server(tool);
}
