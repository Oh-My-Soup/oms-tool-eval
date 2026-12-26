//! Behavior-named tests for the pure-Rust sandboxed expression evaluator, `EvalTool`,
//! fallback policy, and `oms-module.toml` manifest compatibility.

use std::{collections::BTreeMap, fmt::Write as _, fs, sync::Arc};

use oms_contracts::{
    BranchId, CapabilitySpec, FsConstraints, LogicalCallId, ModuleManifest, ModuleTransport,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SessionId, ToolInvocation, TrustClass,
    TurnId,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, SdkError, Tool,
    ToolExecutionContext,
};
use oms_tool_eval::{
    EVAL_NODE_PROGRAM_HANDLE, EVAL_PYTHON_PROGRAM_HANDLE, EVAL_TOOL_ID, EvalConfig, EvalError,
    EvalExecutionStatus, EvalKernelManager, EvalLanguage, EvalLimits, EvalRequest, EvalTool,
    MODULE_ID, MODULE_VERSION, MissingInterpreterPolicy, NetworkAccessMode, PUBLISHER_ID,
    TRUNCATION_NOTICE, WORKSPACE_ROOT_HANDLE, WorkspaceAccessMode, build_rpc_server,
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
        let cleaned = raw |> trim() |> lower() |> replace("oms", "sandbox");
        let parsed = json_parse('{"items":[{"name":"alpha","score":10},{"name":"beta","score":25}]}');
        let names = parsed.items |> pluck("name") |> join(" | ");
        let total = parsed.items |> pluck("score") |> sum();
        {"cleaned": cleaned, "names": names, "total": total, "has_sandbox": contains(cleaned, "sandbox")}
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
            "cleaned": "hello, sandbox world!",
            "names": "alpha | beta",
            "total": 35,
            "has_sandbox": true,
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

    // Execute through `Tool::execute` with explicit grants and structured bindings.
    let mut bindings = BTreeMap::new();
    bindings.insert("factor".to_owned(), json!(6));
    let exec_args = json!({
        "language": "expr",
        "title": "multiply binding",
        "code": "factor * 7",
        "bindings": bindings
    });
    let exec_caps = tool.invocation_capabilities(&exec_args).unwrap();
    let output = tool
        .execute(
            make_invocation(1, 1, 10, exec_args, exec_caps),
            make_tool_ctx(10),
        )
        .await
        .unwrap();

    assert!(!output.is_error);
    assert_eq!(output.details_json["result"], json!(42));
    assert_eq!(output.details_json["language"], json!("expr"));
}

/// Hosts register the workspace as `workspace` and grant a call its capabilities under that name.
#[tokio::test]
async fn eval_runs_in_a_host_that_names_the_root_workspace() {
    let workspace = tempfile::tempdir().unwrap();
    fs::write(workspace.path().join("note.txt"), "hello").unwrap();
    let tool = EvalTool::new(EvalConfig::new(workspace.path())).unwrap();
    let args = json!({"language": "expr", "code": "oms_read('note.txt')"});
    let granted_as = |root: &str| {
        let mut capabilities = tool.invocation_capabilities(&args).unwrap();
        for capability in &mut capabilities {
            if let CapabilitySpec::FsRead { root_handle, .. } = capability {
                *root_handle = ResourceHandleId::new(root).unwrap();
            }
        }
        make_invocation(1, 1, 1, args.clone(), capabilities)
    };

    let output = tool
        .execute(granted_as("workspace"), make_tool_ctx(1))
        .await
        .unwrap();
    assert!(!output.is_error);
    assert_eq!(output.details_json["result"], json!("hello"));

    let other_root = tool.execute(granted_as("scratch"), make_tool_ctx(1)).await;
    assert!(matches!(other_root, Err(SdkError::CapabilityDenied(_))));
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
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.transport, ModuleTransport::StaticRust);
    assert!(manifest.entrypoint.is_none());

    let limits = WireLimits::default();
    let info = handshake_info(&limits);
    assert_eq!(info.module_id, MODULE_ID);
    assert_eq!(info.module_version, MODULE_VERSION);

    let workspace = tempfile::tempdir().unwrap();
    let tool = Arc::new(EvalTool::new(EvalConfig::new(workspace.path())).unwrap());
    let _server = build_rpc_server(tool);
}

#[tokio::test]
async fn expr_replace_enforces_string_byte_bound_without_preallocation_oom() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    // Classic replace amplification bombs that previously allocated ~4.29 GiB before checking limits.
    for bomb in [
        r#"let big = "a" * 65536; replace(big, "", big)"#,
        r#"let big = "a" * 65536; replace(big, "a", big)"#,
    ] {
        let outcome = manager
            .execute(
                EvalRequest::new(
                    SessionId::initial(),
                    BranchId::initial(),
                    EvalLanguage::Expr,
                    bomb,
                ),
                CancelSignal::never(),
            )
            .await
            .unwrap();
        assert!(
            outcome.is_error(),
            "expected string limit error for `{bomb}`, got {outcome:?}"
        );
    }

    // Valid empty-pattern replacement still matches standard `str::replace` semantics.
    let valid = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                r#"replace("ab", "", "-")"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!valid.is_error(), "{valid:?}");
    assert_eq!(valid.result, Some(json!("-a-b-")));
}

#[tokio::test]
async fn expr_value_doubling_and_deep_container_nesting_respect_memory_and_depth_budgets() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    // 28 doublings of `[val, val]` would allocate 2^28 nodes (>8 GiB) without a value budget.
    let mut array_bomb = String::from("let acc = [1];\n");
    for _ in 0..28 {
        array_bomb.push_str("acc = [acc, acc];\n");
    }
    array_bomb.push_str("acc");

    let arr_outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::new(41),
                BranchId::initial(),
                EvalLanguage::Expr,
                array_bomb,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(
        arr_outcome.is_error(),
        "expected OOM guard on array doubling"
    );

    // Object exponential doubling must also fail closed.
    let mut obj_bomb = String::from("let obj = {\"a\": 1};\n");
    for _ in 0..28 {
        obj_bomb.push_str("obj = {\"a\": obj, \"b\": obj};\n");
    }
    obj_bomb.push_str("obj");

    let obj_outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::new(42),
                BranchId::initial(),
                EvalLanguage::Expr,
                obj_bomb,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(
        obj_outcome.is_error(),
        "expected OOM guard on object doubling"
    );

    // Repeated single-element wrapping must respect value nesting depth (`expr_max_ast_depth`).
    let mut depth_bomb = String::from("let nested = [1];\n");
    for _ in 0..80 {
        depth_bomb.push_str("nested = [nested];\n");
    }
    depth_bomb.push_str("nested");

    let depth_outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::new(43),
                BranchId::initial(),
                EvalLanguage::Expr,
                depth_bomb,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(
        depth_outcome.is_error(),
        "expected depth limit error on deeply wrapped arrays"
    );

    // Large string replication inside an array literal must hit the byte budget before OOM.
    let repeats = (0..64).map(|_| "big").collect::<Vec<_>>().join(", ");
    let byte_bomb = format!("let big = \"a\" * 65536;\n[{repeats}]");
    let byte_outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::new(44),
                BranchId::initial(),
                EvalLanguage::Expr,
                byte_bomb,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(byte_outcome.is_error(), "expected byte budget error");
}

#[tokio::test]
async fn expr_to_string_json_stringify_and_unicode_case_enforce_string_byte_bounds() {
    let workspace = tempfile::tempdir().unwrap();
    let limits = EvalLimits {
        expr_max_string_bytes: 64,
        ..EvalLimits::default()
    };
    let manager =
        EvalKernelManager::new(EvalConfig::new(workspace.path()).with_limits(limits)).unwrap();

    // U+0390 (2 UTF-8 bytes) expands to 6 UTF-8 bytes under `upper()` (3x expansion).
    let upper_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                r#"upper("\u0390" * 20)"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(
        upper_res.is_error(),
        "upper() must enforce expr_max_string_bytes under Unicode expansion"
    );

    // U+0130 (2 UTF-8 bytes) expands to 3 UTF-8 bytes under `lower()`.
    let lower_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                r#"lower("\u0130" * 25)"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(
        lower_res.is_error(),
        "lower() must enforce expr_max_string_bytes under Unicode expansion"
    );

    // `json_stringify` and `to_string` must fail closed when serialized bytes exceed 64.
    for expr in [
        r#"json_stringify(["aaaaaaaaaa", "bbbbbbbbbb", "cccccccccc", "dddddddddd", "eeeeeeeeee", "ffffffffff"])"#,
        r#"to_string(["aaaaaaaaaa", "bbbbbbbbbb", "cccccccccc", "dddddddddd", "eeeeeeeeee", "ffffffffff"])"#,
    ] {
        let res = manager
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
        assert!(
            res.is_error(),
            "expected bounded string failure for `{expr}`"
        );
    }
}

#[tokio::test]
async fn expr_else_if_chain_enforces_ast_depth_limit() {
    let workspace = tempfile::tempdir().unwrap();
    let limits = EvalLimits {
        expr_max_ast_depth: 8,
        ..EvalLimits::default()
    };
    let manager =
        EvalKernelManager::new(EvalConfig::new(workspace.path()).with_limits(limits)).unwrap();

    // Short valid `if / else if / else` succeeds.
    let short_ok = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                "if false { 1 } else if true { 42 } else { 99 }",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!short_ok.is_error(), "{short_ok:?}");
    assert_eq!(short_ok.result, Some(json!(42)));

    // Deep `else if` chain exceeding `expr_max_ast_depth` fails closed.
    let mut chain = String::from("if false { 0 }");
    for idx in 1..=25 {
        write!(chain, " else if false {{ {idx} }}").unwrap();
    }
    chain.push_str(" else { 999 }");

    let deep_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                chain,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(
        deep_res.is_error(),
        "else-if chain exceeding expr_max_ast_depth must fail closed"
    );
}

#[tokio::test]
async fn eval_tool_enforces_fs_read_for_all_languages_and_non_amplification_for_fs_write() {
    let workspace = tempfile::tempdir().unwrap();
    let readonly_tool = EvalTool::new(EvalConfig::new(workspace.path())).unwrap();
    let root_handle = ResourceHandleId::new(WORKSPACE_ROOT_HANDLE).unwrap();
    let py_handle = ResourceHandleId::new(EVAL_PYTHON_PROGRAM_HANDLE).unwrap();

    // 1. `expr` with a non-empty grant envelope lacking `FsRead` MUST be denied.
    let expr_without_fs_read = readonly_tool
        .execute(
            make_invocation(
                1,
                1,
                100,
                json!({"language": "expr", "code": "1 + 1"}),
                vec![CapabilitySpec::SessionRead {
                    session_scope: None,
                }],
            ),
            make_tool_ctx(100),
        )
        .await;
    assert!(matches!(
        expr_without_fs_read,
        Err(SdkError::CapabilityDenied(_))
    ));

    // 2. Python with ONLY `ProcessSpawn` (missing `FsRead`) MUST be denied.
    let py_without_fs_read = readonly_tool
        .execute(
            make_invocation(
                1,
                1,
                101,
                json!({"language": "python", "code": "1 + 1"}),
                vec![CapabilitySpec::ProcessSpawn {
                    allowed_program_handles: vec![py_handle.clone()],
                    allow_network: false,
                }],
            ),
            make_tool_ctx(101),
        )
        .await;
    assert!(matches!(
        py_without_fs_read,
        Err(SdkError::CapabilityDenied(_))
    ));

    // 3. Narrowed `FsRead` (subpath, smaller max_read_bytes, or extension filter) MUST be denied.
    let narrowed_reads = [
        CapabilitySpec::FsRead {
            root_handle: root_handle.clone(),
            subpath: Some(RelativeResourcePath::parse("docs").unwrap()),
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        },
        CapabilitySpec::FsRead {
            root_handle: root_handle.clone(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: Some(128),
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        },
        CapabilitySpec::FsRead {
            root_handle: root_handle.clone(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: vec!["md".to_owned()],
            },
        },
        CapabilitySpec::FsRead {
            root_handle: root_handle.clone(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: false,
                allowed_extensions: Vec::new(),
            },
        },
    ];
    for (idx, narrowed) in narrowed_reads.into_iter().enumerate() {
        let call_num = 110u64.saturating_add(u64::try_from(idx).unwrap_or(0));
        let denied = readonly_tool
            .execute(
                make_invocation(
                    1,
                    1,
                    call_num,
                    json!({"language": "expr", "code": "1 + 1"}),
                    vec![narrowed],
                ),
                make_tool_ctx(call_num),
            )
            .await;
        assert!(
            matches!(denied, Err(SdkError::CapabilityDenied(_))),
            "narrowed FsRead case {idx} must be denied"
        );
    }

    // 4. Full-workspace `FsRead` derived from `invocation_capabilities` succeeds for `expr`.
    let expr_args = json!({"language": "expr", "code": "20 + 22"});
    let expr_caps = readonly_tool.invocation_capabilities(&expr_args).unwrap();
    let expr_ok = readonly_tool
        .execute(
            make_invocation(1, 1, 120, expr_args, expr_caps),
            make_tool_ctx(120),
        )
        .await
        .unwrap();
    assert_eq!(expr_ok.details_json["result"], json!(42));

    // 5. ReadWrite Python MUST reject narrowed `FsWrite` (subpath or smaller `max_write_bytes`).
    let writable_tool = EvalTool::new(
        EvalConfig::new(workspace.path()).with_workspace_access(WorkspaceAccessMode::ReadWrite),
    )
    .unwrap();
    let full_fs_read = CapabilitySpec::FsRead {
        root_handle: root_handle.clone(),
        subpath: None,
        constraints: FsConstraints {
            max_read_bytes: None,
            allow_list_dir: true,
            allow_subdirectories: true,
            allowed_extensions: Vec::new(),
        },
    };
    let py_spawn = CapabilitySpec::ProcessSpawn {
        allowed_program_handles: vec![py_handle],
        allow_network: false,
    };

    let narrowed_subpath_write = writable_tool
        .execute(
            make_invocation(
                1,
                1,
                130,
                json!({"language": "python", "code": "1 + 1"}),
                vec![
                    py_spawn.clone(),
                    full_fs_read.clone(),
                    CapabilitySpec::FsWrite {
                        root_handle: root_handle.clone(),
                        subpath: Some(RelativeResourcePath::parse("out").unwrap()),
                        max_write_bytes: None,
                    },
                ],
            ),
            make_tool_ctx(130),
        )
        .await;
    assert!(
        matches!(narrowed_subpath_write, Err(SdkError::CapabilityDenied(_))),
        "subpath-narrowed FsWrite must not amplify to full-workspace ReadWrite"
    );

    let narrowed_size_write = writable_tool
        .execute(
            make_invocation(
                1,
                1,
                131,
                json!({"language": "python", "code": "1 + 1"}),
                vec![
                    py_spawn,
                    full_fs_read,
                    CapabilitySpec::FsWrite {
                        root_handle,
                        subpath: None,
                        max_write_bytes: Some(1024),
                    },
                ],
            ),
            make_tool_ctx(131),
        )
        .await;
    assert!(
        matches!(narrowed_size_write, Err(SdkError::CapabilityDenied(_))),
        "max_write_bytes-narrowed FsWrite must not amplify to 16 MiB ReadWrite"
    );
}

#[tokio::test]
async fn external_kernels_and_descriptor_require_unbounded_fs_read_while_expr_allows_bounded() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    let configured_limit = u64::try_from(config.limits.max_read_file_bytes).unwrap();
    let tool = EvalTool::new(config).unwrap();

    let root_handle = ResourceHandleId::new(WORKSPACE_ROOT_HANDLE).unwrap();
    let py_handle = ResourceHandleId::new(EVAL_PYTHON_PROGRAM_HANDLE).unwrap();
    let node_handle = ResourceHandleId::new(EVAL_NODE_PROGRAM_HANDLE).unwrap();

    // Tool descriptor must declare unbounded workspace FsRead (`max_read_bytes: None`).
    let desc = tool.descriptor();
    assert!(desc.required_capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::FsRead {
            root_handle: handle,
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: true,
                ..
            },
        } if handle == &root_handle
    )));

    // External Python and JavaScript invocations must request unbounded FsRead (`None`).
    for lang in ["python", "javascript"] {
        let caps = tool
            .invocation_capabilities(&json!({"language": lang, "code": "1 + 1"}))
            .unwrap();
        assert!(
            caps.iter().any(|cap| matches!(
                cap,
                CapabilitySpec::FsRead {
                    constraints: FsConstraints {
                        max_read_bytes: None,
                        ..
                    },
                    ..
                }
            )),
            "external language `{lang}` must request max_read_bytes: None"
        );
    }

    // Pure-Rust `expr` enforces `max_read_file_bytes` inside `ConfinedRoot::read_file_bounded`,
    // so its invocation capability requests `Some(configured_limit)` and accepts that exact cap.
    let expr_caps = tool
        .invocation_capabilities(&json!({"language": "expr", "code": "1 + 1"}))
        .unwrap();
    assert!(expr_caps.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::FsRead {
            constraints: FsConstraints {
                max_read_bytes: Some(limit),
                ..
            },
            ..
        } if *limit == configured_limit
    )));

    // A host FsRead grant capped at `configured_limit` (or even `u64::MAX`) MUST be rejected for
    // external Python and JavaScript kernels because OS confinement grants whole-workspace read
    // access without a per-file byte limit.
    for (idx, (lang, prog_handle, granted_cap)) in [
        ("python", py_handle.clone(), configured_limit),
        ("python", py_handle, u64::MAX),
        ("javascript", node_handle.clone(), configured_limit),
        ("javascript", node_handle, u64::MAX),
    ]
    .into_iter()
    .enumerate()
    {
        let call_id = 200u64.saturating_add(u64::try_from(idx).unwrap_or(0));
        let denied = tool
            .execute(
                make_invocation(
                    1,
                    1,
                    call_id,
                    json!({"language": lang, "code": "1 + 1"}),
                    vec![
                        CapabilitySpec::ProcessSpawn {
                            allowed_program_handles: vec![prog_handle],
                            allow_network: false,
                        },
                        CapabilitySpec::FsRead {
                            root_handle: root_handle.clone(),
                            subpath: None,
                            constraints: FsConstraints {
                                max_read_bytes: Some(granted_cap),
                                allow_list_dir: true,
                                allow_subdirectories: true,
                                allowed_extensions: Vec::new(),
                            },
                        },
                    ],
                ),
                make_tool_ctx(call_id),
            )
            .await;
        assert!(
            matches!(denied, Err(SdkError::CapabilityDenied(_))),
            "capped FsRead ({granted_cap}) must be denied for external `{lang}` kernel"
        );
    }

    // The same `configured_limit` FsRead grant IS sufficient for pure-Rust `expr`.
    let expr_ok = tool
        .execute(
            make_invocation(
                1,
                1,
                210,
                json!({"language": "expr", "code": "19 + 23"}),
                vec![CapabilitySpec::FsRead {
                    root_handle,
                    subpath: None,
                    constraints: FsConstraints {
                        max_read_bytes: Some(configured_limit),
                        allow_list_dir: true,
                        allow_subdirectories: true,
                        allowed_extensions: Vec::new(),
                    },
                }],
            ),
            make_tool_ctx(210),
        )
        .await
        .unwrap();
    assert_eq!(expr_ok.details_json["result"], json!(42));
}

#[tokio::test]
async fn expr_oms_truncate_preserves_multibyte_boundaries_without_trailing_space_and_emits_notice()
{
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    let expected_thirty = format!("{}{TRUNCATION_NOTICE}", "a".repeat(7));
    let expected_twenty_four = format!("a{TRUNCATION_NOTICE}");
    let expected_emoji_only_notice = TRUNCATION_NOTICE.to_owned();

    let cases = [
        // 4-byte emoji straddling `cap + 1` when `cap <= TRUNCATION_NOTICE.len()`: must NOT pad space.
        (r#"oms_truncate("ab🚀", 4)"#, "ab".to_owned()),
        // 3-byte UTF-8 char straddling `cap + 1` below notice length.
        (r#"oms_truncate("aaa€", 4)"#, "aaa".to_owned()),
        // 4-byte emoji straddling `cap + 1` above notice length: must emit truncation notice.
        (
            r#"oms_truncate("a" * 28 + "🚀", 30)"#,
            expected_thirty.clone(),
        ),
        // 3-byte UTF-8 char straddling `cap + 1` above notice length: must emit truncation notice.
        (r#"oms_truncate("a" * 29 + "€", 30)"#, expected_thirty),
        // Exact boundary `cap == TRUNCATION_NOTICE.len() + 1`.
        (r#"oms_truncate("a" * 25, 24)"#, expected_twenty_four),
        // Body cap smaller than leading 4-byte emoji still emits truncation notice cleanly.
        (r#"oms_truncate("🚀" * 7, 25)"#, expected_emoji_only_notice),
        // Non-positive caps clamp to 1 byte (without splitting multi-byte chars).
        (r#"oms_truncate("hello", 0)"#, "h".to_owned()),
        (r#"oms_truncate("hello", -5)"#, "h".to_owned()),
        (r#"oms_truncate("🚀", 0)"#, String::new()),
        // Exact-fit multi-byte text must remain completely untruncated.
        (r#"oms_truncate("ab🚀", 6)"#, "ab🚀".to_owned()),
        // Container display truncation with multi-byte element straddling `cap + 1`.
        (r#"oms_truncate(["ab", "🚀"], 8)"#, r#"["ab",""#.to_owned()),
    ];

    for (code, expected) in cases {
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
        assert!(!outcome.is_error(), "expr `{code}` failed: {outcome:?}");
        assert_eq!(
            outcome.result,
            Some(json!(expected)),
            "unexpected oms_truncate result for `{code}`"
        );
    }
}

#[tokio::test]
async fn expr_deep_left_recursive_pipeline_additive_and_postfix_chains_enforce_ast_depth() {
    let workspace = tempfile::tempdir().unwrap();
    let manager = EvalKernelManager::new(EvalConfig::new(workspace.path())).unwrap();

    // Deep chained `|>`, `+`, `.a`, and `[0]` chains must fail closed against default `expr_max_ast_depth = 64`
    // without building deep ASTs or overflowing stack on Drop.
    let deep_pipes = format!("1{}", " |> abs()".repeat(200));
    let very_deep_pipes = format!("1{}", " |> abs".repeat(5_400));
    let deep_adds = (0..5_000).map(|_| "1").collect::<Vec<_>>().join(" + ");
    let deep_members = format!("let root = {{}}; root{}", ".a".repeat(5_000));
    let deep_indexes = format!("let arr = [0]; arr{}", "[0]".repeat(200));
    let mixed_precedence = format!(
        "let root = {{}}; root{}{}{}{}",
        ".a".repeat(25),
        " * 1".repeat(25),
        " + 1".repeat(25),
        " |> abs".repeat(25)
    );
    let nested_paren_left_chain = format!(
        "(({}){}){}",
        (0..25).map(|_| "1").collect::<Vec<_>>().join(" + "),
        " + 1".repeat(25),
        " + 1".repeat(25)
    );

    for (label, code) in [
        ("pipe-200", deep_pipes),
        ("pipe-5400", very_deep_pipes),
        ("add-5000", deep_adds),
        ("member-5000", deep_members),
        ("index-200", deep_indexes),
        ("mixed-precedence", mixed_precedence),
        ("nested-paren-left-chain", nested_paren_left_chain),
    ] {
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
        assert!(
            outcome.is_error(),
            "expected AST depth rejection for `{label}`, got {outcome:?}"
        );
        match outcome.status {
            EvalExecutionStatus::RuntimeError(err) => {
                assert!(
                    err.message.contains("max depth"),
                    "expected max depth error for `{label}`, got {err:?}"
                );
            }
            other => panic!("expected runtime error for `{label}`, got {other:?}"),
        }
    }

    // Normal chained expressions comfortably below `expr_max_ast_depth = 64` continue to work.
    let ok_chain = format!(
        "let nested = {{\"a\": {{\"b\": {{\"c\": 5}}}}}}; nested.a.b.c + {} |> abs() |> abs()",
        (0..10).map(|_| "1").collect::<Vec<_>>().join(" + ")
    );
    let ok_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Expr,
                ok_chain,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!ok_res.is_error(), "{ok_res:?}");
    assert_eq!(ok_res.result, Some(json!(15)));
}

#[tokio::test]
async fn expr_oversized_result_drops_structured_json_and_sets_truncated_within_output_cap() {
    let workspace = tempfile::tempdir().unwrap();
    let tool = EvalTool::new(EvalConfig::new(workspace.path())).unwrap();

    // Large array of 64 KiB strings exceeds `max_output_bytes = 1024`: `details_json["result"]`
    // must be dropped to null, `truncated` must be true, and `result_repr` must stay <= 1024 bytes.
    let big_code = r#"let piece = "a" * 65536; [piece, piece, piece, piece]"#;
    let big_args = json!({
        "language": "expr",
        "code": big_code,
        "max_output_bytes": 1024
    });
    let big_caps = tool.invocation_capabilities(&big_args).unwrap();
    let tool_out = tool
        .execute(
            make_invocation(1, 1, 301, big_args, big_caps),
            make_tool_ctx(301),
        )
        .await
        .unwrap();
    assert!(!tool_out.is_error, "{tool_out:?}");
    assert!(
        tool_out.details_json["result"].is_null(),
        "oversized expr result must be omitted from details_json: {:?}",
        tool_out.details_json
    );
    assert_eq!(tool_out.details_json["truncated"], json!(true));
    let repr = tool_out.details_json["result_repr"]
        .as_str()
        .expect("oversized expr result should retain bounded result_repr preview");
    assert!(
        repr.len() <= 1024,
        "result_repr exceeded cap: {}",
        repr.len()
    );
    assert_ne!(repr, "");

    // An in-budget result under the same cap returns structured JSON with `truncated == false`.
    let small_args = json!({
        "language": "expr",
        "code": "[1, 2, 3]",
        "max_output_bytes": 1024
    });
    let small_caps = tool.invocation_capabilities(&small_args).unwrap();
    let small_out = tool
        .execute(
            make_invocation(1, 1, 302, small_args, small_caps),
            make_tool_ctx(302),
        )
        .await
        .unwrap();
    assert!(!small_out.is_error, "{small_out:?}");
    assert_eq!(small_out.details_json["result"], json!([1, 2, 3]));
    assert_eq!(small_out.details_json["truncated"], json!(false));
}

#[tokio::test]
async fn eval_tool_denies_empty_grants_for_python_javascript_and_expr_in_readonly_and_readwrite_modes()
 {
    let workspace = tempfile::tempdir().unwrap();
    fs::write(workspace.path().join("secret.txt"), "workspace-secret").unwrap();

    // 1. ReadOnly workspace mode: empty grant list MUST fail closed with `CapabilityDenied`
    //    across Python, JavaScript (all aliases), and `expr` without spawning any kernel.
    let readonly_tool = EvalTool::new(EvalConfig::new(workspace.path())).unwrap();
    let readonly_cases = [
        ("python", "oms_read('secret.txt')"),
        ("py", "1 + 1"),
        ("javascript", "oms_read('secret.txt')"),
        ("js", "1 + 1"),
        ("node", "1 + 1"),
        ("expr", r#"oms_read("secret.txt")"#),
        ("expr", "1 + 1"),
    ];
    for (idx, (lang, code)) in readonly_cases.into_iter().enumerate() {
        let call_id = 500u64.saturating_add(u64::try_from(idx).unwrap_or(0));
        let denied = readonly_tool
            .execute(
                make_invocation(
                    1,
                    1,
                    call_id,
                    json!({"language": lang, "code": code}),
                    Vec::new(),
                ),
                make_tool_ctx(call_id),
            )
            .await;
        assert!(
            matches!(denied, Err(SdkError::CapabilityDenied(_))),
            "readonly empty grants must fail closed for `{lang}` (`{code}`), got {denied:?}"
        );
    }
    assert_eq!(readonly_tool.manager().active_kernel_count(), 0);

    // 2. ReadWrite workspace mode: empty grant list MUST fail closed for Python, JavaScript,
    //    and `expr` without spawning any kernel or creating any workspace file.
    let readwrite_tool = EvalTool::new(
        EvalConfig::new(workspace.path()).with_workspace_access(WorkspaceAccessMode::ReadWrite),
    )
    .unwrap();
    let readwrite_cases = [
        ("python", "open('ungranted_py.txt', 'w').write('x')"),
        ("javascript", "1 + 1"),
        ("expr", "1 + 1"),
    ];
    for (idx, (lang, code)) in readwrite_cases.into_iter().enumerate() {
        let call_id = 520u64.saturating_add(u64::try_from(idx).unwrap_or(0));
        let denied = readwrite_tool
            .execute(
                make_invocation(
                    1,
                    1,
                    call_id,
                    json!({"language": lang, "code": code}),
                    Vec::new(),
                ),
                make_tool_ctx(call_id),
            )
            .await;
        assert!(
            matches!(denied, Err(SdkError::CapabilityDenied(_))),
            "read-write empty grants must fail closed for `{lang}`, got {denied:?}"
        );
    }
    assert_eq!(readwrite_tool.manager().active_kernel_count(), 0);
    assert!(!workspace.path().join("ungranted_py.txt").exists());

    // ReadWrite workspace mode with only ReadOnly grants (omitting `FsWrite`) MUST also deny
    // both Python and JavaScript.
    let root_handle = ResourceHandleId::new(WORKSPACE_ROOT_HANDLE).unwrap();
    let full_fs_read = CapabilitySpec::FsRead {
        root_handle,
        subpath: None,
        constraints: FsConstraints {
            max_read_bytes: None,
            allow_list_dir: true,
            allow_subdirectories: true,
            allowed_extensions: Vec::new(),
        },
    };
    for (idx, (lang, prog_handle)) in [
        ("python", EVAL_PYTHON_PROGRAM_HANDLE),
        ("javascript", EVAL_NODE_PROGRAM_HANDLE),
    ]
    .into_iter()
    .enumerate()
    {
        let call_id = 530u64.saturating_add(u64::try_from(idx).unwrap_or(0));
        let denied = readwrite_tool
            .execute(
                make_invocation(
                    1,
                    1,
                    call_id,
                    json!({"language": lang, "code": "1 + 1"}),
                    vec![
                        CapabilitySpec::ProcessSpawn {
                            allowed_program_handles: vec![
                                ResourceHandleId::new(prog_handle).unwrap(),
                            ],
                            allow_network: false,
                        },
                        full_fs_read.clone(),
                    ],
                ),
                make_tool_ctx(call_id),
            )
            .await;
        assert!(
            matches!(denied, Err(SdkError::CapabilityDenied(_))),
            "read-write `{lang}` without FsWrite grant must fail closed, got {denied:?}"
        );
    }
    assert_eq!(readwrite_tool.manager().active_kernel_count(), 0);

    // 3. Network-enabled ReadWrite mode and FallbackToExpr policy MUST both reject empty grants.
    let net_rw_tool = EvalTool::new(
        EvalConfig::new(workspace.path())
            .with_workspace_access(WorkspaceAccessMode::ReadWrite)
            .with_network_access(NetworkAccessMode::Enabled),
    )
    .unwrap();
    for (idx, lang) in ["python", "javascript"].into_iter().enumerate() {
        let call_id = 540u64.saturating_add(u64::try_from(idx).unwrap_or(0));
        let denied = net_rw_tool
            .execute(
                make_invocation(
                    1,
                    1,
                    call_id,
                    json!({"language": lang, "code": "1 + 1"}),
                    Vec::new(),
                ),
                make_tool_ctx(call_id),
            )
            .await;
        assert!(
            matches!(denied, Err(SdkError::CapabilityDenied(_))),
            "network+readwrite empty grants must fail closed for `{lang}`, got {denied:?}"
        );
    }

    let fallback_tool = EvalTool::new(
        EvalConfig::new(workspace.path())
            .with_python_interpreter(workspace.path().join("missing-python"))
            .with_javascript_interpreter(workspace.path().join("missing-node"))
            .with_missing_interpreter_policy(MissingInterpreterPolicy::FallbackToExpr),
    )
    .unwrap();
    for (idx, lang) in ["python", "javascript"].into_iter().enumerate() {
        let call_id = 550u64.saturating_add(u64::try_from(idx).unwrap_or(0));
        let denied = fallback_tool
            .execute(
                make_invocation(
                    1,
                    1,
                    call_id,
                    json!({"language": lang, "code": "20 + 22"}),
                    Vec::new(),
                ),
                make_tool_ctx(call_id),
            )
            .await;
        assert!(
            matches!(denied, Err(SdkError::CapabilityDenied(_))),
            "FallbackToExpr must not bypass empty-grant denial for `{lang}`, got {denied:?}"
        );
    }
}
