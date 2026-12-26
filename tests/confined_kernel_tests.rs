//! Behavior-named integration tests for live OS-confined stateful Python and JavaScript kernels:
//! persistence across calls, `oms_read`/`oms_json` workspace confinement, timeout kill & recovery,
//! R19 secret env scrubbing, sentinel spoofing resistance, output truncation, cancellation, and
//! deterministic teardown on `Drop`.
//!
//! Tests cleanly skip when the host interpreter (`python3`/`node`) or workspace-scoped OS
//! confinement backend (e.g. Windows `AppContainer`) is unavailable on the current platform.

use std::{fs, sync::Arc, time::Duration};

use oms_contracts::{BranchId, LogicalCallId, SessionId, ToolInvocation, TurnId};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, SdkError, Tool,
    ToolExecutionContext,
};
use oms_tool_eval::{
    EVAL_TOOL_ID, EvalConfig, EvalError, EvalExecutionStatus, EvalKernelManager, EvalLanguage,
    EvalRequest, EvalTool, WorkspaceAccessMode,
};
use serde_json::json;

fn python_confined_available(config: &EvalConfig) -> bool {
    let mgr = EvalKernelManager::new(config.clone()).unwrap();
    let probe = mgr.probe_language(EvalLanguage::Python);
    if !probe.available {
        eprintln!(
            "skipping confined Python test: {}",
            probe.reason.unwrap_or_else(|| "unavailable".to_owned())
        );
    }
    probe.available
}

fn javascript_confined_available(config: &EvalConfig) -> bool {
    let mgr = EvalKernelManager::new(config.clone()).unwrap();
    let probe = mgr.probe_language(EvalLanguage::JavaScript);
    if !probe.available {
        eprintln!(
            "skipping confined JavaScript test: {}",
            probe.reason.unwrap_or_else(|| "unavailable".to_owned())
        );
    }
    probe.available
}

#[tokio::test]
async fn python_kernel_persists_state_across_cells_isolates_sessions_and_resets() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }

    let manager = EvalKernelManager::new(config).unwrap();

    let cell_one = manager
        .execute(
            EvalRequest::new(
                SessionId::new(1),
                BranchId::new(1),
                EvalLanguage::Python,
                "counter = 10\ndef bump(delta):\n    global counter\n    counter += delta\n    return counter\nprint('initialized')\ncounter",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!cell_one.is_error(), "{cell_one:?}");
    assert_eq!(cell_one.stdout, "initialized\n");
    assert_eq!(cell_one.result, Some(json!(10)));
    assert_eq!(cell_one.execution_count, 1);
    assert!(cell_one.confinement_backend.is_some());
    let first_kernel_id = cell_one.kernel_id;

    // Second cell reuses the exact same persistent kernel process and sees `bump` and `counter`.
    let cell_two = manager
        .execute(
            EvalRequest::new(
                SessionId::new(1),
                BranchId::new(1),
                EvalLanguage::Python,
                "bump(32)",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!cell_two.is_error(), "{cell_two:?}");
    assert_eq!(cell_two.kernel_id, first_kernel_id);
    assert_eq!(cell_two.result, Some(json!(42)));
    assert_eq!(cell_two.execution_count, 2);

    // A separate session gets its own isolated confined kernel and does NOT see `counter`.
    let other_session = manager
        .execute(
            EvalRequest::new(
                SessionId::new(2),
                BranchId::new(1),
                EvalLanguage::Python,
                "'counter' in globals()",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!other_session.is_error(), "{other_session:?}");
    assert_eq!(other_session.result, Some(json!(false)));
    assert_ne!(other_session.kernel_id, first_kernel_id);

    // `reset: true` wipes namespace inside session 1 cleanly.
    let after_reset = manager
        .execute(
            EvalRequest::new(
                SessionId::new(1),
                BranchId::new(1),
                EvalLanguage::Python,
                "'counter' in globals()",
            )
            .with_reset(true),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!after_reset.is_error(), "{after_reset:?}");
    assert!(after_reset.restarted);
    assert_eq!(after_reset.result, Some(json!(false)));
    assert_eq!(after_reset.execution_count, 1);

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_prelude_oms_read_and_oms_json_enforce_workspace_boundary() {
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    fs::write(workspace.path().join("notes.txt"), "alpha\nbeta\ngamma\n").unwrap();
    fs::write(
        workspace.path().join("manifest.json"),
        r#"{"name":"oms-tool-eval","ok":true}"#,
    )
    .unwrap();
    let outside_secret = outside.path().join("host-secret.txt");
    fs::write(&outside_secret, "DO_NOT_READ_OUTSIDE_WORKSPACE").unwrap();

    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    // Workspace reads and `os.getcwd()` work cleanly inside the confined workspace.
    let ok_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import os\n{\"cwd_ok\": os.path.realpath(os.getcwd()) == oms_workspace(), \"line2\": oms_read('notes.txt', 2, 1), \"json\": oms_json('manifest.json')}",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!ok_res.is_error(), "{ok_res:?}");
    assert_eq!(
        ok_res.result,
        Some(json!({
            "cwd_ok": true,
            "line2": "beta\n",
            "json": {"name": "oms-tool-eval", "ok": true}
        }))
    );

    // Attempting to read outside the workspace fails both in `oms_read` and in raw `open(...)`
    // because OS confinement denies non-workspace filesystem paths!
    let outside_json = serde_json::to_string(&outside_secret.to_string_lossy()).unwrap();
    let escape_code = format!(
        "results = {{}}\ntry:\n    oms_read({outside_json})\n    results['helper'] = 'leaked'\nexcept Exception as e:\n    results['helper'] = type(e).__name__\ntry:\n    open({outside_json}, 'r').read()\n    results['raw'] = 'leaked'\nexcept Exception as e:\n    results['raw'] = type(e).__name__\nresults",
    );
    let escaped = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                escape_code,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!escaped.is_error(), "{escaped:?}");
    let obj = escaped.result.unwrap();
    assert_eq!(obj["helper"], json!("PermissionError"));
    assert_eq!(obj["raw"], json!("PermissionError"));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_enforces_timeout_kills_process_tree_and_restarts_cleanly() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    // Seed persistent state first so we can verify the hung kernel is actually killed and replaced.
    let seed = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "survived_timeout = True",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!seed.is_error(), "{seed:?}");
    let old_pid = manager
        .kernel_pid(
            SessionId::initial(),
            BranchId::initial(),
            EvalLanguage::Python,
        )
        .expect("live python kernel must have a PID");

    // Trigger an infinite loop with a short timeout.
    let timed_out = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import time\ntime.sleep(30)",
            )
            .with_timeout_ms(250),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(timed_out.timed_out(), "{timed_out:?}");
    assert!(timed_out.is_error());
    assert!(matches!(
        timed_out.status,
        EvalExecutionStatus::TimedOut { timeout_ms: 250 }
    ));
    assert!(!manager.has_live_kernel(
        SessionId::initial(),
        BranchId::initial(),
        EvalLanguage::Python
    ));

    // Confirm the killed process is actually gone on the OS.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!oms_confinement::process_is_running(old_pid));

    // Next call seamlessly spawns a brand-new confined kernel without stale state.
    let recovered = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "'survived_timeout' in globals()",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!recovered.is_error(), "{recovered:?}");
    assert_eq!(recovered.result, Some(json!(false)));
    assert_ne!(recovered.kernel_id, seed.kernel_id);

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_scrubs_host_and_extra_secret_environment_variables() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path()).with_extra_env(vec![
        ("SAFE_EVAL_TAG".to_owned(), "clean-value".to_owned()),
        (
            "OPENAI_API_KEY".to_owned(),
            "sk-live-do-not-leak".to_owned(),
        ),
        ("GITHUB_TOKEN".to_owned(), "ghp_do_not_leak".to_owned()),
        ("MY_DB_PASSWORD".to_owned(), "hunter2".to_owned()),
        ("INNOCUOUS_KEY".to_owned(), "sk-hidden-prefix".to_owned()),
        ("LD_PRELOAD".to_owned(), "/tmp/nonexistent.so".to_owned()),
    ]);
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import os\ndict(os.environ)",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error(), "{outcome:?}");
    let env_map = outcome.result.unwrap();
    let env_obj = env_map
        .as_object()
        .expect("os.environ must serialize to object");
    assert_eq!(env_obj.get("SAFE_EVAL_TAG"), Some(&json!("clean-value")));

    // Every single key visible inside the confined kernel must belong to the explicit allowlist,
    // guaranteeing no ambient host secret environment variables leaked through.
    let allowed_baseline = [
        "HOME",
        "LANG",
        "LC_ALL",
        "NO_COLOR",
        "OMS_EVAL_MAX_OUTPUT_BYTES",
        "OMS_EVAL_MAX_READ_BYTES",
        "OMS_EVAL_WORKSPACE",
        "PATH",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONIOENCODING",
        "PYTHONNOUSERSITE",
        "PYTHONUNBUFFERED",
        "SAFE_EVAL_TAG",
        "TEMP",
        "TMP",
        "TMPDIR",
    ];
    let unix_baseline: &[&str] = if cfg!(unix) { &["OPENSSL_CONF"] } else { &[] };
    let macos_framework_vars: &[&str] = if cfg!(target_os = "macos") {
        &["__PYVENV_LAUNCHER__", "__CF_USER_TEXT_ENCODING", "LC_CTYPE"]
    } else {
        &[]
    };
    for key in env_obj.keys() {
        assert!(
            allowed_baseline.contains(&key.as_str())
                || unix_baseline.contains(&key.as_str())
                || macos_framework_vars.contains(&key.as_str()),
            "unexpected host env var `{key}` leaked into confined Python kernel"
        );
    }
    #[cfg(unix)]
    assert_eq!(env_obj.get("OPENSSL_CONF"), Some(&json!("/dev/null")));
    #[cfg(not(unix))]
    assert_eq!(env_obj.get("OPENSSL_CONF"), None);

    for forbidden in [
        "OPENAI_API_KEY",
        "GITHUB_TOKEN",
        "MY_DB_PASSWORD",
        "INNOCUOUS_KEY",
        "LD_PRELOAD",
    ] {
        assert!(
            env_map.get(forbidden).is_none(),
            "forbidden env var `{forbidden}` leaked into confined Python kernel"
        );
        assert!(
            outcome.scrubbed_env_keys.iter().any(|key| key == forbidden),
            "expected `{forbidden}` in scrubbed_env_keys"
        );
    }

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_resists_sentinel_and_json_frame_spoofing_on_stdout_and_raw_fd() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    // User code tries to spoof both bare NDJSON frames, fake sentinel prefixes, and direct
    // OS-level `os.write(1, ...)` writes BEFORE computing the real return value `999`.
    let spoof_code = r#"
import os, sys
print('{"type":"done","id":1,"nonce":"fake","status":"ok","result":0}')
print('__OMS_EVAL_FRAME_00000000000000000000000000000000__ {"type":"done","id":1,"nonce":"fake","status":"ok","result":0}')
os.write(1, b'{"type":"done","id":1,"nonce":"raw","status":"ok","result":-1}\n')
real_marker = 999
real_marker
"#;

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                spoof_code,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error(), "{outcome:?}");
    assert_eq!(outcome.result, Some(json!(999)));
    assert!(
        outcome
            .stdout
            .contains(r#"{"type":"done","id":1,"nonce":"fake""#)
    );
    assert!(
        outcome
            .stdout
            .contains(r#"{"type":"done","id":1,"nonce":"raw""#)
    );

    // Kernel must still be healthy and synchronized for subsequent cells!
    let follow_up = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "real_marker + 1",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!follow_up.is_error(), "{follow_up:?}");
    assert_eq!(follow_up.result, Some(json!(1000)));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_blocks_network_subprocesses_and_workspace_writes_when_read_only() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }

    // Bind a real live loopback TCP listener so an unconfined socket connection would succeed
    // (avoiding false-green `ConnectionRefusedError` on an unbound port).
    let live_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let live_port = live_listener.local_addr().unwrap().port();

    let manager = EvalKernelManager::new(config).unwrap();

    let probe_code = format!(
        r"
import errno, socket, subprocess, sys
res = {{}}
try:
    with open('should_not_write.txt', 'w') as fh:
        fh.write('boom')
    res['write'] = 'allowed'
except Exception as exc:
    res['write'] = type(exc).__name__

try:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    sock.connect(('127.0.0.1', {live_port}))
    sock.close()
    res['net'] = 'allowed'
except Exception as exc:
    res['net'] = type(exc).__name__
    res['net_errno'] = getattr(exc, 'errno', None)

try:
    subprocess.run([sys.executable, '-c', 'pass'], check=False)
    res['subproc'] = 'allowed'
except Exception as exc:
    res['subproc'] = type(exc).__name__
    res['subproc_errno'] = getattr(exc, 'errno', None)

res
"
    );

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                probe_code,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    drop(live_listener);
    assert!(!outcome.is_error(), "{outcome:?}");
    let res = outcome.result.unwrap();
    assert_eq!(res["write"], json!("PermissionError"), "{res:?}");
    assert_eq!(res["net"], json!("PermissionError"), "{res:?}");
    assert_eq!(res["subproc"], json!("PermissionError"), "{res:?}");
    assert!(!workspace.path().join("should_not_write.txt").exists());

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_captures_stderr_and_survives_runtime_exceptions() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let init = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "preserved_value = 77",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!init.is_error());

    let errored = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import sys\nsys.stderr.write('warn-line\\n')\nraise ValueError('bad input')",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(errored.is_error());
    assert_eq!(errored.stderr, "warn-line\n");
    match errored.status {
        EvalExecutionStatus::RuntimeError(err) => {
            assert_eq!(err.ename, "ValueError");
            assert_eq!(err.message, "bad input");
            assert_ne!(err.traceback, Vec::<String>::new());
        }
        other => panic!("expected runtime error, got {other:?}"),
    }

    // Kernel remains alive and preserves state from prior cells!
    let after = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "preserved_value + 3",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!after.is_error());
    assert_eq!(after.kernel_id, init.kernel_id);
    assert_eq!(after.result, Some(json!(80)));

    manager.shutdown_all().await;
}

#[cfg(unix)]
#[tokio::test]
async fn python_kernel_oms_read_rejects_escaping_symlink() {
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let secret = outside.path().join("outside.txt");
    fs::write(&secret, "secret-outside").unwrap();
    std::os::unix::fs::symlink(&secret, workspace.path().join("escape_link.txt")).unwrap();

    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "oms_read('escape_link.txt')",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(outcome.is_error(), "escaping symlink must be rejected");
    assert!(!outcome.stdout.contains("secret-outside"));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_evicts_idle_slot_when_max_active_kernels_cap_reached() {
    let workspace = tempfile::tempdir().unwrap();
    let limits = oms_tool_eval::EvalLimits {
        max_active_kernels: 1,
        ..oms_tool_eval::EvalLimits::default()
    };
    let config = EvalConfig::new(workspace.path()).with_limits(limits);
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let first = manager
        .execute(
            EvalRequest::new(
                SessionId::new(100),
                BranchId::initial(),
                EvalLanguage::Python,
                "slot_one = True\n1",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!first.is_error());
    let first_pid = manager
        .kernel_pid(
            SessionId::new(100),
            BranchId::initial(),
            EvalLanguage::Python,
        )
        .unwrap();

    let second = manager
        .execute(
            EvalRequest::new(
                SessionId::new(200),
                BranchId::initial(),
                EvalLanguage::Python,
                "2",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!second.is_error());
    assert_eq!(manager.active_kernel_count(), 1);
    assert!(!manager.has_live_kernel(
        SessionId::new(100),
        BranchId::initial(),
        EvalLanguage::Python
    ));

    let mut exited = false;
    for _ in 0..20 {
        if !oms_confinement::process_is_running(first_pid) {
            exited = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        exited,
        "evicted idle kernel PID {first_pid} was not terminated"
    );

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_truncates_excessive_output_without_corrupting_utf8() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "print('🚀' * 200)\n'done'",
            )
            .with_max_output_bytes(64),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error(), "{outcome:?}");
    assert!(outcome.truncated);
    assert!(outcome.stdout.len() <= 64);
    assert_eq!(outcome.result, Some(json!("done")));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_restart_shutdown_and_teardown_on_drop_kill_subprocess() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }

    let pid_before_drop: u32;
    {
        let manager = EvalKernelManager::new(config).unwrap();
        let res = manager
            .execute(
                EvalRequest::new(
                    SessionId::initial(),
                    BranchId::initial(),
                    EvalLanguage::Python,
                    "x = 1",
                ),
                CancelSignal::never(),
            )
            .await
            .unwrap();
        assert!(!res.is_error());
        assert_eq!(manager.active_kernel_count(), 1);
        let first_pid = manager
            .kernel_pid(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
            )
            .unwrap();

        // Explicit restart kills old process and starts a fresh PID.
        manager
            .restart_kernel(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
            )
            .await
            .unwrap();
        let second_pid = manager
            .kernel_pid(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
            )
            .unwrap();
        assert_ne!(first_pid, second_pid);
        pid_before_drop = second_pid;
        // Drop `manager` WITHOUT calling `shutdown_all()` to verify Drop kills the process tree!
    }

    // Give the kernel a brief moment to reap after SIGKILL from Drop.
    let mut exited = false;
    for _ in 0..20 {
        if !oms_confinement::process_is_running(pid_before_drop) {
            exited = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        exited,
        "confined Python kernel PID {pid_before_drop} survived Drop!"
    );
}

#[tokio::test]
async fn python_kernel_cancellation_kills_running_cell_immediately() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = Arc::new(EvalKernelManager::new(config).unwrap());
    let (cancel_tx, cancel_signal) = CancelSignal::channel();

    let cancel_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(120)).await;
        cancel_tx.send(true).unwrap();
    });

    let err = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import time\ntime.sleep(30)",
            )
            .with_timeout_ms(10_000),
            cancel_signal,
        )
        .await
        .unwrap_err();
    cancel_task.await.unwrap();
    assert!(matches!(err, EvalError::Cancelled(_)), "got {err:?}");
    assert!(!manager.has_live_kernel(
        SessionId::initial(),
        BranchId::initial(),
        EvalLanguage::Python
    ));
}

#[tokio::test]
async fn eval_tool_executes_persistent_python_kernel_through_sdk_trait() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let tool = EvalTool::new(config).unwrap();

    let ctx = |id| ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("test")),
        progress: ProgressReporter::noop(LogicalCallId::new(id)),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    };

    let first_args = json!({
        "language": "py",
        "code": "items = [1, 2, 3]\nsum(items)"
    });
    let first_caps = tool.invocation_capabilities(&first_args).unwrap();
    let first = tool
        .execute(
            ToolInvocation {
                logical_call_id: LogicalCallId::new(1),
                tool_id: EVAL_TOOL_ID.to_owned(),
                arguments_json: first_args,
                session_id: SessionId::new(9),
                branch_id: BranchId::new(1),
                turn_id: TurnId::initial(),
                binding: None,
                granted_capabilities: first_caps,
            },
            ctx(1),
        )
        .await
        .unwrap();
    assert!(!first.is_error, "{first:?}");
    assert_eq!(first.details_json["result"], json!(6));

    let second_args = json!({
        "language": "python",
        "code": "items.append(4)\nsum(items)"
    });
    let second_caps = tool.invocation_capabilities(&second_args).unwrap();
    let second = tool
        .execute(
            ToolInvocation {
                logical_call_id: LogicalCallId::new(2),
                tool_id: EVAL_TOOL_ID.to_owned(),
                arguments_json: second_args,
                session_id: SessionId::new(9),
                branch_id: BranchId::new(1),
                turn_id: TurnId::initial(),
                binding: None,
                granted_capabilities: second_caps,
            },
            ctx(2),
        )
        .await
        .unwrap();
    assert!(!second.is_error, "{second:?}");
    assert_eq!(second.details_json["result"], json!(10));

    tool.manager().shutdown_all().await;
}

#[tokio::test]
async fn javascript_kernel_persists_state_and_prelude_when_node_is_available() {
    let workspace = tempfile::tempdir().unwrap();
    fs::write(workspace.path().join("pkg.json"), r#"{"v":42}"#).unwrap();
    let config = EvalConfig::new(workspace.path());
    if !javascript_confined_available(&config) {
        return;
    }

    let manager = EvalKernelManager::new(config).unwrap();
    let first = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::JavaScript,
                "var base = oms_json('pkg.json').v; console.log('loaded'); base",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!first.is_error(), "{first:?}");
    assert_eq!(first.stdout, "loaded\n");
    assert_eq!(first.result, Some(json!(42)));

    let second = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::JavaScript,
                "base + 8",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!second.is_error(), "{second:?}");
    assert_eq!(second.result, Some(json!(50)));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_handles_full_budget_control_char_output_without_protocol_violation() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    // 64 KiB of `\x01` expands 6x into `\u0001` JSON escapes (~393 KiB) inside the done frame.
    let ctrl_res = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "print('\\x01' * 65536, end='')\n'survived'",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!ctrl_res.is_error(), "{ctrl_res:?}");
    assert_eq!(ctrl_res.stdout.len(), 65_536);
    assert_eq!(ctrl_res.result, Some(json!("survived")));

    // Kernel must remain healthy after the large control-character frame.
    let follow_up = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "1 + 1",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!follow_up.is_error(), "{follow_up:?}");
    assert_eq!(follow_up.kernel_id, ctrl_res.kernel_id);
    assert_eq!(follow_up.result, Some(json!(2)));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_preserves_contiguous_prefix_on_multibyte_truncation() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import sys\nsys.stdout.write('abc')\nsys.stdout.write('🚀')\nsys.stdout.write('xy')\n'ok'",
            )
            .with_max_output_bytes(5),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error(), "{outcome:?}");
    assert!(outcome.truncated);
    assert_eq!(outcome.stdout, "abc");
    assert_eq!(outcome.result, Some(json!("ok")));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_decodes_utf8_split_across_raw_fd_reads_without_sync_marker_leak() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    // Place a 4-byte emoji straddling the 4096-byte raw `os.read(capture_read_fd, 4096)` boundary.
    let split_utf8 = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import os\npayload = ('a' * 4094 + '🚀' + 'tail').encode('utf-8')\nos.write(1, payload)\n'ok'",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!split_utf8.is_error(), "{split_utf8:?}");
    assert!(
        !split_utf8.stdout.contains('\u{FFFD}'),
        "split UTF-8 across 4096-byte raw fd read must not corrupt into U+FFFD"
    );
    assert!(split_utf8.stdout.ends_with("🚀tail"));

    // Large raw fd 1 burst followed by a clean cell must never leak internal sync markers.
    let burst = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import os\nfor idx in range(64):\n    os.write(1, b'z' * 4096)\n'burst'",
            )
            .with_max_output_bytes(1024),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!burst.is_error(), "{burst:?}");
    assert!(!burst.stdout.contains("OMS_SYNC"));

    let clean_next = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "print('clean')\n'after'",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!clean_next.is_error(), "{clean_next:?}");
    assert_eq!(clean_next.stdout, "clean\n");
    assert!(!clean_next.stdout.contains("OMS_SYNC"));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_oms_read_handles_negative_limit_and_double_dot_filename() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    fs::write(workspace.path().join("..meta"), "one\ntwo\nthree\n").unwrap();
    let manager = EvalKernelManager::new(config).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "{\"full\": oms_read('..meta'), \"neg\": oms_read('..meta', 1, -1), \"zero\": oms_read('..meta', 1, 0), \"line2\": oms_read('..meta', 2, 1)}",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error(), "{outcome:?}");
    assert_eq!(
        outcome.result,
        Some(json!({
            "full": "one\ntwo\nthree\n",
            "neg": "",
            "zero": "",
            "line2": "two\n",
        }))
    );

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_reclaims_dead_slot_before_evicting_older_live_kernel() {
    let workspace = tempfile::tempdir().unwrap();
    let limits = oms_tool_eval::EvalLimits {
        max_active_kernels: 2,
        ..oms_tool_eval::EvalLimits::default()
    };
    let config = EvalConfig::new(workspace.path()).with_limits(limits);
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    // Session 1 starts first (older `last_used_epoch`) and holds persistent state.
    let session_one = manager
        .execute(
            EvalRequest::new(
                SessionId::new(1),
                BranchId::initial(),
                EvalLanguage::Python,
                "preserved = 777\npreserved",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!session_one.is_error(), "{session_one:?}");
    let session_one_kernel_id = session_one.kernel_id;

    // Session 2 starts second (newer `last_used_epoch`), then times out so its kernel dies.
    let session_two_timeout = manager
        .execute(
            EvalRequest::new(
                SessionId::new(2),
                BranchId::initial(),
                EvalLanguage::Python,
                "import time\ntime.sleep(30)",
            )
            .with_timeout_ms(200),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(session_two_timeout.timed_out());

    // Session 3 enters; dead slot from session 2 must be reclaimed instead of evicting session 1!
    let session_three = manager
        .execute(
            EvalRequest::new(
                SessionId::new(3),
                BranchId::initial(),
                EvalLanguage::Python,
                "3",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!session_three.is_error(), "{session_three:?}");

    assert!(manager.has_live_kernel(SessionId::new(1), BranchId::initial(), EvalLanguage::Python));
    let session_one_check = manager
        .execute(
            EvalRequest::new(
                SessionId::new(1),
                BranchId::initial(),
                EvalLanguage::Python,
                "preserved",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!session_one_check.is_error(), "{session_one_check:?}");
    assert_eq!(session_one_check.kernel_id, session_one_kernel_id);
    assert_eq!(session_one_check.result, Some(json!(777)));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_reset_restores_stdout_and_stderr_capture_after_stream_reassignment() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    // First cell reassigns both `sys.stdout` and `sys.stderr` to private StringIO buffers.
    let detached = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import io, sys\nsys.stdout = io.StringIO()\nsys.stderr = io.StringIO()\nprint('hidden-stdout')\nsys.stderr.write('hidden-stderr\\n')\n'detached'",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!detached.is_error(), "{detached:?}");
    assert_eq!(detached.stdout, "");
    assert_eq!(detached.stderr, "");
    assert_eq!(detached.result, Some(json!("detached")));

    // Reset cell with `reset: true` spawns a fresh confined kernel process with clean streams.
    let restored = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import sys\nprint('stdout-restored')\nsys.stderr.write('stderr-restored\\n')\n'restored'",
            )
            .with_reset(true),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!restored.is_error(), "{restored:?}");
    assert!(restored.restarted);
    assert_ne!(restored.kernel_id, detached.kernel_id);
    assert_eq!(restored.execution_count, 1);
    assert_eq!(restored.stdout, "stdout-restored\n");
    assert_eq!(restored.stderr, "stderr-restored\n");
    assert_eq!(restored.result, Some(json!("restored")));

    // Subsequent cell continues capturing stdout and stderr cleanly on the fresh kernel.
    let follow_up = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                "import sys\nprint('still-captured')\nsys.stderr.write('still-err\\n')\n'ok'",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!follow_up.is_error(), "{follow_up:?}");
    assert_eq!(follow_up.kernel_id, restored.kernel_id);
    assert_eq!(follow_up.stdout, "still-captured\n");
    assert_eq!(follow_up.stderr, "still-err\n");
    assert_eq!(follow_up.result, Some(json!("ok")));

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_oms_truncate_clamps_zero_and_negative_caps_to_one_byte() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::Python,
                r#"{"zero": oms_truncate("abcdef", 0), "neg": oms_truncate("abcdef", -10), "emoji_zero": oms_truncate("🚀", 0), "exact": oms_truncate("ab🚀", 4)}"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error(), "{outcome:?}");
    assert_eq!(
        outcome.result,
        Some(json!({
            "zero": "a",
            "neg": "a",
            "emoji_zero": "",
            "exact": "ab",
        }))
    );

    manager.shutdown_all().await;
}

#[tokio::test]
async fn javascript_kernel_oms_truncate_clamps_zero_and_negative_caps_to_one_byte() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !javascript_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::initial(),
                BranchId::initial(),
                EvalLanguage::JavaScript,
                r#"({
                    zero: oms_truncate("abcdef", 0),
                    neg: oms_truncate("abcdef", -10),
                    frac: oms_truncate("abcdef", 0.5),
                    emoji_zero: oms_truncate("🚀", 0),
                    exact: oms_truncate("ab🚀", 4),
                    nan_default: oms_truncate("abcdef", Number.NaN),
                    inf_default: oms_truncate("abcdef", Infinity),
                    omitted_default: oms_truncate("abcdef")
                })"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error(), "{outcome:?}");
    assert_eq!(
        outcome.result,
        Some(json!({
            "zero": "a",
            "neg": "a",
            "frac": "a",
            "emoji_zero": "",
            "exact": "ab",
            "nan_default": "abcdef",
            "inf_default": "abcdef",
            "omitted_default": "abcdef",
        }))
    );

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_reset_spawns_fresh_confined_process_with_new_pid() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let manager = EvalKernelManager::new(config).unwrap();

    let first = manager
        .execute(
            EvalRequest::new(
                SessionId::new(71),
                BranchId::initial(),
                EvalLanguage::Python,
                "tainted_marker = 'before-reset'\ntainted_marker",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!first.is_error(), "{first:?}");
    let old_pid = manager
        .kernel_pid(
            SessionId::new(71),
            BranchId::initial(),
            EvalLanguage::Python,
        )
        .expect("live python kernel must expose an OS PID");

    let after_reset = manager
        .execute(
            EvalRequest::new(
                SessionId::new(71),
                BranchId::initial(),
                EvalLanguage::Python,
                "'tainted_marker' in globals()",
            )
            .with_reset(true),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!after_reset.is_error(), "{after_reset:?}");
    assert!(after_reset.restarted);
    assert_eq!(after_reset.execution_count, 1);
    assert_eq!(after_reset.result, Some(json!(false)));
    assert_ne!(after_reset.kernel_id, first.kernel_id);

    let new_pid = manager
        .kernel_pid(
            SessionId::new(71),
            BranchId::initial(),
            EvalLanguage::Python,
        )
        .expect("respawned python kernel must expose a fresh OS PID");
    assert_ne!(
        new_pid, old_pid,
        "reset: true must spawn a fresh confined subprocess instead of reusing PID {old_pid}"
    );

    let mut old_exited = false;
    for _ in 0..20 {
        if !oms_confinement::process_is_running(old_pid) {
            old_exited = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        old_exited,
        "previous confined Python kernel PID {old_pid} was not terminated on reset"
    );

    manager.shutdown_all().await;
}

#[tokio::test]
async fn python_kernel_oversized_result_drops_structured_json_and_marks_truncated() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !python_confined_available(&config) {
        return;
    }
    let tool = EvalTool::new(config).unwrap();

    let args = json!({
        "language": "python",
        "code": "['a' * 512 for _ in range(16)]",
        "max_output_bytes": 256
    });
    let caps = tool.invocation_capabilities(&args).unwrap();
    let output = tool
        .execute(
            ToolInvocation {
                logical_call_id: LogicalCallId::new(410),
                tool_id: EVAL_TOOL_ID.to_owned(),
                arguments_json: args,
                session_id: SessionId::new(72),
                branch_id: BranchId::initial(),
                turn_id: TurnId::initial(),
                binding: None,
                granted_capabilities: caps,
            },
            ToolExecutionContext {
                host_caps: Arc::new(DenyAllHostCapProxy::new("test")),
                progress: ProgressReporter::noop(LogicalCallId::new(410)),
                cancel: CancelSignal::never(),
                earlier_settled: EarlierSettled::default(),
            },
        )
        .await
        .unwrap();
    assert!(!output.is_error, "{output:?}");
    assert!(
        output.details_json["result"].is_null(),
        "oversized Python result must be omitted from details_json: {:?}",
        output.details_json
    );
    assert_eq!(output.details_json["truncated"], json!(true));
    let repr = output.details_json["result_repr"]
        .as_str()
        .expect("oversized Python result should retain bounded result_repr");
    assert!(
        repr.len() <= 256,
        "result_repr exceeded cap: {}",
        repr.len()
    );

    tool.manager().shutdown_all().await;
}

#[tokio::test]
async fn javascript_kernel_survives_unhandled_promise_rejection_and_preserves_state() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());
    if !javascript_confined_available(&config) {
        return;
    }

    let manager = EvalKernelManager::new(config).unwrap();
    let seed = manager
        .execute(
            EvalRequest::new(
                SessionId::new(73),
                BranchId::initial(),
                EvalLanguage::JavaScript,
                "var preserved = 41; preserved",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!seed.is_error(), "{seed:?}");
    assert_eq!(seed.result, Some(json!(41)));

    // Trigger an unhandled Promise rejection; the persistent JS kernel must stay alive.
    let rejected = manager
        .execute(
            EvalRequest::new(
                SessionId::new(73),
                BranchId::initial(),
                EvalLanguage::JavaScript,
                "Promise.reject('boom'); preserved + 1",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!rejected.is_error(), "{rejected:?}");
    assert_eq!(rejected.kernel_id, seed.kernel_id);
    assert_eq!(rejected.result, Some(json!(42)));
    assert!(
        rejected.stderr.contains("UnhandledPromiseRejection") && rejected.stderr.contains("boom"),
        "expected bounded unhandled rejection notice in stderr, got: {:?}",
        rejected.stderr
    );

    // Async IIFE throwing an Error also must not crash the persistent kernel.
    let async_throw = manager
        .execute(
            EvalRequest::new(
                SessionId::new(73),
                BranchId::initial(),
                EvalLanguage::JavaScript,
                "(async () => { throw new Error('async-boom'); })(); preserved + 2",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!async_throw.is_error(), "{async_throw:?}");
    assert_eq!(async_throw.kernel_id, seed.kernel_id);
    assert_eq!(async_throw.result, Some(json!(43)));

    // Subsequent cell still runs on the exact same kernel with preserved state!
    let follow_up = manager
        .execute(
            EvalRequest::new(
                SessionId::new(73),
                BranchId::initial(),
                EvalLanguage::JavaScript,
                "preserved",
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!follow_up.is_error(), "{follow_up:?}");
    assert_eq!(follow_up.kernel_id, seed.kernel_id);
    assert_eq!(follow_up.result, Some(json!(41)));

    manager.shutdown_all().await;
}

#[cfg(unix)]
#[tokio::test]
async fn unix_kernel_pins_openssl_conf_to_dev_null_while_blocking_etc_ssl_under_confinement() {
    let workspace = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path()).with_extra_env(vec![(
        "OPENSSL_CONF".to_owned(),
        "/etc/ssl/openssl.cnf".to_owned(),
    )]);
    if !python_confined_available(&config) {
        return;
    }
    let host_has_etc_openssl_cnf = std::path::Path::new("/etc/ssl/openssl.cnf").exists();
    let manager = EvalKernelManager::new(config).unwrap();

    let outcome = manager
        .execute(
            EvalRequest::new(
                SessionId::new(74),
                BranchId::initial(),
                EvalLanguage::Python,
                r#"
import os
conf_val = os.environ.get("OPENSSL_CONF")
with open("/dev/null", "rb") as fh:
    dev_null_empty = (fh.read() == b"")
try:
    open("/etc/ssl/openssl.cnf", "rb").close()
    etc_ssl_status = "opened"
except PermissionError:
    etc_ssl_status = "permission_denied"
except FileNotFoundError:
    etc_ssl_status = "not_found"
{"openssl_conf": conf_val, "dev_null_empty": dev_null_empty, "etc_ssl_status": etc_ssl_status}
"#,
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert!(!outcome.is_error(), "{outcome:?}");
    assert!(
        outcome
            .scrubbed_env_keys
            .iter()
            .any(|key| key == "OPENSSL_CONF"),
        "caller OPENSSL_CONF override must be recorded in scrubbed_env_keys: {:?}",
        outcome.scrubbed_env_keys
    );
    let result = outcome.result.expect("json result");
    assert_eq!(result["openssl_conf"], json!("/dev/null"));
    assert_eq!(result["dev_null_empty"], json!(true));
    if host_has_etc_openssl_cnf {
        assert_eq!(
            result["etc_ssl_status"],
            json!("permission_denied"),
            "OS confinement must still deny /etc/ssl/openssl.cnf while OPENSSL_CONF=/dev/null succeeds"
        );
    } else {
        assert_ne!(result["etc_ssl_status"], json!("opened"));
    }

    manager.shutdown_all().await;
}

#[tokio::test]
async fn eval_tool_blocks_empty_grants_for_live_python_and_javascript_in_readonly_and_readwrite_modes()
 {
    let ctx = |call_id| ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("test")),
        progress: ProgressReporter::noop(LogicalCallId::new(call_id)),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    };

    let py_workspace = tempfile::tempdir().unwrap();
    let py_outside = tempfile::tempdir().unwrap();
    let py_outside_secret = py_outside.path().join("outside-secret.txt");
    fs::write(&py_outside_secret, "DO_NOT_LEAK").unwrap();
    fs::write(py_workspace.path().join("seed.txt"), "hello-py").unwrap();

    if python_confined_available(&EvalConfig::new(py_workspace.path())) {
        let py_readonly_tool = EvalTool::new(EvalConfig::new(py_workspace.path())).unwrap();
        let py_readonly_denied = py_readonly_tool
            .execute(
                ToolInvocation {
                    logical_call_id: LogicalCallId::new(601),
                    tool_id: EVAL_TOOL_ID.to_owned(),
                    arguments_json: json!({
                        "language": "python",
                        "code": "oms_read('seed.txt')"
                    }),
                    session_id: SessionId::new(80),
                    branch_id: BranchId::initial(),
                    turn_id: TurnId::initial(),
                    binding: None,
                    granted_capabilities: Vec::new(),
                },
                ctx(601),
            )
            .await;
        assert!(
            matches!(py_readonly_denied, Err(SdkError::CapabilityDenied(_))),
            "readonly Python with empty grants must fail closed, got {py_readonly_denied:?}"
        );
        assert_eq!(py_readonly_tool.manager().active_kernel_count(), 0);

        let py_writable_tool = EvalTool::new(
            EvalConfig::new(py_workspace.path())
                .with_workspace_access(WorkspaceAccessMode::ReadWrite),
        )
        .unwrap();
        let py_writable_denied = py_writable_tool
            .execute(
                ToolInvocation {
                    logical_call_id: LogicalCallId::new(602),
                    tool_id: EVAL_TOOL_ID.to_owned(),
                    arguments_json: json!({
                        "language": "python",
                        "code": "open('denied_py.txt', 'w').write('should-not-exist')"
                    }),
                    session_id: SessionId::new(81),
                    branch_id: BranchId::initial(),
                    turn_id: TurnId::initial(),
                    binding: None,
                    granted_capabilities: Vec::new(),
                },
                ctx(602),
            )
            .await;
        assert!(
            matches!(py_writable_denied, Err(SdkError::CapabilityDenied(_))),
            "read-write Python with empty grants must fail closed, got {py_writable_denied:?}"
        );
        assert_eq!(py_writable_tool.manager().active_kernel_count(), 0);
        assert!(!py_workspace.path().join("denied_py.txt").exists());

        // With explicit grants from `invocation_capabilities`, ReadWrite Python can write inside
        // the workspace while OS confinement still blocks reading outside the workspace.
        let outside_json = serde_json::to_string(&py_outside_secret.to_string_lossy()).unwrap();
        let py_writable_args = json!({
            "language": "python",
            "code": format!(
                "open('allowed_py.txt', 'w').write('ok')\ntry:\n    open({outside_json}, 'r').read()\n    outside = 'leaked'\nexcept Exception as exc:\n    outside = type(exc).__name__\n{{'written': oms_read('allowed_py.txt'), 'outside': outside}}"
            )
        });
        let py_writable_caps = py_writable_tool
            .invocation_capabilities(&py_writable_args)
            .unwrap();
        let py_writable_ok = py_writable_tool
            .execute(
                ToolInvocation {
                    logical_call_id: LogicalCallId::new(603),
                    tool_id: EVAL_TOOL_ID.to_owned(),
                    arguments_json: py_writable_args,
                    session_id: SessionId::new(81),
                    branch_id: BranchId::initial(),
                    turn_id: TurnId::initial(),
                    binding: None,
                    granted_capabilities: py_writable_caps,
                },
                ctx(603),
            )
            .await
            .unwrap();
        assert!(!py_writable_ok.is_error, "{py_writable_ok:?}");
        assert_eq!(
            py_writable_ok.details_json["result"],
            json!({"written": "ok", "outside": "PermissionError"})
        );
        assert_eq!(
            fs::read_to_string(py_workspace.path().join("allowed_py.txt")).unwrap(),
            "ok"
        );
        py_writable_tool.manager().shutdown_all().await;
    }

    let js_workspace = tempfile::tempdir().unwrap();
    fs::write(js_workspace.path().join("seed.json"), r#"{"v":7}"#).unwrap();

    if javascript_confined_available(&EvalConfig::new(js_workspace.path())) {
        let js_readonly_tool = EvalTool::new(EvalConfig::new(js_workspace.path())).unwrap();
        let js_readonly_denied = js_readonly_tool
            .execute(
                ToolInvocation {
                    logical_call_id: LogicalCallId::new(611),
                    tool_id: EVAL_TOOL_ID.to_owned(),
                    arguments_json: json!({
                        "language": "javascript",
                        "code": "oms_json('seed.json').v"
                    }),
                    session_id: SessionId::new(82),
                    branch_id: BranchId::initial(),
                    turn_id: TurnId::initial(),
                    binding: None,
                    granted_capabilities: Vec::new(),
                },
                ctx(611),
            )
            .await;
        assert!(
            matches!(js_readonly_denied, Err(SdkError::CapabilityDenied(_))),
            "readonly JavaScript with empty grants must fail closed, got {js_readonly_denied:?}"
        );
        assert_eq!(js_readonly_tool.manager().active_kernel_count(), 0);

        let js_writable_tool = EvalTool::new(
            EvalConfig::new(js_workspace.path())
                .with_workspace_access(WorkspaceAccessMode::ReadWrite),
        )
        .unwrap();
        let js_writable_denied = js_writable_tool
            .execute(
                ToolInvocation {
                    logical_call_id: LogicalCallId::new(612),
                    tool_id: EVAL_TOOL_ID.to_owned(),
                    arguments_json: json!({
                        "language": "javascript",
                        "code": "oms_json('seed.json').v + 1"
                    }),
                    session_id: SessionId::new(83),
                    branch_id: BranchId::initial(),
                    turn_id: TurnId::initial(),
                    binding: None,
                    granted_capabilities: Vec::new(),
                },
                ctx(612),
            )
            .await;
        assert!(
            matches!(js_writable_denied, Err(SdkError::CapabilityDenied(_))),
            "read-write JavaScript with empty grants must fail closed, got {js_writable_denied:?}"
        );
        assert_eq!(js_writable_tool.manager().active_kernel_count(), 0);

        let js_writable_args = json!({
            "language": "javascript",
            "code": "oms_json('seed.json').v + 35"
        });
        let js_writable_caps = js_writable_tool
            .invocation_capabilities(&js_writable_args)
            .unwrap();
        let js_writable_ok = js_writable_tool
            .execute(
                ToolInvocation {
                    logical_call_id: LogicalCallId::new(613),
                    tool_id: EVAL_TOOL_ID.to_owned(),
                    arguments_json: js_writable_args,
                    session_id: SessionId::new(83),
                    branch_id: BranchId::initial(),
                    turn_id: TurnId::initial(),
                    binding: None,
                    granted_capabilities: js_writable_caps,
                },
                ctx(613),
            )
            .await
            .unwrap();
        assert!(!js_writable_ok.is_error, "{js_writable_ok:?}");
        assert_eq!(js_writable_ok.details_json["result"], json!(42));
        js_writable_tool.manager().shutdown_all().await;
    }
}
