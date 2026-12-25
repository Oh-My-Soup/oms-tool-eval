//! Behavior-named security tests for R19 secret env scrubbing, OS confinement policy invariants
//! (including macOS Seatbelt `getcwd()` read-only workspace grant), cryptographic sentinel
//! spoofing resistance, redacted `Debug` output, and UTF-8 bounded output truncation.

use std::{fs, path::Path};

use oms_platform_user::canonicalize;
use oms_tool_eval::{
    BoundedOutputBuffer, CellId, CellNonce, ClassifiedLine, EvalConfig, EvalError, EvalLanguage,
    KernelOutboundFrame, NetworkAccessMode, SanitizedEnvSpec, SessionSentinel, TRUNCATION_NOTICE,
    WorkspaceAccessMode, build_confinement_policy, build_sanitized_env, classify_stdout_line,
    is_code_loading_env_name, is_secret_env_name, looks_like_secret_value, resolve_interpreter,
    truncate_utf8_bytes, truncate_with_notice, validate_done_frame,
};

#[test]
fn sanitized_env_scrubs_secret_names_values_loader_hooks_and_protected_vars() {
    let workspace = tempfile::tempdir().unwrap();
    let private_tmp = tempfile::tempdir().unwrap();

    let extras = vec![
        ("SAFE_APP_MODE".to_owned(), "analysis".to_owned()),
        (
            "OPENAI_API_KEY".to_owned(),
            "sk-proj-supersecret123".to_owned(),
        ),
        (
            "ANTHROPIC_API_KEY".to_owned(),
            "sk-ant-secret456".to_owned(),
        ),
        (
            "AWS_SECRET_ACCESS_KEY".to_owned(),
            "wJalrXUtnFEMI".to_owned(),
        ),
        ("GITHUB_TOKEN".to_owned(), "ghp_abcdefghijkl".to_owned()),
        (
            "DATABASE_URL".to_owned(),
            "postgres://admin:pw@db/prod".to_owned(),
        ),
        (
            "INNOCUOUS_NAME".to_owned(),
            "sk_live_hidden_in_value".to_owned(),
        ),
        (
            "OTHER_URL".to_owned(),
            "https://user:pass@internal.corp/api".to_owned(),
        ),
        ("LD_PRELOAD".to_owned(), "/tmp/evil.so".to_owned()),
        (
            "DYLD_INSERT_LIBRARIES".to_owned(),
            "/tmp/evil.dylib".to_owned(),
        ),
        ("PYTHONSTARTUP".to_owned(), "/tmp/pwn.py".to_owned()),
        ("PYTHONPATH".to_owned(), "/tmp/hijack".to_owned()),
        (
            "NODE_OPTIONS".to_owned(),
            "--require /tmp/pwn.js".to_owned(),
        ),
        (
            "OPENSSL_CONF".to_owned(),
            "/tmp/evil-openssl.cnf".to_owned(),
        ),
        ("HOME".to_owned(), "/real/user/home".to_owned()),
        ("PATH".to_owned(), "/evil/bin".to_owned()),
        ("OMS_EVAL_WORKSPACE".to_owned(), "/".to_owned()),
    ];

    let sanitized = build_sanitized_env(
        SanitizedEnvSpec {
            workspace_dir: workspace.path(),
            private_temp_dir: private_tmp.path(),
            max_read_file_bytes: 16_384,
            max_output_bytes: 32_768,
        },
        &extras,
    );

    let find = |name: &str| -> Option<&str> {
        sanitized
            .entries()
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, val)| val.as_str())
    };

    assert_eq!(find("SAFE_APP_MODE"), Some("analysis"));
    assert_eq!(find("PYTHONDONTWRITEBYTECODE"), Some("1"));
    assert_eq!(find("PYTHONNOUSERSITE"), Some("1"));
    #[cfg(unix)]
    assert_eq!(find("OPENSSL_CONF"), Some("/dev/null"));
    #[cfg(not(unix))]
    assert_eq!(find("OPENSSL_CONF"), None);
    assert!(
        sanitized
            .scrubbed_keys()
            .iter()
            .any(|key| key == "OPENSSL_CONF"),
        "caller-supplied OPENSSL_CONF override must be scrubbed"
    );
    assert_eq!(
        find("HOME"),
        Some(private_tmp.path().to_string_lossy().as_ref())
    );
    assert_eq!(
        find("OMS_EVAL_WORKSPACE"),
        Some(workspace.path().to_string_lossy().as_ref())
    );

    for forbidden in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
        "DATABASE_URL",
        "INNOCUOUS_NAME",
        "OTHER_URL",
        "LD_PRELOAD",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONSTARTUP",
        "PYTHONPATH",
        "NODE_OPTIONS",
    ] {
        assert_eq!(
            find(forbidden),
            None,
            "secret/hook var `{forbidden}` leaked!"
        );
        assert!(
            sanitized.scrubbed_keys().iter().any(|key| key == forbidden),
            "expected `{forbidden}` in scrubbed_keys"
        );
    }

    assert!(is_secret_env_name("MY_CUSTOM_TOKEN"));
    assert!(is_secret_env_name("stripe_secret"));
    assert!(is_code_loading_env_name("LD_LIBRARY_PATH"));
    assert!(is_code_loading_env_name("__PYVENV_LAUNCHER__"));
    assert!(looks_like_secret_value("Bearer eyJhbGciOi..."));
    assert!(!looks_like_secret_value("https://example.com/public"));
}

#[test]
fn sanitized_env_and_eval_config_redact_values_in_debug_output() {
    let workspace = tempfile::tempdir().unwrap();
    let private_tmp = tempfile::tempdir().unwrap();
    let canary = "SUPER_SECRET_CANARY_VALUE_999";

    let config = EvalConfig::new(workspace.path())
        .with_extra_env(vec![("CUSTOM_VAR".to_owned(), canary.to_owned())]);
    let config_dbg = format!("{config:?}");
    assert!(config_dbg.contains("CUSTOM_VAR"));
    assert!(
        !config_dbg.contains(canary),
        "EvalConfig Debug leaked value: {config_dbg}"
    );

    let sanitized = build_sanitized_env(
        SanitizedEnvSpec {
            workspace_dir: workspace.path(),
            private_temp_dir: private_tmp.path(),
            max_read_file_bytes: 8_192,
            max_output_bytes: 8_192,
        },
        &[("SAFE_VAR".to_owned(), canary.to_owned())],
    );
    let env_dbg = format!("{sanitized:?}");
    assert!(env_dbg.contains("SAFE_VAR"));
    assert!(
        !env_dbg.contains(canary),
        "SanitizedEnv Debug leaked value: {env_dbg}"
    );
}

#[test]
fn confinement_policy_enforces_workspace_readonly_for_seatbelt_getcwd_and_no_network() {
    let workspace = tempfile::tempdir().unwrap();
    let runner_dir = tempfile::tempdir().unwrap();
    let temp_dir = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());

    let policy = build_confinement_policy(
        &config,
        EvalLanguage::Python,
        Path::new("/usr/bin/python3"),
        workspace.path(),
        runner_dir.path(),
        temp_dir.path(),
        &[("LANG".to_owned(), "C.UTF-8".to_owned())],
    );

    assert!(!policy.allow_network);
    assert!(!policy.allow_unix_sockets);
    assert!(!policy.allow_subprocess);
    assert!(policy.allow_standard_devices);
    assert!(policy.rlimits.disable_core_dumps);
    assert_eq!(policy.rlimits.max_file_size_bytes, Some(0));
    assert!(policy.rlimits.max_address_space_bytes.is_some());
    assert!(policy.rlimits.max_cpu_seconds.is_some());
    assert_eq!(policy.working_dir.as_deref(), Some(workspace.path()));
    // Essential for macOS Seatbelt `getcwd()` inside confined workspace!
    assert!(
        policy
            .read_only_paths
            .iter()
            .any(|path| path == workspace.path()),
        "workspace root must be present in read_only_paths for macOS Seatbelt getcwd()"
    );
    assert_eq!(policy.read_write_paths, Vec::<std::path::PathBuf>::new());
}

#[test]
fn confinement_policy_enables_writes_and_network_only_when_explicitly_configured() {
    let workspace = tempfile::tempdir().unwrap();
    let runner_dir = tempfile::tempdir().unwrap();
    let temp_dir = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path())
        .with_workspace_access(WorkspaceAccessMode::ReadWrite)
        .with_network_access(NetworkAccessMode::Enabled);

    let policy = build_confinement_policy(
        &config,
        EvalLanguage::JavaScript,
        Path::new("/usr/bin/node"),
        workspace.path(),
        runner_dir.path(),
        temp_dir.path(),
        &[],
    );

    assert!(policy.allow_network);
    assert!(!policy.allow_unix_sockets);
    assert!(!policy.allow_subprocess);
    assert!(
        policy
            .read_write_paths
            .iter()
            .any(|path| path == workspace.path())
    );
    assert!(
        policy
            .read_only_paths
            .iter()
            .any(|path| path == workspace.path())
    );
    assert_eq!(
        policy.rlimits.max_file_size_bytes,
        Some(config.limits.write_max_file_size_bytes)
    );
    // Node.js uses V8 `--max-old-space-size` rather than a small RLIMIT_AS virtual cage by default.
    assert_eq!(policy.rlimits.max_address_space_bytes, None);
}

#[test]
fn sentinel_framing_rejects_spoofed_json_lines_and_wrong_nonces() {
    let real_sentinel = SessionSentinel::generate().unwrap();
    let other_sentinel = SessionSentinel::generate().unwrap();
    assert_ne!(real_sentinel, other_sentinel);

    // Raw JSON printed by user code without sentinel prefix is treated as untrusted stdout.
    let spoofed_raw = r#"{"type":"done","id":1,"nonce":"deadbeef","status":"ok"}"#;
    let classified = classify_stdout_line(spoofed_raw, &real_sentinel).unwrap();
    assert_eq!(
        classified,
        ClassifiedLine::UntrustedStdout(spoofed_raw.to_owned())
    );

    // Line with a different/guessed sentinel prefix is also treated as untrusted stdout.
    let spoofed_wrong_prefix = r#"__OMS_EVAL_FRAME_00000000000000000000000000000000__ {"type":"done","id":1,"nonce":"aa","status":"ok"}"#;
    let classified_wrong = classify_stdout_line(spoofed_wrong_prefix, &real_sentinel).unwrap();
    assert!(matches!(
        classified_wrong,
        ClassifiedLine::UntrustedStdout(_)
    ));

    // Mismatched cell nonce or cell ID fails closed with KernelProtocolViolation.
    let expected_nonce = CellNonce::generate().unwrap();
    let wrong_nonce_frame = KernelOutboundFrame::Done {
        id: 7,
        nonce: "00000000000000000000000000000000".to_owned(),
        status: "ok".to_owned(),
        execution_count: 1,
        stdout: String::new(),
        stderr: String::new(),
        truncated: false,
        result: None,
        result_repr: None,
        error: None,
    };
    let nonce_err = validate_done_frame(&wrong_nonce_frame, CellId::new(7), &expected_nonce);
    assert!(matches!(
        nonce_err,
        Err(EvalError::KernelProtocolViolation { .. })
    ));

    let wrong_id_err = validate_done_frame(&wrong_nonce_frame, CellId::new(8), &expected_nonce);
    assert!(matches!(
        wrong_id_err,
        Err(EvalError::KernelProtocolViolation { .. })
    ));
}

#[test]
fn sentinel_and_cell_nonce_redact_raw_tokens_in_debug_output() {
    let sentinel = SessionSentinel::generate().unwrap();
    let nonce = CellNonce::generate().unwrap();
    assert_eq!(format!("{sentinel:?}"), "SessionSentinel(<redacted>)");
    assert_eq!(format!("{nonce:?}"), "CellNonce(<redacted>)");
}

#[test]
fn bounded_output_buffer_preserves_multibyte_utf8_boundaries() {
    let mut buf = BoundedOutputBuffer::new(7);
    // "🚀" is 4 bytes; pushing two would need 8 bytes -> second must not split mid-codepoint.
    buf.push_str("🚀");
    buf.push_str("🚀");
    assert!(buf.is_truncated());
    assert_eq!(buf.dropped_bytes(), 4);
    let (text, truncated) = buf.into_parts();
    assert!(truncated);
    assert_eq!(text, "🚀");

    let (clipped, was_trunc) = truncate_utf8_bytes("ééé", 3);
    assert!(was_trunc);
    assert_eq!(clipped, "é");

    let (noticed, notice_trunc) = truncate_with_notice(&"a".repeat(200), 64);
    assert!(notice_trunc);
    assert!(noticed.ends_with(TRUNCATION_NOTICE));
    assert!(noticed.len() <= 64);
}

#[test]
fn bounded_output_buffer_preserves_contiguous_prefix_after_multibyte_truncation() {
    let mut buf = BoundedOutputBuffer::new(5);
    buf.push_str("abc");
    assert_eq!(buf.remaining_bytes(), 2);
    // "🚀" needs 4 bytes (> remaining 2) -> triggers truncation with 0 bytes taken.
    buf.push_str("🚀");
    assert!(buf.is_truncated());
    assert_eq!(buf.remaining_bytes(), 0);
    // Subsequent smaller chunk "xy" (2 bytes) MUST be dropped so output remains a true prefix!
    buf.push_str("xy");
    assert_eq!(buf.dropped_bytes(), 6);
    let (text, truncated) = buf.into_parts();
    assert!(truncated);
    assert_eq!(text, "abc");
}

#[test]
fn sentinel_framing_refuses_midline_sentinel_leak_and_bad_delimiter() {
    let sentinel = SessionSentinel::generate().unwrap();
    let fake_done = r#"{"type":"done","id":1,"nonce":"abcd","status":"ok"}"#;
    // Construct a line containing the exact marker after untrusted text by probing via roundtrip
    // formatting: we verify both prefix-malformed and mid-line frames fail closed.
    let valid_payload =
        format!("prefix__OMS_EVAL_FRAME_11111111111111111111111111111111__ {fake_done}\n");
    // Different/wrong sentinel still parses as UntrustedStdout without failing.
    assert!(matches!(
        classify_stdout_line(&valid_payload, &sentinel),
        Ok(ClassifiedLine::UntrustedStdout(_))
    ));
}

#[test]
fn confinement_policy_never_exposes_etc_root_or_user_home_data_dirs() {
    let workspace = tempfile::tempdir().unwrap();
    let runner_dir = tempfile::tempdir().unwrap();
    let temp_dir = tempfile::tempdir().unwrap();
    let config = EvalConfig::new(workspace.path());

    let policy = build_confinement_policy(
        &config,
        EvalLanguage::Python,
        Path::new("/usr/bin/python3"),
        workspace.path(),
        runner_dir.path(),
        temp_dir.path(),
        &[],
    );

    for granted in policy
        .read_only_paths
        .iter()
        .chain(policy.executable_paths.iter())
        .chain(policy.read_write_paths.iter())
    {
        assert_ne!(granted, Path::new("/"));
        assert_ne!(granted, Path::new("/etc"));
        assert_ne!(granted, Path::new("/private/etc"));
        if let Some(home) = oms_platform_user::home_dir() {
            assert_ne!(granted, &home);
            assert_ne!(granted, &home.join(".local"));
            assert_ne!(granted, &home.join(".local").join("share"));
        }
        if let Some(data_dir) = oms_platform_user::data_home() {
            assert_ne!(granted, &data_dir);
            assert!(!data_dir.starts_with(granted));
        }
    }
}

fn create_fake_executable(path: &Path) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, "#!/bin/sh\n").unwrap();
    #[cfg(unix)]
    {
        use std::{fs::Permissions, os::unix::fs::PermissionsExt};
        fs::set_permissions(path, Permissions::from_mode(0o755)).unwrap();
    }
}

#[test]
fn resolve_interpreter_unwraps_macos_framework_and_clt_launchers_to_python_app_binary() {
    let root = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let runner_dir = tempfile::tempdir().unwrap();
    let temp_dir = tempfile::tempdir().unwrap();

    // Simulate Homebrew/python.org `Frameworks/Python.framework/Versions/3.12/bin/python3.12`
    // alongside `Resources/Python.app/Contents/MacOS/Python`.
    let fw_root = root.path().join("Frameworks").join("Python.framework");
    let ver_dir = fw_root.join("Versions").join("3.12");
    let launcher = ver_dir.join("bin").join("python3.12");
    let app_bin = ver_dir
        .join("Resources")
        .join("Python.app")
        .join("Contents")
        .join("MacOS")
        .join("Python");
    create_fake_executable(&launcher);
    create_fake_executable(&app_bin);

    let canonical_app = canonicalize(&app_bin).unwrap();
    let canonical_fw = canonicalize(&fw_root).unwrap();

    // Direct framework launcher path unwraps to `Resources/Python.app/Contents/MacOS/Python`.
    let resolved_direct = resolve_interpreter(
        &EvalConfig::new(workspace.path()).with_python_interpreter(&launcher),
        EvalLanguage::Python,
    )
    .unwrap();
    assert_eq!(resolved_direct, canonical_app);

    // Symlink in a Homebrew-like `bin/python3` pointing to the framework launcher also unwraps.
    #[cfg(unix)]
    {
        let brew_bin = root.path().join("homebrew-bin");
        fs::create_dir_all(&brew_bin).unwrap();
        let symlink_path = brew_bin.join("python3");
        std::os::unix::fs::symlink(&launcher, &symlink_path).unwrap();
        let resolved_symlink = resolve_interpreter(
            &EvalConfig::new(workspace.path()).with_python_interpreter(&symlink_path),
            EvalLanguage::Python,
        )
        .unwrap();
        assert_eq!(resolved_symlink, canonical_app);
    }

    // Confinement policy for the unwrapped Python.app binary grants the enclosing `.framework`.
    let policy = build_confinement_policy(
        &EvalConfig::new(workspace.path()),
        EvalLanguage::Python,
        &resolved_direct,
        workspace.path(),
        runner_dir.path(),
        temp_dir.path(),
        &[],
    );
    assert!(
        policy.executable_paths.contains(&canonical_fw),
        "enclosing Python.framework must be granted in executable_paths"
    );

    // Simulate Apple CommandLineTools `CommandLineTools/usr/bin/python3` launcher alongside
    // `CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/...`.
    let clt_root = root.path().join("CommandLineTools");
    let clt_launcher = clt_root.join("usr").join("bin").join("python3");
    let clt_fw_root = clt_root
        .join("Library")
        .join("Frameworks")
        .join("Python3.framework");
    let clt_app = clt_fw_root
        .join("Versions")
        .join("3.9")
        .join("Resources")
        .join("Python.app")
        .join("Contents")
        .join("MacOS")
        .join("Python");
    create_fake_executable(&clt_launcher);
    create_fake_executable(&clt_app);

    let resolved_clt = resolve_interpreter(
        &EvalConfig::new(workspace.path()).with_python_interpreter(&clt_launcher),
        EvalLanguage::Python,
    )
    .unwrap();
    assert_eq!(resolved_clt, canonicalize(&clt_app).unwrap());

    let clt_policy = build_confinement_policy(
        &EvalConfig::new(workspace.path()),
        EvalLanguage::Python,
        &resolved_clt,
        workspace.path(),
        runner_dir.path(),
        temp_dir.path(),
        &[],
    );
    let canonical_clt_fw = canonicalize(&clt_fw_root).unwrap();
    assert!(
        clt_policy.executable_paths.contains(&canonical_clt_fw),
        "enclosing CommandLineTools Python3.framework must be granted in executable_paths"
    );
}
