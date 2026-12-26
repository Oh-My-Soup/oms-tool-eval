# oms-tool-eval

Opt-in confined stateful Python/JavaScript `eval` kernels and pure-Rust sandboxed expression evaluator for [OMS](https://github.com/Oh-My-Soup/oms-next).

## Overview

`oms-tool-eval` exposes two primary APIs:

- **`EvalKernelManager`**: Manages persistent, per-`(SessionId, BranchId, EvalLanguage)` stateful evaluation kernels across calls, with explicit restart, shutdown, and fail-safe process-tree teardown on `Drop`.
- **`EvalTool`** (`oms_sdk::Tool`): Slot 3 tool named `eval` backed by `EvalKernelManager` with JSON schema validation, per-invocation capability derivation, conflict footprints, cooperative cancellation, and structured `ToolOutput` reporting.

### Supported Runtimes

1. **`expr` (Pure-Rust Sandboxed Expression Evaluator)**: Always available on every platform (Linux, macOS, Windows x64/ARM64) with zero host interpreter and zero subprocess spawning. Supports persistent session bindings (`let x = ...`), checked arithmetic, string/JSON/collection transforms, pipeline expressions (`|>`), `print(...)`, and workspace-confined `oms_read` / `oms_json` helpers backed by `oms-platform-fs-safe::ConfinedRoot`.
2. **`python` (`py` / `python` / `python3`)**: Persistent Python 3 subprocess kernel preserving global namespace across cells, with trailing-expression value capture, bounded stdout/stderr capture, and safe prelude helpers (`oms_read`, `oms_json`, `oms_truncate`, `oms_workspace`).
3. **`javascript` (`js` / `javascript` / `node`)**: Persistent Node.js `vm`-context subprocess kernel preserving context bindings across cells, with the same safe prelude helpers and bounded output capture.

## RFC-0001 Security Model

- **Zero `unsafe` (`#![forbid(unsafe_code)]`)**: Enforced at the crate root (`CS-15`, `CS-64`).
- **Fail-Closed OS Confinement (`oms-confinement`)**: Every external Python/JavaScript kernel subprocess MUST spawn through `oms_confinement::spawn_confined`:
  - Workspace-confined filesystem visibility (read-only by default; macOS Seatbelt explicitly grants `.with_read_only_path(...)` for `getcwd()` inside the workspace).
  - Network disabled by default (`allow_network = false`, `allow_unix_sockets = false`).
  - Subprocess spawning denied inside eval kernels (`allow_subprocess = false`).
  - Bounded kernel `rlimits` (`RLIMIT_CORE = 0`, `RLIMIT_NOFILE`, `RLIMIT_FSIZE`, `RLIMIT_CPU`, and `RLIMIT_AS` for Python) plus wall-clock cell timeouts that immediately kill the confined process tree on expiry.
  - Never silently downgrades to unconfined execution if OS confinement cannot be enforced (including on platforms whose confinement backend refuses direct path policies).
- **Secret Environment Scrubbing (`R19`, `CS-54`)**: Kernels start from an empty allowlist-only environment (never inheriting host `std::env::vars()`), strip secret/credential/token/key/password/cloud variables and dynamic-loader/interpreter-preload hooks (`LD_*`, `DYLD_*`, `PYTHONSTARTUP`, `PYTHONPATH`, `NODE_OPTIONS`, etc.), and redact values in `Debug`/`Display` output.
- **Cryptographic Sentinel Framing**: Each kernel receives a 128-bit random session sentinel over private stdin (never via `argv` or environment variables) and emits every protocol frame with a leading newline and `<sentinel> ` prefix, while every cell carries a fresh 128-bit per-cell nonce so printed JSON or spoofed markers cannot forge completion frames or leak the sentinel. The Python kernel additionally duplicates fd 0/fd 1 onto private descriptors and redirects fd 1 to an incrementally UTF-8-decoded capture pipe; the Node.js kernel runs user code inside a null-prototype `vm.createContext(Object.create(null))` realm with zero exposed host-realm objects.
- **Bounded Resources (`CS-37`)**: Enforces explicit caps on code size, stdout/stderr capture bytes, `oms_read`/`oms_json` file bytes, active kernel slots, AST depth, evaluation steps, string size, collection length, and `expr` total value node/byte/depth budgets.

## Development

Requires Rust `1.100.1` with `oms-contracts` and `oms-platform` checked out alongside this repository.

```bash
cargo test --all-features
```

## License

[MIT](LICENSE)
