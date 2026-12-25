//! Embedded self-contained Python 3 and Node.js persistent kernel runners.
//!
//! Both runners:
//! - Receive their per-session cryptographic sentinel exclusively through the private stdin
//!   `init` message and hold it strictly inside a local closure (never in user globals or `env`).
//! - Isolate user `stdout`/`stderr` away from the authenticated protocol channel so printed JSON
//!   or spoofed markers cannot forge `done` frames.
//! - Provide workspace-confined prelude helpers: `oms_read`, `oms_json`, `oms_truncate`, and
//!   `oms_workspace`.

/// Filename used when staging the Python persistent kernel runner.
pub(crate) const PYTHON_RUNNER_FILENAME: &str = "oms_eval_runner.py";

/// Filename used when staging the JavaScript (Node.js) persistent kernel runner.
pub(crate) const JS_RUNNER_FILENAME: &str = "oms_eval_runner.cjs";

/// Self-contained Python 3.9+ persistent eval kernel runner (stdlib-only).
pub(crate) const PYTHON_RUNNER_SCRIPT: &str = r#"import ast
import builtins
import io
import json
import os
import stat
import sys
import threading
import traceback


def _truncate_utf8(text, max_bytes):
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text, False
    notice = "\n... [output truncated]"
    notice_bytes = notice.encode("utf-8")
    if max_bytes <= len(notice_bytes):
        clipped = raw[:max_bytes].decode("utf-8", errors="ignore")
        return clipped, True
    body_cap = max_bytes - len(notice_bytes)
    clipped = raw[:body_cap].decode("utf-8", errors="ignore")
    return clipped + notice, True


class _BoundedBuffer:
    def __init__(self, max_bytes):
        self._lock = threading.Lock()
        self._max_bytes = max(1, int(max_bytes))
        self._chunks = []
        self._used = 0
        self._truncated = False

    def append(self, text):
        if not text:
            return
        raw = text.encode("utf-8", errors="replace")
        with self._lock:
            rem = self._max_bytes - self._used
            if rem <= 0:
                self._truncated = True
                return
            if len(raw) <= rem:
                self._chunks.append(text)
                self._used += len(raw)
                return
            clipped = raw[:rem].decode("utf-8", errors="ignore")
            self._chunks.append(clipped)
            self._used += len(clipped.encode("utf-8"))
            self._truncated = True

    def result(self):
        with self._lock:
            return "".join(self._chunks), self._truncated


class _ProxyStream(io.TextIOBase):
    def __init__(self, getter):
        super().__init__()
        self._getter = getter

    def writable(self):
        return True

    def isatty(self):
        return False

    def write(self, data):
        if not isinstance(data, str):
            data = str(data)
        buf = self._getter()
        if buf is not None:
            buf.append(data)
        return len(data)

    def flush(self):
        return None


def _run_kernel():
    # Detach private control stdin and frame stdout before executing any user code.
    try:
        ctrl_fd = os.dup(sys.__stdin__.fileno())
        control_in = os.fdopen(ctrl_fd, "r", encoding="utf-8", errors="replace")
        devnull_fd = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull_fd, sys.__stdin__.fileno())
        os.close(devnull_fd)
    except Exception:
        control_in = sys.__stdin__

    capture_read_fd = None
    try:
        frame_fd = os.dup(sys.__stdout__.fileno())
        frame_out = os.fdopen(frame_fd, "w", encoding="utf-8", errors="replace")
        capture_read_fd, capture_write_fd = os.pipe()
        os.dup2(capture_write_fd, sys.__stdout__.fileno())
        os.close(capture_write_fd)
    except Exception:
        frame_out = sys.__stdout__
        capture_read_fd = None

    init_line = control_in.readline()
    if not init_line:
        return
    init_msg = json.loads(init_line)
    if init_msg.get("type") != "init":
        return

    sentinel = str(init_msg["sentinel"])
    workspace_real = os.path.realpath(str(init_msg["workspace"]))
    max_read_bytes = max(1, int(init_msg.get("max_read_bytes", 262144)))
    default_max_output = max(1, int(init_msg.get("max_output_bytes", 65536)))

    active_lock = threading.Lock()
    active_stdout = [None]
    active_stderr = [None]
    sync_lock = threading.Lock()
    sync_token = [None]
    sync_event = threading.Event()

    def _get_stdout():
        with active_lock:
            return active_stdout[0]

    def _get_stderr():
        with active_lock:
            return active_stderr[0]

    if capture_read_fd is not None:
        def _drain_fd1():
            pending = ""
            while True:
                try:
                    chunk = os.read(capture_read_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                text = pending + chunk.decode("utf-8", errors="replace")
                pending = ""
                with sync_lock:
                    marker = sync_token[0]
                if marker and marker in text:
                    before, after = text.split(marker, 1)
                    buf = _get_stdout()
                    if buf is not None and before:
                        buf.append(before)
                    if after:
                        buf = _get_stdout()
                        if buf is not None:
                            buf.append(after)
                    sync_event.set()
                else:
                    if marker and len(text) > len(marker):
                        flush_part = text[: len(text) - len(marker)]
                        pending = text[len(text) - len(marker) :]
                        buf = _get_stdout()
                        if buf is not None:
                            buf.append(flush_part)
                    elif marker:
                        pending = text
                    else:
                        buf = _get_stdout()
                        if buf is not None:
                            buf.append(text)

        drain_thread = threading.Thread(target=_drain_fd1, daemon=True)
        drain_thread.start()

    sys.stdout = _ProxyStream(_get_stdout)
    sys.stderr = _ProxyStream(_get_stderr)

    out_lock = threading.Lock()

    def _emit(payload):
        line = sentinel + " " + json.dumps(payload, ensure_ascii=False) + "\n"
        with out_lock:
            frame_out.write(line)
            frame_out.flush()

    def _resolve_workspace_file(rel_path):
        if not isinstance(rel_path, (str, os.PathLike)):
            raise TypeError("oms_read path must be a string or PathLike")
        raw = os.fspath(rel_path)
        if not raw or "\x00" in raw:
            raise ValueError("oms_read path must be non-empty without NUL bytes")
        if os.path.isabs(raw):
            candidate = os.path.realpath(raw)
        else:
            candidate = os.path.realpath(os.path.join(workspace_real, raw))
        try:
            common = os.path.commonpath([workspace_real, candidate])
        except ValueError as exc:
            raise PermissionError("path escapes workspace root") from exc
        if common != workspace_real:
            raise PermissionError("path escapes workspace root")
        return candidate

    def oms_read(path, offset=1, limit=None):
        target = _resolve_workspace_file(path)
        st = os.stat(target)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("oms_read target must be a regular file")
        if st.st_size > max_read_bytes:
            raise ValueError(
                f"file exceeds oms_read limit ({st.st_size} > {max_read_bytes} bytes)"
            )
        with open(target, "rb") as handle:
            data = handle.read(max_read_bytes + 1)
        if len(data) > max_read_bytes:
            raise ValueError(f"file exceeds oms_read limit ({max_read_bytes} bytes)")
        text = data.decode("utf-8")
        if offset > 1 or limit is not None:
            lines = text.splitlines(keepends=True)
            start = max(0, int(offset) - 1)
            end = start + int(limit) if limit is not None else len(lines)
            text = "".join(lines[start:end])
        return text

    def oms_json(path):
        return json.loads(oms_read(path))

    def oms_truncate(text, max_bytes=None):
        cap = default_max_output if max_bytes is None else max(1, int(max_bytes))
        clipped, _ = _truncate_utf8(str(text), cap)
        return clipped

    def oms_workspace():
        return workspace_real

    def _fresh_namespace():
        return {
            "__name__": "__main__",
            "__builtins__": builtins,
            "oms_read": oms_read,
            "oms_json": oms_json,
            "oms_truncate": oms_truncate,
            "oms_workspace": oms_workspace,
        }

    def _serialize_result(value, max_bytes):
        if value is None:
            return None, None
        repr_text, _ = _truncate_utf8(repr(value), max_bytes)
        try:
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
            if len(encoded.encode("utf-8")) <= max_bytes:
                return json.loads(encoded), repr_text
        except (TypeError, ValueError, OverflowError):
            pass
        return None, repr_text

    user_ns = _fresh_namespace()
    execution_count = 0

    _emit({
        "type": "ready",
        "runtime": "python",
        "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    })

    for raw_line in control_in:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        req = json.loads(raw_line)
        req_type = req.get("type")

        if req_type == "exit":
            break

        if req_type == "reset":
            user_ns = _fresh_namespace()
            execution_count = 0
            _emit({
                "type": "done",
                "id": int(req["id"]),
                "nonce": str(req["nonce"]),
                "status": "ok",
                "execution_count": execution_count,
                "stdout": "",
                "stderr": "",
                "truncated": False,
                "result": None,
                "result_repr": None,
                "error": None,
            })
            continue

        if req_type == "exec":
            cell_id = int(req["id"])
            nonce = str(req["nonce"])
            code = str(req["code"])
            cell_cap = max(1, int(req.get("max_output_bytes", default_max_output)))
            bindings = req.get("bindings")

            stdout_buf = _BoundedBuffer(cell_cap)
            stderr_buf = _BoundedBuffer(cell_cap)
            with active_lock:
                active_stdout[0] = stdout_buf
                active_stderr[0] = stderr_buf

            execution_count += 1
            status = "ok"
            result_json = None
            result_repr = None
            err_payload = None

            try:
                if isinstance(bindings, dict):
                    user_ns["oms_input"] = bindings
                    for key, val in bindings.items():
                        if isinstance(key, str) and key.isidentifier() and not key.startswith("_"):
                            user_ns[key] = val

                tree = ast.parse(code, "<eval>", "exec")
                value = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last_expr = tree.body.pop()
                    if tree.body:
                        exec(compile(tree, "<eval>", "exec"), user_ns, user_ns)
                    expr_node = ast.Expression(last_expr.value)
                    ast.fix_missing_locations(expr_node)
                    value = eval(compile(expr_node, "<eval>", "eval"), user_ns, user_ns)
                else:
                    exec(compile(tree, "<eval>", "exec"), user_ns, user_ns)

                result_json, result_repr = _serialize_result(value, cell_cap)
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    status = "error"
                    err_payload = {
                        "ename": type(exc).__name__,
                        "message": str(exc),
                        "traceback": [],
                    }
                else:
                    status = "error"
                    tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
                    tb_text, _ = _truncate_utf8("".join(tb_lines), cell_cap)
                    err_payload = {
                        "ename": type(exc).__name__,
                        "message": str(exc),
                        "traceback": tb_text.splitlines(),
                    }

            if capture_read_fd is not None:
                marker = f"\x00OMS_SYNC_{cell_id}_{nonce}\x00"
                sync_event.clear()
                with sync_lock:
                    sync_token[0] = marker
                try:
                    os.write(1, marker.encode("utf-8"))
                    sync_event.wait(timeout=0.05)
                except OSError:
                    pass
                with sync_lock:
                    sync_token[0] = None

            with active_lock:
                active_stdout[0] = None
                active_stderr[0] = None

            stdout_text, stdout_trunc = stdout_buf.result()
            stderr_text, stderr_trunc = stderr_buf.result()
            _emit({
                "type": "done",
                "id": cell_id,
                "nonce": nonce,
                "status": status,
                "execution_count": execution_count,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "truncated": bool(stdout_trunc or stderr_trunc),
                "result": result_json,
                "result_repr": result_repr,
                "error": err_payload,
            })


if __name__ == "__main__":
    _run_kernel()
"#;

/// Self-contained Node.js persistent eval kernel runner (Node built-ins only).
pub(crate) const JS_RUNNER_SCRIPT: &str = r#""use strict";

const fs = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");
const util = require("node:util");
const vm = require("node:vm");

function truncateUtf8(text, maxBytes) {
  const buf = Buffer.from(String(text), "utf8");
  if (buf.length <= maxBytes) {
    return { text: String(text), truncated: false };
  }
  const notice = "\n... [output truncated]";
  const noticeBytes = Buffer.byteLength(notice, "utf8");
  if (maxBytes <= noticeBytes) {
    return { text: buf.subarray(0, maxBytes).toString("utf8"), truncated: true };
  }
  let end = maxBytes - noticeBytes;
  while (end > 0 && (buf[end] & 0xc0) === 0x80) {
    end -= 1;
  }
  return { text: buf.subarray(0, end).toString("utf8") + notice, truncated: true };
}

class BoundedBuffer {
  constructor(maxBytes) {
    this.maxBytes = Math.max(1, Number(maxBytes) || 65536);
    this.chunks = [];
    this.used = 0;
    this.truncated = false;
  }

  append(text) {
    const str = String(text);
    if (!str) return;
    const buf = Buffer.from(str, "utf8");
    const rem = this.maxBytes - this.used;
    if (rem <= 0) {
      this.truncated = true;
      return;
    }
    if (buf.length <= rem) {
      this.chunks.push(str);
      this.used += buf.length;
      return;
    }
    let end = rem;
    while (end > 0 && (buf[end] & 0xc0) === 0x80) {
      end -= 1;
    }
    const piece = buf.subarray(0, end).toString("utf8");
    this.chunks.push(piece);
    this.used += end;
    this.truncated = true;
  }

  finish() {
    return { text: this.chunks.join(""), truncated: this.truncated };
  }
}

(async () => {
  const rawStdoutWrite = process.stdout.write.bind(process.stdout);
  let activeStdout = null;
  let activeStderr = null;

  process.stdout.write = (chunk) => {
    if (activeStdout) {
      activeStdout.append(Buffer.isBuffer(chunk) ? chunk.toString("utf8") : String(chunk));
    }
    return true;
  };
  process.stderr.write = (chunk) => {
    if (activeStderr) {
      activeStderr.append(Buffer.isBuffer(chunk) ? chunk.toString("utf8") : String(chunk));
    }
    return true;
  };

  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  const lines = rl[Symbol.asyncIterator]();

  const first = await lines.next();
  if (first.done || !first.value) return;
  const initMsg = JSON.parse(first.value);
  if (initMsg.type !== "init") return;

  const sentinel = String(initMsg.sentinel);
  const workspaceReal = fs.realpathSync(String(initMsg.workspace));
  const maxReadBytes = Math.max(1, Number(initMsg.max_read_bytes) || 262144);
  const defaultMaxOutput = Math.max(1, Number(initMsg.max_output_bytes) || 65536);

  function emit(payload) {
    rawStdoutWrite(sentinel + " " + JSON.stringify(payload) + "\n");
  }

  function resolveWorkspaceFile(relPath) {
    if (typeof relPath !== "string" || relPath.length === 0 || relPath.includes("\0")) {
      throw new Error("oms_read path must be a non-empty string without NUL bytes");
    }
    const target = path.isAbsolute(relPath)
      ? fs.realpathSync(relPath)
      : fs.realpathSync(path.join(workspaceReal, relPath));
    const relative = path.relative(workspaceReal, target);
    if (relative.startsWith("..") || path.isAbsolute(relative)) {
      throw new Error("path escapes workspace root");
    }
    return target;
  }

  function omsRead(relPath, offset = 1, limit = null) {
    const target = resolveWorkspaceFile(relPath);
    const st = fs.statSync(target);
    if (!st.isFile()) {
      throw new Error("oms_read target must be a regular file");
    }
    if (st.size > maxReadBytes) {
      throw new Error(`file exceeds oms_read limit (${st.size} > ${maxReadBytes} bytes)`);
    }
    let text = fs.readFileSync(target, "utf8");
    if (Buffer.byteLength(text, "utf8") > maxReadBytes) {
      throw new Error(`file exceeds oms_read limit (${maxReadBytes} bytes)`);
    }
    if (offset > 1 || limit !== null) {
      const splitLines = text.match(/[^\n]*\n|[^\n]+/g) || [];
      const start = Math.max(0, Number(offset) - 1);
      const end = limit !== null ? start + Number(limit) : splitLines.length;
      text = splitLines.slice(start, end).join("");
    }
    return text;
  }

  function omsJson(relPath) {
    return JSON.parse(omsRead(relPath));
  }

  function omsTruncate(text, maxBytes = defaultMaxOutput) {
    return truncateUtf8(String(text), Math.max(1, Number(maxBytes) || defaultMaxOutput)).text;
  }

  function omsWorkspace() {
    return workspaceReal;
  }

  function makeConsole() {
    const fmt = (...args) => util.format(...args) + "\n";
    return {
      log: (...args) => { if (activeStdout) activeStdout.append(fmt(...args)); },
      info: (...args) => { if (activeStdout) activeStdout.append(fmt(...args)); },
      debug: (...args) => { if (activeStdout) activeStdout.append(fmt(...args)); },
      warn: (...args) => { if (activeStderr) activeStderr.append(fmt(...args)); },
      error: (...args) => { if (activeStderr) activeStderr.append(fmt(...args)); },
    };
  }

  function freshContext() {
    return vm.createContext({
      console: makeConsole(),
      oms_read: omsRead,
      oms_json: omsJson,
      oms_truncate: omsTruncate,
      oms_workspace: omsWorkspace,
      Buffer,
      URL,
      URLSearchParams,
      TextEncoder,
      TextDecoder,
    });
  }

  function serializeResult(value, maxBytes) {
    if (value === undefined) {
      return { result: null, resultRepr: null };
    }
    const repr = truncateUtf8(util.inspect(value, { depth: 4, maxArrayLength: 100 }), maxBytes).text;
    try {
      const encoded = JSON.stringify(value);
      if (encoded !== undefined && Buffer.byteLength(encoded, "utf8") <= maxBytes) {
        return { result: JSON.parse(encoded), resultRepr: repr };
      }
    } catch (_) {
      // Non-JSON value falls back to bounded repr only.
    }
    return { result: null, resultRepr: repr };
  }

  let context = freshContext();
  let executionCount = 0;

  emit({ type: "ready", runtime: "javascript", version: process.version });

  for (;;) {
    const next = await lines.next();
    if (next.done) break;
    const rawLine = next.value.trim();
    if (!rawLine) continue;
    const req = JSON.parse(rawLine);

    if (req.type === "exit") {
      break;
    }

    if (req.type === "reset") {
      context = freshContext();
      executionCount = 0;
      emit({
        type: "done",
        id: Number(req.id),
        nonce: String(req.nonce),
        status: "ok",
        execution_count: executionCount,
        stdout: "",
        stderr: "",
        truncated: false,
        result: null,
        result_repr: null,
        error: null,
      });
      continue;
    }

    if (req.type === "exec") {
      const cellId = Number(req.id);
      const nonce = String(req.nonce);
      const code = String(req.code);
      const cellCap = Math.max(1, Number(req.max_output_bytes) || defaultMaxOutput);

      activeStdout = new BoundedBuffer(cellCap);
      activeStderr = new BoundedBuffer(cellCap);
      executionCount += 1;

      let status = "ok";
      let result = null;
      let resultRepr = null;
      let errPayload = null;

      try {
        if (req.bindings && typeof req.bindings === "object" && !Array.isArray(req.bindings)) {
          context.oms_input = req.bindings;
          for (const [key, val] of Object.entries(req.bindings)) {
            if (/^[A-Za-z$][A-Za-z0-9_$]*$/.test(key) && !key.startsWith("_")) {
              context[key] = val;
            }
          }
        }
        const value = vm.runInContext(code, context, { filename: "<eval>" });
        const serialized = serializeResult(value, cellCap);
        result = serialized.result;
        resultRepr = serialized.resultRepr;
      } catch (err) {
        status = "error";
        const name = err && err.name ? String(err.name) : "Error";
        const message = err && err.message ? String(err.message) : String(err);
        const stack = err && err.stack ? truncateUtf8(String(err.stack), cellCap).text.split("\n") : [];
        errPayload = { ename: name, message, traceback: stack };
      }

      const outRes = activeStdout.finish();
      const errRes = activeStderr.finish();
      activeStdout = null;
      activeStderr = null;

      emit({
        type: "done",
        id: cellId,
        nonce,
        status,
        execution_count: executionCount,
        stdout: outRes.text,
        stderr: errRes.text,
        truncated: Boolean(outRes.truncated || errRes.truncated),
        result,
        result_repr: resultRepr,
        error: errPayload,
      });
    }
  }
})();
"#;
