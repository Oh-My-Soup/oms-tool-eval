//! Embedded self-contained Python 3 and Node.js persistent kernel runners.
//!
//! Both runners:
//! - Receive their per-session cryptographic sentinel exclusively through the private stdin
//!   `init` message and hold it strictly inside a local closure (never in user globals or `env`).
//! - Emit every authenticated protocol frame prefixed with a leading `\n` plus `<sentinel> ` so
//!   even non-newline-terminated raw stdout writes never collide with or leak the control frame.
//! - Provide workspace-confined prelude helpers: `oms_read`, `oms_json`, `oms_truncate`, and
//!   `oms_workspace`.
//! - Python additionally duplicates fd 0/fd 1 into private descriptors, redirects fd 0 to
//!   `/dev/null`, and redirects fd 1 to an incrementally UTF-8-decoded capture pipe.
//! - Node.js executes user code inside a null-prototype `vm.createContext(Object.create(null))`
//!   realm with zero exposed host-realm objects/constructors and primitive-only bridge closures.

/// Filename used when staging the Python persistent kernel runner.
pub(crate) const PYTHON_RUNNER_FILENAME: &str = "oms_eval_runner.py";

/// Filename used when staging the JavaScript (Node.js) persistent kernel runner.
pub(crate) const JS_RUNNER_FILENAME: &str = "oms_eval_runner.cjs";

/// Self-contained Python 3.9+ persistent eval kernel runner (stdlib-only).
pub(crate) const PYTHON_RUNNER_SCRIPT: &str = r#"import ast
import builtins
import codecs
import io
import json
import os
import stat
import sys
import threading
import time
import traceback


def _truncate_utf8(text, max_bytes):
    cap = max(0, int(max_bytes))
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= cap:
        return text, False
    notice = "\n... [output truncated]"
    notice_bytes = notice.encode("utf-8")
    if cap <= len(notice_bytes):
        clipped = raw[:cap].decode("utf-8", errors="ignore")
        return clipped, True
    body_cap = cap - len(notice_bytes)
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
        with self._lock:
            if self._truncated:
                return
            raw = text.encode("utf-8", errors="replace")
            rem = self._max_bytes - self._used
            if rem <= 0:
                self._truncated = True
                return
            if len(raw) <= rem:
                self._chunks.append(text)
                self._used += len(raw)
                return
            clipped = raw[:rem].decode("utf-8", errors="ignore")
            if clipped:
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


def _exec_user_code(code, user_ns):
    tree = ast.parse(code, "<eval>", "exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = tree.body.pop()
        if tree.body:
            exec(compile(tree, "<eval>", "exec"), user_ns, user_ns)
        expr_node = ast.Expression(last_expr.value)
        ast.fix_missing_locations(expr_node)
        return eval(compile(expr_node, "<eval>", "eval"), user_ns, user_ns)
    exec(compile(tree, "<eval>", "exec"), user_ns, user_ns)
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

    # Per-session sync tag completely independent of `sentinel` and per-cell `nonce`.
    # `_drain_fd1` unconditionally strips every marker carrying this prefix, so even a slow
    # drain can never leak a sync marker into the next cell's stdout.
    sync_secret = os.urandom(16).hex()
    sync_prefix = f"\x00OMS_SYNC_{sync_secret}_".encode("ascii")
    sync_cond = threading.Condition()
    sync_completed_id = [0]

    def _get_stdout():
        with active_lock:
            return active_stdout[0]

    def _get_stderr():
        with active_lock:
            return active_stderr[0]

    if capture_read_fd is not None:
        def _drain_fd1():
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            pending = bytearray()
            prefix_len = len(sync_prefix)

            def _emit_decoded(data_bytes, final=False):
                if data_bytes or final:
                    decoded = decoder.decode(bytes(data_bytes), final=final)
                    if decoded:
                        buf = _get_stdout()
                        if buf is not None:
                            buf.append(decoded)

            while True:
                try:
                    chunk = os.read(capture_read_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    if pending:
                        _emit_decoded(pending, final=True)
                        pending.clear()
                    else:
                        _emit_decoded(b"", final=True)
                    break
                pending.extend(chunk)

                while True:
                    idx = pending.find(sync_prefix)
                    if idx == -1:
                        break
                    if idx > 0:
                        _emit_decoded(pending[:idx], final=False)
                    end_nul = pending.find(b"\x00", idx + prefix_len)
                    if end_nul == -1:
                        del pending[:idx]
                        break
                    id_bytes = bytes(pending[idx + prefix_len : end_nul])
                    del pending[: end_nul + 1]
                    _emit_decoded(b"", final=True)
                    decoder.reset()
                    try:
                        seen_id = int(id_bytes.decode("ascii"))
                    except (ValueError, UnicodeDecodeError):
                        seen_id = None
                    if seen_id is not None:
                        with sync_cond:
                            if seen_id > sync_completed_id[0]:
                                sync_completed_id[0] = seen_id
                            sync_cond.notify_all()

                if pending and not pending.startswith(sync_prefix):
                    keep = 0
                    max_tail = min(len(pending), prefix_len - 1)
                    for tail_len in range(max_tail, 0, -1):
                        if sync_prefix.startswith(pending[-tail_len:]):
                            keep = tail_len
                            break
                    flush_end = len(pending) - keep
                    if flush_end > 0:
                        _emit_decoded(pending[:flush_end], final=False)
                        del pending[:flush_end]

        drain_thread = threading.Thread(target=_drain_fd1, daemon=True)
        drain_thread.start()

    def _attach_proxy_streams():
        sys.stdout = _ProxyStream(_get_stdout)
        sys.stderr = _ProxyStream(_get_stderr)

    _attach_proxy_streams()

    out_lock = threading.Lock()

    def _emit(payload):
        line = "\n" + sentinel + " " + json.dumps(payload, ensure_ascii=False) + "\n"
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
        with open(target, "rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("oms_read target must be a regular file")
            if st.st_size > max_read_bytes:
                raise ValueError(
                    f"file exceeds oms_read limit ({st.st_size} > {max_read_bytes} bytes)"
                )
            data = handle.read(max_read_bytes + 1)
        if len(data) > max_read_bytes:
            raise ValueError(f"file exceeds oms_read limit ({max_read_bytes} bytes)")
        text = data.decode("utf-8")
        if offset > 1 or limit is not None:
            lines = text.splitlines(keepends=True)
            start = max(0, int(offset) - 1)
            if limit is not None:
                count = max(0, int(limit))
                end = start + count
            else:
                end = len(lines)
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
            return None, None, False
        repr_text, repr_trunc = _truncate_utf8(repr(value), max_bytes)
        try:
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
            if len(encoded.encode("utf-8")) <= max_bytes:
                return json.loads(encoded), repr_text, bool(repr_trunc)
            return None, repr_text, True
        except (TypeError, ValueError, OverflowError):
            return None, repr_text, bool(repr_trunc)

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
            _attach_proxy_streams()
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
            result_trunc = False
            err_payload = None

            try:
                if isinstance(bindings, dict):
                    user_ns["oms_input"] = bindings
                    for key, val in bindings.items():
                        if isinstance(key, str) and key.isidentifier() and not key.startswith("_"):
                            user_ns[key] = val

                value = _exec_user_code(code, user_ns)
                result_json, result_repr, result_trunc = _serialize_result(value, cell_cap)
            except BaseException as exc:
                msg_text, _ = _truncate_utf8(str(exc), cell_cap)
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    status = "error"
                    err_payload = {
                        "ename": type(exc).__name__,
                        "message": msg_text,
                        "traceback": [],
                    }
                else:
                    status = "error"
                    tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
                    tb_text, _ = _truncate_utf8("".join(tb_lines), cell_cap)
                    err_payload = {
                        "ename": type(exc).__name__,
                        "message": msg_text,
                        "traceback": tb_text.splitlines(),
                    }

            if capture_read_fd is not None:
                marker = sync_prefix + str(cell_id).encode("ascii") + b"\x00"
                try:
                    view = memoryview(marker)
                    written = 0
                    while written < len(marker):
                        step = os.write(1, view[written:])
                        if step <= 0:
                            break
                        written += step
                    deadline = time.monotonic() + 0.5
                    with sync_cond:
                        while sync_completed_id[0] < cell_id:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            sync_cond.wait(timeout=remaining)
                except OSError:
                    pass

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
                "truncated": bool(stdout_trunc or stderr_trunc or result_trunc),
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

function sliceUtf8Bytes(buf, maxBytes) {
  const cap = Math.max(0, Math.floor(Number(maxBytes) || 0));
  if (buf.length <= cap) {
    return { text: buf.toString("utf8"), byteLen: buf.length };
  }
  let end = cap;
  while (end > 0 && (buf[end] & 0xc0) === 0x80) {
    end -= 1;
  }
  return { text: buf.subarray(0, end).toString("utf8"), byteLen: end };
}

function truncateUtf8(text, maxBytes) {
  const str = String(text);
  const cap = Math.max(0, Math.floor(Number(maxBytes) || 0));
  const buf = Buffer.from(str, "utf8");
  if (buf.length <= cap) {
    return { text: str, truncated: false };
  }
  const notice = "\n... [output truncated]";
  const noticeBytes = Buffer.byteLength(notice, "utf8");
  if (cap <= noticeBytes) {
    return { text: sliceUtf8Bytes(buf, cap).text, truncated: true };
  }
  const bodyCap = cap - noticeBytes;
  return { text: sliceUtf8Bytes(buf, bodyCap).text + notice, truncated: true };
}

class BoundedBuffer {
  constructor(maxBytes) {
    this.maxBytes = Math.max(1, Math.floor(Number(maxBytes) || 65536));
    this.chunks = [];
    this.used = 0;
    this.truncated = false;
  }

  append(text) {
    const str = String(text);
    if (!str) return;
    if (this.truncated) return;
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
    const piece = sliceUtf8Bytes(buf, rem);
    if (piece.byteLen > 0) {
      this.chunks.push(piece.text);
      this.used += piece.byteLen;
    }
    this.truncated = true;
  }

  finish() {
    return { text: this.chunks.join(""), truncated: this.truncated };
  }
}

const VM_BOOTSTRAP = `(function(readFn, truncFn, outFn, errFn, workspacePath) {
  "use strict";
  const vmError = Error;
  const vmJsonParse = JSON.parse;
  const vmJsonStringify = JSON.stringify;
  const vmObjectEntries = Object.entries;

  function formatArg(val) {
    if (typeof val === "string") return val;
    if (val === null) return "null";
    if (val === undefined) return "undefined";
    if (typeof val === "object") {
      try { return vmJsonStringify(val); } catch (_) {}
    }
    try { return String(val); } catch (_) { return "[unprintable]"; }
  }

  function formatArgs(args) {
    const parts = [];
    for (let idx = 0; idx < args.length; idx += 1) {
      parts.push(formatArg(args[idx]));
    }
    return parts.join(" ") + "\\n";
  }

  globalThis.console = {
    log: function log(...args) { outFn(formatArgs(args)); },
    info: function info(...args) { outFn(formatArgs(args)); },
    debug: function debug(...args) { outFn(formatArgs(args)); },
    warn: function warn(...args) { errFn(formatArgs(args)); },
    error: function error(...args) { errFn(formatArgs(args)); },
  };

  globalThis.oms_read = function oms_read(relPath, offset = 1, limit = null) {
    if (typeof relPath !== "string" || relPath.length === 0 || relPath.includes("\\0")) {
      throw new vmError("oms_read path must be a non-empty string without NUL bytes");
    }
    const off = Number(offset);
    const lim = limit === null || limit === undefined ? null : Number(limit);
    const res = readFn(relPath, off, lim);
    if (res.charCodeAt(0) === 69) {
      throw new vmError(res.slice(1));
    }
    return res.slice(1);
  };

  globalThis.oms_json = function oms_json(relPath) {
    return vmJsonParse(globalThis.oms_read(relPath));
  };

  globalThis.oms_truncate = function oms_truncate(text, maxBytes = null) {
    const cap = maxBytes === null || maxBytes === undefined ? null : Number(maxBytes);
    return truncFn(String(text), cap);
  };

  globalThis.oms_workspace = function oms_workspace() {
    return workspacePath;
  };

  return function injectBindings(rawJson) {
    const parsed = vmJsonParse(rawJson);
    globalThis.oms_input = parsed;
    const entries = vmObjectEntries(parsed);
    for (let idx = 0; idx < entries.length; idx += 1) {
      const key = entries[idx][0];
      const val = entries[idx][1];
      if (/^[A-Za-z$][A-Za-z0-9_$]*$/.test(key) && !key.startsWith("_")) {
        globalThis[key] = val;
      }
    }
  };
})`;

(async () => {
  const rawStdoutWrite = process.stdout.write.bind(process.stdout);
  const utf8StrictDecoder = new TextDecoder("utf-8", { fatal: true });
  let activeStdout = null;
  let activeStderr = null;
  let inCell = false;

  function recordAsyncError(label, err) {
    if (!activeStderr) return;
    let detail = "[uninspectable error]";
    try {
      detail = util.inspect(err, {
        customInspect: false,
        depth: 2,
        maxArrayLength: 50,
        maxStringLength: Math.min(activeStderr.maxBytes + 64, 65536),
      });
    } catch (_) {}
    const formatted = truncateUtf8(`${label}: ${detail}\n`, activeStderr.maxBytes);
    activeStderr.append(formatted.text);
    if (formatted.truncated) {
      activeStderr.truncated = true;
    }
  }

  process.on("unhandledRejection", (reason) => {
    try {
      recordAsyncError("UnhandledPromiseRejection", reason);
    } catch (_) {}
  });

  process.on("uncaughtException", (err) => {
    if (!inCell || !activeStderr) {
      process.exit(1);
    }
    try {
      recordAsyncError("UncaughtException", err);
    } catch (_) {}
  });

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
  const maxReadBytes = Math.max(1, Math.floor(Number(initMsg.max_read_bytes) || 262144));
  const defaultMaxOutput = Math.max(1, Math.floor(Number(initMsg.max_output_bytes) || 65536));

  function emit(payload) {
    const frameBuf = Buffer.from("\n" + sentinel + " " + JSON.stringify(payload) + "\n", "utf8");
    rawStdoutWrite(frameBuf);
  }

  function resolveWorkspaceFile(relPath) {
    if (typeof relPath !== "string" || relPath.length === 0 || relPath.includes("\0")) {
      throw new Error("oms_read path must be a non-empty string without NUL bytes");
    }
    const target = path.isAbsolute(relPath)
      ? fs.realpathSync(relPath)
      : fs.realpathSync(path.join(workspaceReal, relPath));
    const relative = path.relative(workspaceReal, target);
    if (
      relative === ".." ||
      relative.startsWith(".." + path.sep) ||
      relative.startsWith("../") ||
      path.isAbsolute(relative)
    ) {
      throw new Error("path escapes workspace root");
    }
    return target;
  }

  function omsRead(relPath, offset = 1, limit = null) {
    const target = resolveWorkspaceFile(relPath);
    const fd = fs.openSync(target, "r");
    let rawBuf;
    try {
      const st = fs.fstatSync(fd);
      if (!st.isFile()) {
        throw new Error("oms_read target must be a regular file");
      }
      if (st.size > maxReadBytes) {
        throw new Error(`file exceeds oms_read limit (${st.size} > ${maxReadBytes} bytes)`);
      }
      const buf = Buffer.allocUnsafe(maxReadBytes + 1);
      let totalRead = 0;
      while (totalRead < buf.length) {
        const readLen = fs.readSync(fd, buf, totalRead, buf.length - totalRead, null);
        if (readLen <= 0) break;
        totalRead += readLen;
      }
      if (totalRead > maxReadBytes) {
        throw new Error(`file exceeds oms_read limit (${maxReadBytes} bytes)`);
      }
      rawBuf = buf.subarray(0, totalRead);
    } finally {
      fs.closeSync(fd);
    }
    let text = utf8StrictDecoder.decode(rawBuf);
    const offNum = Number(offset);
    const start = Number.isFinite(offNum) ? Math.max(0, Math.trunc(offNum) - 1) : 0;
    if (start > 0 || (limit !== null && limit !== undefined)) {
      const splitLines = text.match(/[^\n]*\n|[^\n]+/g) || [];
      let end = splitLines.length;
      if (limit !== null && limit !== undefined) {
        const limNum = Number(limit);
        const count = Number.isFinite(limNum) ? Math.max(0, Math.trunc(limNum)) : 0;
        end = Math.min(splitLines.length, start + count);
      }
      text = splitLines.slice(start, end).join("");
    }
    return text;
  }

  function freshSession() {
    const ctx = vm.createContext(Object.create(null));
    const bridgeRead = Object.setPrototypeOf((relPath, offset, limit) => {
      try {
        return "O" + omsRead(relPath, offset, limit);
      } catch (err) {
        const msg = err && err.message ? String(err.message) : String(err);
        return "E" + msg;
      }
    }, null);
    const bridgeTruncate = Object.setPrototypeOf((text, maxBytes) => {
      try {
        let cap = defaultMaxOutput;
        if (maxBytes !== null && maxBytes !== undefined) {
          const parsed = Number(maxBytes);
          if (Number.isFinite(parsed)) {
            cap = Math.max(1, Math.floor(parsed));
          }
        }
        return truncateUtf8(String(text), cap).text;
      } catch (_) {
        return "";
      }
    }, null);
    const bridgeOut = Object.setPrototypeOf((text) => {
      try {
        if (activeStdout) activeStdout.append(String(text));
      } catch (_) {}
    }, null);
    const bridgeErr = Object.setPrototypeOf((text) => {
      try {
        if (activeStderr) activeStderr.append(String(text));
      } catch (_) {}
    }, null);
    const install = vm.runInContext(VM_BOOTSTRAP, ctx, { filename: "<bootstrap>" });
    const injectBindings = install(
      bridgeRead,
      bridgeTruncate,
      bridgeOut,
      bridgeErr,
      workspaceReal
    );
    return { ctx, injectBindings };
  }

  function serializeResult(value, maxBytes) {
    if (value === undefined) {
      return { result: null, resultRepr: null, truncated: false };
    }
    const reprRes = truncateUtf8(
      util.inspect(value, { customInspect: false, depth: 4, maxArrayLength: 100 }),
      maxBytes
    );
    try {
      const encoded = JSON.stringify(value);
      if (encoded !== undefined) {
        if (Buffer.byteLength(encoded, "utf8") <= maxBytes) {
          return { result: JSON.parse(encoded), resultRepr: reprRes.text, truncated: reprRes.truncated };
        }
        return { result: null, resultRepr: reprRes.text, truncated: true };
      }
    } catch (_) {
      // Non-JSON value falls back to bounded repr only.
    }
    return { result: null, resultRepr: reprRes.text, truncated: reprRes.truncated };
  }

  let session = freshSession();
  let executionCount = 0;

  emit({ type: "ready", runtime: "javascript", version: process.version });

  for (;;) {
    const next = await lines.next();
    if (next.done) break;
    const rawLine = next.value.trim();
    if (!rawLine) continue;
    const req = JSON.parse(rawLine);

    if (req.type === "exit") {
      rl.close();
      break;
    }

    if (req.type === "reset") {
      session = freshSession();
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
      const cellCap = Math.max(1, Math.floor(Number(req.max_output_bytes) || defaultMaxOutput));

      activeStdout = new BoundedBuffer(cellCap);
      activeStderr = new BoundedBuffer(cellCap);
      inCell = true;
      executionCount += 1;

      let status = "ok";
      let result = null;
      let resultRepr = null;
      let resultTruncated = false;
      let errPayload = null;

      try {
        if (req.bindings && typeof req.bindings === "object" && !Array.isArray(req.bindings)) {
          session.injectBindings(JSON.stringify(req.bindings));
        }
        const value = vm.runInContext(code, session.ctx, { filename: "<eval>" });
        const serialized = serializeResult(value, cellCap);
        result = serialized.result;
        resultRepr = serialized.resultRepr;
        resultTruncated = Boolean(serialized.truncated);
      } catch (err) {
        status = "error";
        let name = "Error";
        let message = "Error";
        let stack = [];
        try {
          if (err && err.name !== undefined && err.name !== null) {
            name = truncateUtf8(String(err.name), 256).text;
          }
        } catch (_) {}
        try {
          if (err && err.message !== undefined && err.message !== null) {
            message = truncateUtf8(String(err.message), cellCap).text;
          } else {
            message = truncateUtf8(String(err), cellCap).text;
          }
        } catch (_) {}
        try {
          if (err && err.stack) {
            stack = truncateUtf8(String(err.stack), cellCap).text.split("\n");
          }
        } catch (_) {}
        errPayload = { ename: name, message, traceback: stack };
      }

      // Flush pending microtasks and unhandled promise rejections inside this cell's capture window.
      await new Promise((resolve) => setImmediate(resolve));

      inCell = false;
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
        truncated: Boolean(outRes.truncated || errRes.truncated || resultTruncated),
        result,
        result_repr: resultRepr,
        error: errPayload,
      });
    }
  }
})().catch(() => {
  process.exit(1);
});
"#;

#[cfg(test)]
mod tests {
    use super::{JS_RUNNER_SCRIPT, PYTHON_RUNNER_SCRIPT};

    #[test]
    fn js_runner_enforces_hardened_vm_context_bounded_reads_and_leading_newline_framing() {
        assert!(JS_RUNNER_SCRIPT.contains("vm.createContext(Object.create(null))"));
        assert!(JS_RUNNER_SCRIPT.contains("customInspect: false"));
        assert!(JS_RUNNER_SCRIPT.contains(
            r#"Buffer.from("\n" + sentinel + " " + JSON.stringify(payload) + "\n", "utf8")"#
        ));
        assert!(JS_RUNNER_SCRIPT.contains("fs.openSync(target, \"r\")"));
        assert!(JS_RUNNER_SCRIPT.contains("fs.fstatSync(fd)"));
        assert!(JS_RUNNER_SCRIPT.contains("Buffer.allocUnsafe(maxReadBytes + 1)"));
        assert!(!JS_RUNNER_SCRIPT.contains("readFileSync"));
        assert!(JS_RUNNER_SCRIPT.contains(r#"relative === ".." ||"#));
        assert!(JS_RUNNER_SCRIPT.contains("if (this.truncated) return;"));
        assert!(JS_RUNNER_SCRIPT.contains("if (cap <= noticeBytes) {\n    return { text: sliceUtf8Bytes(buf, cap).text, truncated: true };"));
        assert!(JS_RUNNER_SCRIPT.contains("Math.max(0, Math.trunc(limNum))"));
        assert!(JS_RUNNER_SCRIPT.contains(
            "if (Number.isFinite(parsed)) {\n            cap = Math.max(1, Math.floor(parsed));"
        ));
        assert!(JS_RUNNER_SCRIPT.contains(r#"process.on("unhandledRejection""#));
        assert!(JS_RUNNER_SCRIPT.contains(r#"process.on("uncaughtException""#));
        assert!(
            JS_RUNNER_SCRIPT.contains("await new Promise((resolve) => setImmediate(resolve));")
        );
        assert!(JS_RUNNER_SCRIPT.contains("})().catch(() => {\n  process.exit(1);\n});"));
    }

    #[test]
    fn python_runner_uses_incremental_utf8_decoding_and_non_leaking_sync_markers() {
        assert!(PYTHON_RUNNER_SCRIPT.contains("def _exec_user_code(code, user_ns):"));
        assert!(
            PYTHON_RUNNER_SCRIPT.contains(r#"codecs.getincrementaldecoder("utf-8")("replace")"#)
        );
        assert!(PYTHON_RUNNER_SCRIPT.contains("sync_secret = os.urandom(16).hex()"));
        assert!(PYTHON_RUNNER_SCRIPT.contains("if self._truncated:\n                return"));
        assert!(PYTHON_RUNNER_SCRIPT.contains("count = max(0, int(limit))"));
        assert!(PYTHON_RUNNER_SCRIPT.contains(r#""\n" + sentinel + " " + json.dumps"#));
        assert!(PYTHON_RUNNER_SCRIPT.contains(
            "if req_type == \"reset\":\n            user_ns = _fresh_namespace()\n            _attach_proxy_streams()"
        ));
    }
}
