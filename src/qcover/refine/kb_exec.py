"""kb-agent-v2's executor: runs an agent's code on a copy of the region graph, in a process of its own.

    ex = Executor(timeout=60)
    res = ex.run(G0, code)   # dict(status, error, traceback, stdout, seconds, wall_s, graph: G after the code, or None)
    ex.close()

The executor process is spawned (none of the caller's threads is inherited); for every run it forks a child that
executes the code with `G` (a copy of G0) and `nx` (networkx) and sends back what the name `G` holds at the end (the
code may rebind it). A child that does not answer within `timeout` seconds is killed (timeout). The global KB is never in
reach of the code.

Before it runs, the code is checked (ast_rejected): imports only of ALLOWED_IMPORTS; no name or attribute starting with
"__"; none of BANNED. Builtins: Python's, without BANNED, with an __import__ that allows ALLOWED_IMPORTS only.
Statuses: ok / no_code / syntax_error / ast_rejected / runtime_error / bad_graph / timeout / crashed.
"""
from __future__ import annotations

import ast
import builtins
import io
import multiprocessing as mp
import re
import time
import traceback

ALLOWED_IMPORTS = ("networkx", "re", "collections", "itertools", "math", "string", "unicodedata", "difflib", "json", "functools", "operator")
BANNED = {"eval", "exec", "open", "compile", "globals", "locals", "vars", "getattr", "setattr", "delattr", "__import__", "input",
          "breakpoint", "exit", "quit", "help", "memoryview"}
STDOUT_MAX = 20000
_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
_OPEN = re.compile(r"```(?:python|py)[ \t]*\n(.*)$", re.S)


def extract_code(raw):
    """-> (code or None, how): "block" (a closed ``` block), "open" (an unclosed ```python block: the rest of the reply)."""
    if raw is None:
        return None, None
    m = _BLOCK.search(raw)
    if m:
        return m.group(1), "block"
    m = _OPEN.search(raw)
    if m:
        return m.group(1), "open"
    return None, None


def _root(name):
    return str(name).split(".")[0]


def check_code(code):
    """-> (tree, None) or (None, (status, message))."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return None, ("syntax_error", "SyntaxError: %s (line %s)" % (exc.msg, exc.lineno))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if _root(a.name) not in ALLOWED_IMPORTS]
            if bad:
                return None, ("ast_rejected", "import of %s is not allowed (line %d); allowed: %s" % (bad[0], node.lineno, ", ".join(ALLOWED_IMPORTS)))
        if isinstance(node, ast.ImportFrom) and (node.level or _root(node.module or "") not in ALLOWED_IMPORTS):
            return None, ("ast_rejected", "import from %s is not allowed (line %d); allowed: %s" % (node.module, node.lineno, ", ".join(ALLOWED_IMPORTS)))
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return None, ("ast_rejected", "attribute %r is not allowed (line %d)" % (node.attr, node.lineno))
        if isinstance(node, ast.Name) and (node.id in BANNED or node.id.startswith("__")):
            return None, ("ast_rejected", "name %r is not allowed (line %d)" % (node.id, node.lineno))
    return tree, None


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    if level or _root(name) not in ALLOWED_IMPORTS:
        raise ImportError("import of %s is not allowed" % name)
    return __import__(name, globals, locals, fromlist, level)


def execute(G0, code):
    """Run `code` on a copy of G0 in this process -> result dict (the executor calls it in a child)."""
    import networkx as nx
    from qcover.refine.kb_diff import check_graph
    t0 = time.monotonic()
    res = dict(status="ok", error=None, traceback=None, stdout="", graph=None, seconds=0.0)
    if code is None or not str(code).strip():
        res.update(status="no_code", error="no python code block in the reply")
        return res
    tree, err = check_code(code)
    if err is not None:
        res.update(status=err[0], error=err[1])
        return res
    out = io.StringIO()

    def _print(*a, **k):
        if out.tell() < STDOUT_MAX:
            k.pop("file", None)
            print(*a, file=out, **k)
    safe = {k: v for k, v in vars(builtins).items() if k not in BANNED and not k.startswith("_")}
    safe.update(print=_print, __import__=_guarded_import, __build_class__=builtins.__build_class__, __name__="agent")
    ns = {"__builtins__": safe, "G": G0.copy(), "nx": nx}
    try:
        exec(compile(tree, "<agent>", "exec"), ns)  # noqa: S102 -- checked code, in a child process
    except Exception as exc:  # noqa: BLE001 -- the agent's error, reported back
        tb = traceback.format_exc().splitlines()
        res.update(status="runtime_error", error="%s: %s" % (type(exc).__name__, exc), traceback="\n".join(tb[-20:]))
    res.update(stdout=out.getvalue()[:STDOUT_MAX], seconds=round(time.monotonic() - t0, 3))
    if res["status"] == "ok":
        G1 = ns.get("G")
        bad = check_graph(G1) if G1 is not None else "the name G is not defined at the end"
        if bad:
            res.update(status="bad_graph", error=bad)
        else:
            res["graph"] = G1
    return res


def _child(conn, G0, code):
    try:
        conn.send(execute(G0, code))
    except Exception as exc:  # noqa: BLE001 -- e.g. a result that does not pickle
        conn.send(dict(status="crashed", error="%s: %s" % (type(exc).__name__, exc), traceback=traceback.format_exc()[-4000:],
                       stdout="", graph=None, seconds=0.0))
    finally:
        conn.close()


def _server(conn, timeout):
    fork = mp.get_context("fork")
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            break
        _cmd, G0, code = msg
        a, b = fork.Pipe(duplex=False)
        p = fork.Process(target=_child, args=(b, G0, code), daemon=True)
        t0 = time.monotonic()
        p.start()
        b.close()
        if a.poll(timeout):
            try:
                res = a.recv()
            except EOFError:
                res = dict(status="crashed", error="the child exited without a result (exit code %s)" % p.exitcode)
        else:
            p.kill()
            res = dict(status="timeout", error="no result within %s seconds" % timeout)
        p.join(5)
        a.close()
        for k, v in (("graph", None), ("stdout", ""), ("traceback", None), ("seconds", 0.0)):
            res.setdefault(k, v)
        res["wall_s"] = round(time.monotonic() - t0, 3)
        conn.send(res)


class Executor:
    def __init__(self, timeout=60):
        import atexit
        self.timeout = timeout
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_server, args=(child, timeout))   # not daemonic: it forks a child per run
        self.proc.start()
        child.close()
        atexit.register(self.close)
        if self.conn.recv() != "ready":
            raise RuntimeError("kb executor did not start")

    def run(self, G0, code):
        self.conn.send(("run", G0, code))
        return self.conn.recv()

    def close(self):
        if self.proc is None:
            return
        try:
            self.conn.send(("stop",))
        except (OSError, BrokenPipeError):
            pass
        self.proc.join(10)
        if self.proc.is_alive():
            self.proc.kill()
        self.proc = None
