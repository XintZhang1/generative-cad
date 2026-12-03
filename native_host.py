"""Private native worker. Only JSON-like decisions, observations and handles cross the boundary."""

from dataclasses import dataclass
from multiprocessing import get_context
from secrets import token_hex
from threading import Event, RLock
from concurrent.futures import CancelledError
from time import monotonic

from cad_decision_loop import diagnostic
from history import DesignError
from native_faults import BackendFault, report_phase


def environment(source):
    if "fixture" in source:
        from passage_environment import PassageEnvironment

        return PassageEnvironment(source["fixture"], source["context"])
    from cad_environment import CadEnvironment
    from plate_import import import_plate, is_plate

    doc = source["document"]
    return CadEnvironment(import_plate(doc) if is_plate(doc) else doc)


def worker(conn, source):
    report_phase.set(lambda name: conn.send(("phase", name)))
    states, parents = {}, {}
    active = "root"
    try:
        while True:
            op, handle, args = conn.recv()
            try:
                if op == "open":
                    env = environment(source)
                    node = env.initial
                    result = (active, env.observe(node))
                    states[active] = node
                elif op in {"apply", "edit"}:
                    parent = states[handle]
                    if op == "edit" and handle != active:
                        raise DesignError("Edit the current CAD revision.")
                    node = getattr(env, op)(parent, args)
                    child = token_hex(12)
                    result = (child, env.observe(node))
                    if op == "edit":
                        states.clear()
                        parents.clear()
                        active = child
                    else:
                        parents[child] = handle
                    states[child] = node
                elif op in {"finish", "inspect"}:
                    node = states[handle]
                    result = (
                        env.finish(node) if op == "finish" else env.inspect(node, args)
                    )
                elif op == "commit":
                    if parents.get(handle) != active:
                        raise DesignError("Only the next checked child can be adopted.")
                    if hasattr(env, "commit"):
                        env.commit(states[handle])
                    states.pop(active)
                    parents.pop(handle)
                    active = handle
                    result = None
                elif op == "discard":
                    if handle != active:
                        raise DesignError("Discard only from the active state.")
                    states = {active: states[active]}
                    parents.clear()
                    if hasattr(env, "discard"):
                        env.discard(states[active])
                    result = None
                else:
                    raise ValueError("Unknown native request.")
                conn.send(("ok", result))
            except BackendFault as exc:
                conn.send(("fault", (exc.component, exc.code, str(exc))))
            except (ImportError, FileNotFoundError) as exc:
                conn.send(
                    (
                        "check",
                        {
                            "source": "installation",
                            "code": "missing_dependency",
                            "detail": str(exc),
                        },
                    )
                )
            except (ValueError, TypeError, KeyError) as exc:
                conn.send(("check", diagnostic(exc)))
            except Exception as exc:
                conn.send(("fault", ("geometry", type(exc).__name__, str(exc))))
    except (EOFError, OSError):
        pass
    finally:
        conn.close()


@dataclass(frozen=True)
class Handle:
    key: str
    observation: dict


class CheckError(DesignError):
    def __init__(self, data):
        self.diagnostic = data
        self.rewind = data.get("revise_committed_index")
        super().__init__(data.get("detail") or data["code"])


class NativeHost:
    def __init__(self, source, *, timeout=150, target=worker):
        ctx = get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=target, args=(child, source), daemon=True)
        self.lock, self.timeout = RLock(), timeout
        self.closing = Event()
        self.process.start()
        child.close()
        try:
            self.initial = Handle(*self.call("open"))
        except BaseException:
            self.close()
            raise

    def call(self, op, state=None, args=None):
        with self.lock:
            if self.closing.is_set():
                raise CancelledError()
            phase = "geometry"
            end = monotonic() + self.timeout
            try:
                self.conn.send((op, state.key if state else None, args))
                while self.conn.poll(max(0.0, end - monotonic())):
                    status, result = self.conn.recv()
                    if status == "phase":
                        phase = result
                    elif status == "ok":
                        return result
                    elif status == "fault":
                        raise BackendFault(*result)
                    else:
                        raise CheckError(result)
            except (EOFError, BrokenPipeError, OSError):
                self.process.join(0.1)
                raise BackendFault(
                    phase,
                    "native_process_exit",
                    f"{op} lost worker, exit={self.process.exitcode}",
                ) from None
            self.closing.set()
            self._terminate()
            raise BackendFault(
                phase, "native_timeout", f"{op} exceeded {self.timeout} seconds."
            )

    def observe(self, state):
        return state.observation

    def apply(self, state, action):
        return Handle(*self.call("apply", state, action))

    def inspect(self, state, action):
        return self.call("inspect", state, action)

    def finish(self, state):
        return self.call("finish", state)

    def edit(self, state, changes):
        return Handle(*self.call("edit", state, changes))

    def commit(self, state):
        self.call("commit", state)

    def discard(self, state):
        self.call("discard", state)

    def _terminate(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(3)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.conn.close()

    def close(self):
        self.closing.set()
        # An already-admitted call reports its result, crash or deadline before we reap the idle worker.
        with self.lock:
            self._terminate()
