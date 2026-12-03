"""Identify backend invariants and attribute hard process failures to the active component."""

from contextlib import contextmanager
from contextvars import ContextVar


report_phase = ContextVar("report_phase", default=None)
active_component = ContextVar("active_component", default="geometry")


class BackendFault(RuntimeError):
    def __init__(self, component, code, detail):
        self.component, self.code = component, code
        super().__init__(detail)


@contextmanager
def component(name):
    previous = active_component.get()
    token = active_component.set(name)
    callback = report_phase.get()
    if callback:
        callback(name)
    try:
        yield
    except (ArithmeticError, AssertionError, SystemError, RuntimeError) as exc:
        if isinstance(exc, BackendFault):
            raise
        raise BackendFault(name, type(exc).__name__, str(exc)) from exc
    finally:
        active_component.reset(token)
        if callback:
            callback(previous)
