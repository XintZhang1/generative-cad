"""Embed the engineering session in a site's own application and ASGI host."""

from .providers import ChatCompletions, SolverRegistry
from .session import EngineeringSession


def open_project(work_order, *, model_url, model_id, geometry, solver_adapter=None, api_key=None,
                 json_mode=False, verification=None, sggcs_runtime=None, sggcs_bridge=None,
                 thinking_control="server", **session_limits):
    solver = SolverRegistry()
    if sggcs_runtime is not None:
        if solver_adapter is not None:
            raise ValueError("Choose one constraint provider")
        from .sggcs import SGGCS
        solver_adapter = SGGCS(sggcs_runtime, executable=sggcs_bridge)
    if solver_adapter is not None:
        solver.register(solver_adapter)
    model = ChatCompletions(model_url, model_id, api_key=api_key, json_mode=json_mode, thinking_control=thinking_control)
    return EngineeringSession(model, geometry, work_order, solver=solver, verify=verification, **session_limits)
