"""Embed the engineering session in a site's own application and ASGI host."""

from .providers import ChatCompletions, SolverRegistry
from .session import EngineeringSession


def open_project(work_order, *, model_url, model_id, geometry, solver_adapter=None, api_key=None,
                 json_mode=False, verification=None, **session_limits):
    solver = SolverRegistry()
    if solver_adapter is not None:
        solver.register(solver_adapter)
    model = ChatCompletions(model_url, model_id, api_key=api_key, json_mode=json_mode)
    return EngineeringSession(model, geometry, work_order, solver=solver, verify=verification, **session_limits)
