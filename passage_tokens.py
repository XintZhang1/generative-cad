"""Encode measured pipe crossing references for the sequence compiler."""


def observed(task, kernel, history):
    return ["TASK", *task, "KERNEL", *kernel, "HISTORY", *history]


def events(history):
    return [token for action in history for token in ["EVENT", *action]]


def penetration_context(*, routes, hosts, requested_route, requested_host, history,
                        allowance=None, through=True):
    """Interface for both synthetic straight runs and real CAD kernel observations."""
    task = ["passage", "ROUTE." + requested_route, "HOST." + requested_host,
            "INTENT.through" if through else "INTENT.inspect"]
    state = []
    for route in routes:
        state += ["ROUTE", "ROLE." + route["role"], route["ref"], "OUTER_DIAMETER", route["od"]]
        for host_ref in route["crosses"]:
            state += ["CROSSES", host_ref]
        state.append("END_ROUTE")
    for host in hosts:
        state += ["HOST", "ROLE." + host["role"], host["ref"]]
    state += ["DIAMETRAL_ALLOWANCE", allowance or "UNBOUND"]
    return observed(task, state, events(history))
