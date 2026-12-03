"""Replay accepted cases in an independent native worker, without a model call."""

from math import isclose
from time import perf_counter

from native_host import NativeHost


def agrees(actual, recorded):
    if type(actual) is not type(recorded):
        return False
    if isinstance(actual, dict):
        return actual.keys() == recorded.keys() and all(
            agrees(actual[k], v) for k, v in recorded.items()
        )
    if isinstance(actual, list):
        return len(actual) == len(recorded) and all(
            agrees(a, b) for a, b in zip(actual, recorded)
        )
    if isinstance(actual, float):
        return isclose(actual, recorded, rel_tol=1e-9, abs_tol=0.0)
    return actual == recorded


def verify_case(record):
    start = perf_counter()
    if (
        record.get("schema") != "cad-case/1"
        or record.get("finish", {}).get("decision", {}).get("kind") != "finish"
    ):
        raise ValueError("Expected an accepted and finished CAD case.")
    host = NativeHost(record["source"])
    try:
        node = host.initial
        accepted = 0
        for row in record["events"]:
            if row["kind"] == "designer_edit":
                node = host.edit(node, row["changes"])
            elif row["kind"] == "accepted":
                node = host.apply(node, row["decision"])
                if not agrees(host.observe(node), row["environment_checks"]):
                    raise ValueError(
                        f"Native observation differs at revision {row['revision']}."
                    )
                host.commit(node)
                accepted += 1
        final = host.observe(node)
        if not accepted or not all(
            key in record["final"] and agrees(value, record["final"][key])
            for key, value in final.items()
        ):
            raise ValueError("Final committed CAD environment differs.")
        if not agrees(host.finish(node), record["proof"]):
            raise ValueError("Final native witness differs.")
        return {
            "case_id": record["id"],
            "verified": True,
            "accepted_steps": accepted,
            "elapsed_s": perf_counter() - start,
        }
    finally:
        host.close()
