"""Replay accepted cases in an independent native worker, without a model call."""

from math import isclose
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

from native_host import NativeHost
from case_store import case_identity
from environment_codec import digest


def source_signature(source):
    if "fixture" in source:
        return digest([source.get(k) for k in ("fixture", "work_order", "context")])
    doc = source["document"]
    if not isinstance(doc, dict):
        return digest(doc)
    fields = ("context", "history", "bindings", "quantities", "relations", "units", "step_stock", "source_transition", "mount")
    return digest([doc.get(k) for k in fields])


@lru_cache(maxsize=1)
def published_certificates():
    records = json.loads((Path(__file__).parent / "quality/live_checks.json").read_bytes())
    return ({r["case_id"]: r.get("certificate") for r in records["runs"]},
            {r["reference_source_sha256"]: r["work_order"] for r in records["runs"] if "reference_source_sha256" in r})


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


def verify_case(record, *, published=False):
    start = perf_counter()
    if (
        record.get("schema") != "cad-case/1"
        or record.get("finish", {}).get("decision", {}).get("kind") != "finish"
    ):
        raise ValueError("Expected an accepted and finished CAD case.")
    if case_identity(record) != record.get("id"):
        raise ValueError("Case content does not match its identity.")
    certificate = record.get("certification")
    registry, sources = published_certificates()
    if published and record["id"] not in registry:
        raise ValueError("Case ID is absent from the published registry.")
    registered = registry.get(record["id"])
    if registered is not None and certificate != registered:
        raise ValueError("The published work-order certificate is missing or differs from the registry.")
    declared = record["source"].get("reference_work_order") or sources.get(source_signature(record["source"]))
    edited = any(e["kind"] == "designer_edit" for e in record["events"])
    if declared is not None and not edited and (not isinstance(certificate, dict) or certificate.get("work_order") != declared):
        raise ValueError("The declared reference work order requires its independent certificate.")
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
        proof = host.finish(node)
        if not agrees(proof, record["proof"]):
            raise ValueError("Final native witness differs.")
        if certificate is not None:
            from quality.work_orders import certify

            if not agrees(certify(certificate["work_order"], record, proof), certificate):
                raise ValueError("Recomputed drawing certificate differs.")
        return {
            "case_id": record["id"],
            "verified": True,
            "assurance": "work_order_certified" if certificate is not None else "native_replay",
            "accepted_steps": accepted,
            "elapsed_s": perf_counter() - start,
        }
    finally:
        host.close()
