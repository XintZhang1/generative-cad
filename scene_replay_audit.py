"""Replay recorded scene proposals in source/attempt order and test uniform resizing."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from cad_sequence import DIALECT, canonical
from design_context import model_context
from scene_benchmark import scenes, score
from scene_brief import prepare_brief
from scene_generation import compile_proposal, dump, kernel_job, source_manifest


SCALE = 1.25
ARTIFACTS = ("document.json", "predicted.step", "predicted.gcad", "predicted.png")


def read(path):
    return json.loads(path.read_bytes())


def compiler_provenance(source, current):
    original = None
    reason = None
    try:
        report = read(source / "result.json")
        recorded = report.get("source_sha256") if isinstance(report, dict) else None
        if isinstance(recorded, dict) and recorded:
            original = recorded
        else:
            reason = "No source_sha256 manifest recorded in the original result.json."
    except (OSError, ValueError) as exc:
        reason = f"Original result.json unavailable ({type(exc).__name__})."
    files = {}
    for name in sorted(current.keys() | (original or {}).keys()):
        old = (original or {}).get(name)
        new = current.get(name)
        if old is None:
            status = "original_unavailable"
        elif not isinstance(old, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", old):
            status = "original_invalid"
        elif new is None:
            status = "current_unavailable"
        else:
            status = "unchanged" if new == old.lower() else "changed"
        files[name] = status
    complete = bool(files) and all(
        v in ("changed", "unchanged") for v in files.values()
    )
    return {
        "original_source_sha256": original,
        "current_source_sha256": current,
        "files": files,
        "original_status": "unavailable" if original is None else "recorded",
        "unavailable_reason": reason,
        "complete": complete,
    }


def request_comparison(path, prepared_task, legacy_task):
    comparison = {
        "recorded_task": None,
        "prepared_task": prepared_task,
        "recorded_model": None,
        "request_sha256": None,
        "status": "unavailable",
    }
    try:
        raw = path.read_bytes()
        comparison["request_sha256"] = sha256(raw).hexdigest()
        request = json.loads(raw)
        comparison["recorded_model"] = request["model"]
        task = request["payload"]["task"]
        if not isinstance(task, str):
            raise ValueError("Recorded task is not text.")
    except OSError as exc:
        comparison["diagnostic"] = (
            f"Original request.json unavailable ({type(exc).__name__})."
        )
        return comparison
    except (ValueError, TypeError, KeyError) as exc:
        comparison["diagnostic"] = str(exc)
        return comparison
    comparison["recorded_task"] = task
    if task == prepared_task:
        comparison["status"] = "matches_prepared"
    elif task == legacy_task:
        comparison["status"] = "matches_legacy_only"
    else:
        comparison["status"] = "mismatch"
    return comparison


def source_rows(root):
    manifest = root / "summary.json"
    rows = {}
    if manifest.is_file():
        for row in read(manifest)["results"]:
            if row["case"] in rows:
                raise ValueError(f"Duplicate case in {manifest}: {row['case']}")
            rows[row["case"]] = row
    for path in sorted(root.glob("*/case_result.json")):
        row = read(path)
        case_id = path.parent.name
        if row["case"] != case_id or (case_id in rows and rows[case_id] != row):
            raise ValueError(f"Case record disagrees with its source at {path}")
        rows[case_id] = row
    if not root.is_dir():
        raise ValueError(f"Missing trial directory: {root}")
    return rows


def run_folder(root, row):
    base = root / row["case"]
    leaf = re.split(r"[\\/]", row["directory"].rstrip("/\\"))[-1]
    folder = base / leaf
    if not leaf or folder.resolve().parent != base.resolve() or not folder.is_dir():
        raise ValueError(f"Invalid source run directory for {row['case']}: {folder}")
    return folder


def native_worker(folder):
    import cadquery as cq

    # Replay failures belong to this offline audit and must not start maintenance.
    kernel_job(folder)
    if read(folder / "kernel.json")["status"] == "executed":
        try:
            shape = cq.importers.importStep(str(folder / "predicted.step")).val()
            geometry = score(read(folder / "case.json"), shape)
        except Exception as exc:
            geometry = {"passed": False, "checks": {}, "error": str(exc)}
        dump(folder / "geometry.json", geometry)


def execute(folder, doc, case):
    dump(folder / "document.json", doc)
    dump(folder / "case.json", case)
    try:
        worker = subprocess.run(
            [sys.executable, __file__, "--worker", str(folder)],
            capture_output=True,
            env={
                **os.environ,
                "CAD_REPLAY_JOURNAL": str(folder),
                "CAD_BACKGROUND": "0",
                "CAD_STATE_DIR": str(folder / "audit-state"),
            },
            timeout=150,
        )
        failure = f"Native audit worker exited with code {worker.returncode}."
    except subprocess.TimeoutExpired:
        failure = "Native audit worker timed out."
    status_file = folder / "kernel.json"
    result = (
        read(status_file)
        if status_file.is_file()
        else {"status": "invalid", "diagnostic": failure}
    )
    geometry = None
    if result["status"] == "executed":
        path = folder / "geometry.json"
        geometry = (
            read(path)
            if path.is_file()
            else {"passed": False, "checks": {}, "error": failure}
        )
    return result, geometry


def scaled_trial(folder, doc, case, volume, geometry):
    resized = {name: length * SCALE for name, length in case["dimensions"].items()}
    scaled = deepcopy(doc)
    scaled["bindings"].update(resized)
    folder.mkdir()
    native, measured = execute(folder, scaled, {**case, "dimensions": resized})
    result = {
        "factor": SCALE,
        "expected_volume_ratio": SCALE**3,
        "dimensions_m": resized,
        **native,
        "passed": False,
    }
    if native["status"] == "executed":
        ratio = native["volume_m3"] / volume
        same_volume = math.isclose(ratio, SCALE**3, rel_tol=1e-6)
        before = {k: check["passed"] for k, check in geometry["checks"].items()}
        after = {k: check["passed"] for k, check in measured["checks"].items()}
        changed = sorted(
            k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
        )
        same_checks = (
            bool(before)
            and bool(after)
            and not changed
            and "error" not in geometry
            and "error" not in measured
        )
        result.update(
            volume_ratio=ratio,
            volume_ratio_passed=same_volume,
            geometry=measured,
            changed_checks=changed,
            same_semantic_outcomes=same_checks,
            passed=same_volume and same_checks,
        )
    dump(folder / "result.json", result)
    return result


def audit_case(root, original, target):
    started = time.monotonic()
    case_id = original["case"]
    source = run_folder(root, original)
    case = {
        "id": case_id,
        "brief": original["brief"],
        "dimensions": original["dimensions_m"],
    }
    doc = dict(
        dialect=DIALECT,
        units="m",
        history=[],
        context=case["brief"],
        bindings=case["dimensions"],
        quantities=dict.fromkeys(case["dimensions"], "length"),
    )
    folder = target / case_id / "replay"
    folder.mkdir(parents=True)
    authored, prepared_task = prepare_brief(canonical(doc, keep_edits=True))
    legacy_task = model_context(case["brief"])
    row = {k: original[k] for k in ("case", "brief", "dimensions_m", "model", "mode")}
    row.update(
        directory=str(folder),
        source_root=str(root),
        source_run=source.name,
        kind="offline_proposal_replay",
        compiler_provenance=compiler_provenance(source, source_manifest()),
        stop="failed",
        attempts=[],
    )
    for i, old in enumerate(original["attempts"], 1):
        raw_dir = source / f"attempt-{i}"
        path = raw_dir / "proposal.json"
        attempt = {"source_attempt": i, "source_status": old["status"]}
        comparison = request_comparison(
            raw_dir / "request.json", prepared_task, legacy_task
        )
        attempt["request_task"] = comparison
        row["attempts"].append(attempt)
        if not path.is_file() and not old.get("proposal_sha256"):
            attempt.update(
                status="no_proposal",
                diagnostic=old.get("diagnostic", "No recorded proposal."),
            )
            continue
        work = folder / f"attempt-{i}"
        work.mkdir()
        try:
            raw = path.read_bytes()
            digest = sha256(raw).hexdigest()
            if digest != old.get("proposal_sha256"):
                raise ValueError(
                    "Proposal SHA-256 differs from the original trial record."
                )
            if comparison["status"] == "unavailable":
                raise ValueError(
                    f"Original request unavailable: {comparison['diagnostic']}"
                )
            if (
                comparison["recorded_model"] != row["model"]
                or comparison["status"] == "mismatch"
            ):
                raise ValueError(
                    "The source request model or design brief disagrees with the case row."
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            attempt.update(status="source_error", diagnostic=str(exc))
            break
        (work / "proposal.json").write_bytes(raw)
        attempt["proposal_sha256"] = digest
        try:
            replay_doc = (
                doc if comparison["status"] == "matches_legacy_only" else authored
            )
            candidate = compile_proposal(replay_doc, json.loads(raw))
            native, geometry = execute(work, candidate, case)
        except (ValueError, TypeError, KeyError) as exc:
            native = {"status": "invalid", "diagnostic": str(exc)}
        attempt.update(native)
        if native["status"] != "executed":
            continue
        ops = [op["op"] for op in candidate["history"]]
        row.update(
            stop="executed",
            accepted_source_attempt=i,
            accepted_proposal_sha256=digest,
            geometry=geometry,
            operations=ops,
            relations=len(candidate["relations"]),
            operation_order_sha256=sha256(json.dumps(ops).encode()).hexdigest(),
        )
        for name in ARTIFACTS:
            if name == "predicted.png" and not (work / name).exists():
                continue
            (work / name).replace(folder / name)
        row["scale_test"] = scaled_trial(
            folder / "scaled", candidate, case, native["volume_m3"], geometry
        )
        break
    if row["stop"] != "executed":
        row["error"] = "No source proposal executed."
        row["scale_test"] = {
            "status": "not_run",
            "reason": row["error"],
            "factor": SCALE,
        }
    row["elapsed_s"] = round(time.monotonic() - started, 2)
    dump(folder / "result.json", row)
    dump(folder.parent / "case_result.json", row)
    print(
        case_id,
        row["stop"],
        "source attempt",
        row.get("accepted_source_attempt"),
        "semantic",
        row.get("geometry", {}).get("passed"),
        "scale",
        row["scale_test"].get("passed"),
        flush=True,
    )
    return row


def audit(sources, target, selected=None):
    sources = [Path(root).resolve() for root in sources]
    target = Path(target).resolve()
    if any(
        target == source or source in target.parents or target in source.parents
        for source in sources
    ):
        raise ValueError("Choose a separate output directory outside the source trees.")
    indexed = [(root, source_rows(root)) for root in sources]
    available = set().union(*(rows.keys() for _, rows in indexed))
    if selected and set(selected) - available:
        raise ValueError(f"No case record for: {sorted(set(selected) - available)}")
    requested = set(selected or available)
    known = [c["id"] for c in scenes()]
    if not requested or requested - set(known):
        raise ValueError("No recognized recorded scene cases selected.")
    target.mkdir(parents=True, exist_ok=False)
    rows = []
    for case_id in known:
        if case_id not in requested:
            continue
        options = [
            (root, records[case_id]) for root, records in indexed if case_id in records
        ]
        root, original = next(
            (
                (r, row)
                for r, row in options
                if any(a.get("proposal_sha256") for a in row["attempts"])
            ),
            options[0],
        )
        rows.append(audit_case(root, original, target))
    modes = {r["mode"] for r in rows}
    report = {
        "kind": "offline_proposal_replay",
        "sources": [str(root) for root in sources],
        "mode": next(iter(modes)) if len(modes) == 1 else "mixed",
        "cases": len(rows),
        "executed": sum(r["stop"] == "executed" for r in rows),
        "first_attempt_executed": sum(
            r.get("accepted_source_attempt") == 1 for r in rows
        ),
        "geometry_passed": sum(
            r.get("geometry", {}).get("passed", False) for r in rows
        ),
        "scale_consistent": sum(r["scale_test"].get("passed", False) for r in rows),
        "scaled_geometry_passed": sum(
            r["scale_test"].get("geometry", {}).get("passed", False) for r in rows
        ),
        "results": rows,
    }
    dump(target / "summary.json", report)
    return report


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        native_worker(Path(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--source",
            type=Path,
            required=True,
            action="append",
            help="Trial root, in priority order",
        )
        parser.add_argument(
            "--out", type=Path, required=True, help="New output directory"
        )
        parser.add_argument(
            "--case", action="append", choices=[c["id"] for c in scenes()]
        )
        args = parser.parse_args()
        summary = audit(args.source, args.out, args.case)
        print({k: v for k, v in summary.items() if k not in ("sources", "results")})
