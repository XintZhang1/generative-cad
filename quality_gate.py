import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter, sleep
from isolated_gate import clean_env, running_worker
from quality_oracle import native_bytes, native_shape, equivalent


ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "data" / "zero-to-cad" / "cases.jsonl"


def digest(path):
    with path.open("rb") as source:
        result = sha256()
        for line in source:
            result.update(line.replace(b"\r\n", b"\n"))
    return result.hexdigest()


def worker(config):
    target, rows, write, check, log, activecase = config
    target = Path(target).resolve()
    if not (target / "cad_sequence.py").is_file():
        raise RuntimeError(
            "Baseline has no generic CAD interpreter. Compare its legacy feature set separately."
        )
    for entry in tuple(sys.path):
        if not entry or Path(entry).resolve() in (ROOT, target.resolve()):
            sys.path.remove(entry)
    sys.path.insert(0, str(target.resolve()))
    from cad_sequence import replay
    import cadquery as cq

    cq.Workplane("XY").box(1, 1, 1).val().Volume()
    for row in rows:
        key = row["signature"]
        activecase.write_text(key, encoding="ascii")
        start = perf_counter()
        try:
            active = replay(row["document"])
        except Exception as exc:
            outcome = [
                getattr(exc, "status", type(exc).__name__),
                getattr(exc, "index", None),
                getattr(exc, "op", None),
            ]
            with log.open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": key,
                            "status": outcome,
                            "ms": (perf_counter() - start) * 1000,
                        }
                    )
                    + "\n"
                )
            continue
        elapsed = (perf_counter() - start) * 1000
        activecase.write_text(key + ":geometry", encoding="ascii")
        report = {
            "id": key,
            "status": ["ok"],
            "ms": elapsed,
            "equivalent": True,
            "family": row["document"]["history"][-1]["op"],
        }
        shape = active.shape
        if shape is None:
            report["status"] = ["no_shape"]
        else:
            construction = getattr(active, "construction_shape", shape)
            data = native_bytes(construction)
            obj = cq.Shape.cast(shape)
            topology = [
                len(obj.Solids()),
                len(obj.Shells()),
                len(obj.Faces()),
                len(obj.Wires()),
                len(obj.Edges()),
                len(obj.Vertices()),
            ]
            report.update(topology=topology, volume=active.volume, area=obj.Area())
            try:
                if not obj.isValid() or (
                    construction is not shape and not equivalent(construction, shape)
                ):
                    report["equivalent"] = False
                if write:
                    (Path(write) / (key + ".brep")).write_bytes(data)
                if check:
                    baseline = Path(check) / (key + ".brep")
                    if baseline.is_file() and (old := baseline.read_bytes()) != data:
                        report["equivalent"] &= equivalent(
                            native_shape(old), construction
                        )
            except (RuntimeError, ValueError):
                report["equivalent"] = False
        with log.open("a", encoding="utf8") as f:
            f.write(json.dumps(report) + "\n")


def supervise(job):
    target, rows, write, check, scratch = job
    scratch.mkdir()
    active = scratch / "active"
    cases = scratch / "inputs.json"
    log = scratch / "results.jsonl"
    log.touch()
    records = {}
    incomplete = None
    while pending := (list(r for r in rows if r["signature"] not in records)):
        active.unlink(missing_ok=True)
        cases.write_text(json.dumps(pending), encoding="utf8")
        cmd = [
            sys.executable,
            __file__,
            "batch",
            "--target",
            str(target),
            "--corpus",
            str(cases),
            "--out",
            str(scratch),
        ]
        for flag, value in (("--write", write), ("--check", check)):
            if value:
                cmd.extend([flag, str(value)])
        with (
            (scratch / "worker.log").open("ab") as output,
            running_worker(
                cmd, stdout=output, stderr=output, env=clean_env()
            ) as process,
        ):
            start = perf_counter()
            seen = None
            timed_out = False
            while process.poll() is None:
                sleep(0.1)
                if active.exists():
                    key = active.read_text(encoding="ascii")
                    if key and seen != key:
                        seen = key
                        start = perf_counter()
                if perf_counter() - start > float(
                    os.environ.get("CAD_CASE_TIMEOUT", "90")
                ):
                    timed_out = True
                    break
        records = {
            r["id"]: r
            for r in (
                json.loads(s) for s in log.read_text(encoding="utf8").splitlines()
            )
        }
        if timed_out or process.returncode:
            marker = active.read_text(encoding="ascii") if active.exists() else ""
            key, _, phase = marker.partition(":")
            if (
                key not in {r["signature"] for r in pending}
                or key in records
                or (not timed_out and 0 < process.returncode < 128)
            ):
                raise RuntimeError(
                    (scratch / "worker.log").read_text(
                        encoding="utf8", errors="replace"
                    )[-1500:]
                )
            reason = "timeout" if timed_out else "native_crash"
            record = {
                "id": key,
                "status": ["geometry_" + reason if phase else reason],
                "ms": (perf_counter() - start) * 1000,
            }
            with log.open("a", encoding="utf8") as f:
                f.write(json.dumps(record) + "\n")
            records[key] = record
        elif len(records) != len(rows):
            # A worker may exit cleanly before logging its final case. Resume
            # from confirmed records once and retain a failure for a repeat.
            marker = active.read_text(encoding="ascii") if active.exists() else ""
            progress = (len(records), marker)
            if progress == incomplete:
                raise RuntimeError(
                    f"CAD worker twice exited without progress at {marker}."
                )
            incomplete = progress
    return [records[row["signature"]] for row in rows]


def run(target, corpus, out, limit, workers, write=None, check=None):
    rows = sorted(
        (json.loads(s) for s in corpus.open(encoding="utf8")),
        key=lambda x: x["signature"],
    )
    rows = [r for r in rows if r["split"] == "test"]
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No held-out cases.")
    if write:
        Path(write).mkdir(exist_ok=True, parents=True)
    chunks = [rows[i::workers] for i in range(workers)]
    with (
        tempfile.TemporaryDirectory(dir=out.parent) as tmp,
        ThreadPoolExecutor(workers) as pool,
    ):
        jobs = [
            (target, chunk, write, check, Path(tmp) / str(i))
            for i, chunk in enumerate(chunks)
            if chunk
        ]
        records = [row for group in pool.map(supervise, jobs) for row in group]
    out.write_text(json.dumps(records, separators=(",", ":")), encoding="utf8")
    return records


def evaluate(base, candidate):
    old = {r["id"]: r for r in base}
    if set(old) != {r["id"] for r in candidate}:
        raise ValueError("Regression case identities changed.")
    bad = []
    ratios = defaultdict(dict)
    for row in candidate:
        prior = old[row["id"]]
        if prior["status"] == ["ok"]:
            if (
                row["status"] != ["ok"]
                or prior["topology"] != row.get("topology")
                or not row.get("equivalent")
                or not all(
                    math.isclose(prior[k], row[k], rel_tol=1e-8, abs_tol=1e-12)
                    for k in ("area", "volume")
                )
            ):
                bad.append(row["id"])
            else:
                ratio = row["ms"] / max(prior["ms"], 0.001)
                ratios["all"][row["id"]] = ratio
                ratios[row["family"]][row["id"]] = ratio
        elif row["status"] != ["ok"] and row["status"] != prior["status"]:
            bad.append(row["id"])
    if not ratios["all"]:
        raise ValueError("No comparable passing CAD cases.")
    return bad, ratios


def quantile(data, f):
    return sorted(data)[min(len(data) - 1, int(f * (len(data) - 1)))]


def check_holdout(rows, fixture, corpus_hash):
    identities = sha256("\n".join(sorted(r["id"] for r in rows)).encode()).hexdigest()
    frozen = (
        fixture["corpus_sha256"] == corpus_hash
        and fixture["test_ids_sha256"] == identities
    )
    breaks = [
        r["id"]
        for r in rows
        if (
            r["status"] != ["ok"]
            and r["status"] != fixture["expected_failures"].get(r["id"])
        )
        or (r["status"] == ["ok"] and r.get("equivalent") is not True)
    ]
    return frozen, breaks


def compare(base, head, corpus, out, limit=0, workers=2):
    out.mkdir(parents=True, exist_ok=True)
    import shutil

    pinned = out / "input-corpus.jsonl"
    if corpus.resolve() != pinned.resolve():
        shutil.copyfile(corpus, pinned)
    corpus = pinned
    if not (base / "cad_sequence.py").exists():
        from legacy_gate import compare as compare_legacy

        models = Path(os.environ.get("CAD_MODEL_DIR", ROOT / "models"))
        legacy = compare_legacy(base, head, models, out / "legacy")
        raw = out / "candidate-holdout.json"
        rows = run(head, corpus, raw, limit, workers)
        counts = Counter(r["status"][0] for r in rows)
        fixture = json.loads((ROOT / "quality/holdout.json").read_text(encoding="utf8"))
        frozen, breaks = check_holdout(rows, fixture, digest(corpus))
        report = {
            "base_capability": "legacy_only",
            "new_interpreter_paired": False,
            "corpus_sha256": digest(corpus),
            "cases": len(rows),
            "status_counts": dict(counts),
            "legacy": legacy,
            "frozen_set_verified": frozen,
            "regressions": breaks,
            "passed": bool(legacy["passed"] and frozen and not breaks),
        }
        (out / "gate.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        return report

    def measure(target, idx, write=None, check=None):
        destination = out / (idx + ".json")
        cmd = [
            sys.executable,
            __file__,
            "measure",
            "--target",
            str(target),
            "--corpus",
            str(corpus),
            "--out",
            str(destination),
            "--limit",
            str(limit),
            "--workers",
            str(workers),
        ]
        for flag, val in (("--write", write), ("--check", check)):
            if val:
                cmd.extend([flag, str(val)])
        subprocess.run(cmd, check=True, timeout=3 * 3600, env=clean_env())
        return json.loads(destination.read_text(encoding="utf8"))

    with tempfile.TemporaryDirectory(dir=out) as shapes:
        a = measure(base, "base-a", write=shapes)
        b = measure(head, "head-a", check=shapes)
        b2 = measure(head, "head-b", check=shapes)
        a2 = measure(base, "base-b", check=shapes)
    bad, ratios = evaluate(a, b)
    bad2, ratios2 = evaluate(a2, b2)
    control_errors, noise = evaluate(a, a2)
    errors = sorted(set(bad + bad2 + control_errors))
    metrics = {}
    slow = []
    rng = random.Random(1701)
    for group, first in ratios.items():
        second = ratios2.get(group, {})
        controls = noise.get(group, {})
        shared = sorted(first.keys() & second.keys() & controls.keys())
        if not shared:
            slow.append([group, "no_paired_measurements"])
            continue
        paired = [math.sqrt(first[k] * second[k]) for k in shared]
        reference = [controls[k] for k in shared]
        jitter = median(abs(math.log(x)) for x in reference)
        bounds = {}
        for stat in (0.5, 0.95):
            observed = quantile(paired, stat)
            lower = quantile(
                [
                    quantile(rng.choices(paired, k=len(paired)), stat)
                    for _ in range(150)
                ],
                0.025,
            )
            budget = (
                math.exp(jitter)
                if stat == 0.5
                else math.exp(quantile([abs(math.log(x)) for x in reference], 0.95))
            )
            bounds[str(stat)] = {
                "ratio": observed,
                "lower95": lower,
                "control_noise_ratio": budget,
            }
            if lower > budget:
                slow.append([group, stat])
        metrics[group] = bounds
    report = {
        "corpus_sha256": digest(corpus),
        "cases": len(a),
        "base_pass": sum(x["status"] == ["ok"] for x in a),
        "candidate_pass": sum(x["status"] == ["ok"] for x in b),
        "geometry_regressions": errors,
        "performance_regressions": slow,
        "timing": metrics,
        "passed": not errors and not slow,
    }
    (out / "gate.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("measure", "compare", "batch"))
    p.add_argument("--target", type=Path, default=ROOT)
    p.add_argument("--base", type=Path)
    p.add_argument("--corpus", type=Path, default=PUBLIC)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--write", type=Path)
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    if a.action == "batch":
        worker(
            (
                a.target,
                json.loads(a.corpus.read_text(encoding="utf8")),
                a.write,
                a.check,
                a.out / "results.jsonl",
                a.out / "active",
            )
        )
    elif a.action == "measure":
        rows = run(a.target, a.corpus, a.out, a.limit, a.workers, a.write, a.check)
        print(
            "CAD replay",
            len(rows),
            dict(Counter(r["status"][0] for r in rows)),
            flush=True,
        )
    else:
        if not a.base:
            p.error("--base is required")
        report = compare(a.base, a.target, a.corpus, a.out, a.limit, a.workers)
        print("Gate", report["passed"], "cases", report["cases"])
        sys.exit(not report["passed"])
