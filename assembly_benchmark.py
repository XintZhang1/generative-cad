"""Exercise the mounting recommender on public CAD histories and generated task pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import random
import sys
import tarfile
from time import monotonic, sleep
import zipfile

ROOT = Path(__file__).resolve().parent


def source_cases(source, count):
    if source == "zero":
        rows = (
            json.loads(s)
            for s in (ROOT / "data/zero-to-cad/cases.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        )
        return sorted(
            (r for r in rows if r["split"] == "test"), key=lambda r: r["signature"]
        )[:count]
    if source == "fusion":
        rows = (
            json.loads(s)
            for s in (ROOT / "data/public/fusion_symbols.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        )
        return [
            {"id": r["id"], "timeline": r["marks"][-1]["timeline"]}
            for r in sorted(
                (r for r in rows if r["split"] == "test"), key=lambda r: r["id"]
            )[:count]
        ]
    cases = []
    with tarfile.open(ROOT / "data/public/deepcad.tar.gz", "r:gz") as archive:
        split = set(
            json.load(archive.extractfile("data/train_val_test_split.json"))["test"]
        )
        with tarfile.open(
            fileobj=archive.extractfile("data/cad_json.tar.gz"), mode="r|gz"
        ) as inner:
            for item in inner:
                key = "/".join(PurePosixPath(item.name).with_suffix("").parts[-2:])
                if item.name.endswith(".json") and key in split:
                    cases.append(
                        {"id": key, "document": json.load(inner.extractfile(item))}
                    )
                    if len(cases) == count:
                        break
    return cases


def deepcad_face(sketch, region):
    import cadquery as cq
    from history import DesignError
    from local_topology import GEOMETRIC_MM
    from public_geometry import region_face

    loops = region["loops"]
    if len(loops) == 1:
        return region_face(sketch, {"loops": [{**loops[0], "is_outer": True}]})
    if not loops:
        raise DesignError("empty DeepCAD region")
    disks = [
        cq.Shape.cast(region_face(sketch, {"loops": [{**loop, "is_outer": True}]})[0])
        for loop in loops
    ]
    outer = max(range(len(disks)), key=lambda i: disks[i].Area())
    for i, inner in enumerate(disks):
        if i != outer and inner.Area() - disks[outer].intersect(
            inner
        ).Area() > GEOMETRIC_MM * sum(edge.Length() for edge in inner.Edges()):
            raise DesignError("disconnected DeepCAD profile region")
    return region_face(
        sketch,
        {"loops": [{**loop, "is_outer": i == outer} for i, loop in enumerate(loops)]},
    )


def directed_prism(face, normal, direction, magnitude_mm):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    if direction not in ("FORWARD", "REVERSE") or magnitude_mm <= 0:
        raise ValueError("Expected a positive one-sided extrusion length")
    distance = magnitude_mm if direction == "FORWARD" else -magnitude_mm
    return BRepPrimAPI_MakePrism(face, gp_Vec(*(normal * distance))).Shape()


def deepcad_solid(doc):
    import cadquery as cq
    from fusion import ext_tokens
    from kernel import solid_volume

    sketches = {}
    body = None
    for event in doc["sequence"]:
        obj = doc["entities"][event["entity"]]
        if obj["type"] == "Sketch":
            sketches[event["entity"]] = obj
            continue
        if obj["type"] != "ExtrudeFeature":
            raise ValueError("unsupported_prefix")
        cmd = ext_tokens(obj, sketches)
        if (
            len(cmd) != 7
            or cmd[4] not in ("FORWARD", "REVERSE")
            or cmd[5] != "NEW_LENGTH"
        ):
            raise ValueError("unsupported_extrude")
        ref = obj["profiles"][0]
        sk = sketches[ref["sketch"]]
        face, normal = deepcad_face(sk, sk["profiles"][ref["profile"]])
        magnitude_mm = abs(obj["extent_one"]["distance"]["value"]) * 10
        tool = cq.Shape.cast(directed_prism(face, normal, cmd[4], magnitude_mm))
        mode = cmd[3]
        if mode == "NEW_BODY" and body is None:
            body = tool
        elif body is None or mode == "NEW_BODY":
            raise ValueError("unsupported_body_sequence")
        else:
            operation = {
                "JOIN": body.fuse,
                "CUT": body.cut,
                "INTERSECT": body.intersect,
            }[mode]
            body = operation(tool).clean()
        solid_volume(body.wrapped)
    if body is None:
        raise ValueError("no_extrude")
    return body


def public_shape(source, row, archive):
    import cadquery as cq
    from cad_sequence import replay
    from public_geometry import step_bytes

    if source == "zero":
        result = replay(row["document"]).construction_shape
        if result is None:
            raise ValueError("no_solid")
        return cq.Shape.cast(result)
    if source == "fusion":
        path = f"r1.0.1/reconstruction/{row['id']}_{row['timeline']:04}.step"
        return cq.Shape.cast(step_bytes(archive.read(path)))
    return deepcad_solid(row["document"])


def trial(body):
    import cadquery as cq
    import numpy as np
    from assembly_constraints import (
        InterfaceError,
        opening,
        pair,
        propose_mates,
        selected_pair,
    )

    if not body.isValid() or len(body.Solids()) != 1:
        return {"status": "not_one_valid_solid"}
    rejected = []
    for face in sorted(body.Faces(), key=lambda f: -f.Area()):
        if face.geomType() != "PLANE" or len(face.innerWires()) != 2:
            continue
        try:
            a, b = (opening(w) for w in face.innerWires())
            delta = b.center - a.center
            datum = np.eye(3)[np.abs(delta).argmax()]
            moving = pair(face, datum, moving=True)
        except InterfaceError:
            continue
        radius = min(p.radius for p in moving.ports)
        length = moving.pitch + 6 * radius
        jig = (
            cq.Workplane()
            .rect(length, 6 * radius)
            .extrude(radius)
            .faces(">Z")
            .workplane()
            .pushPoints([(-moving.pitch / 2, 0), (moving.pitch / 2, 0)])
            .hole(2 * radius)
            .val()
        )
        fixed = selected_pair(jig, ">Z", [1, 0, 0])
        try:
            receipt, _ = propose_mates(jig, fixed, body, moving, radius)
        except InterfaceError as exc:
            rejected.append(str(exc))
            continue
        return {
            "status": "verified",
            "dof": receipt["pose_dof"],
            "profile": receipt["profile"],
            "constraints": [v["op"] for v in receipt["constraints"]],
        }
    if rejected:
        return {
            "status": "mate_rejected",
            "reason": rejected[0],
            "rejected_seats": len(rejected),
        }
    return {"status": "no_supported_seat"}


def synthetic(families, seed, out):
    from copy import deepcopy
    from assembly_recommend import recommendations
    from cad_sequence import replay

    baseline = json.loads(
        (ROOT / "examples/bicycle_mount.json").read_text(encoding="utf8")
    )
    baseline.pop("scene")
    rng = random.Random(seed)
    rows = []
    data = out / "synthetic.jsonl"
    with data.open("w", encoding="utf8") as examples:
        for i in range(families):
            pitch = rng.uniform(0.040, 0.082)
            bore = rng.uniform(0.004, 0.008)
            span = rng.uniform(0.007, 0.019)
            for variant in (
                "fixed",
                "slide",
                "open",
                "lock",
                "wrong_pitch",
                "oversize",
            ):
                doc = deepcopy(baseline)
                b = doc["bindings"]
                b.update(
                    frame_pitch=pitch,
                    diameter=bore,
                    pin_diameter=bore * 0.8,
                    travel=span,
                    length=pitch + span + 4 * bore,
                    width=4 * bore,
                    pad_width=3 * bore,
                )
                doc["context"] = {
                    "fixed": "自行车附件必须固定定位。",
                    "slide": "试装时沿下管连续调位。",
                    "open": "设计一辆自行车。",
                    "lock": "试装时沿下管连续调位，随后锁定所选位置。",
                    "wrong_pitch": "自行车附件固定定位。",
                    "oversize": "自行车附件固定定位。",
                }[variant]
                if variant == "lock":
                    b["position"] = span / 4
                    doc["quantities"]["position"] = "length"
                    doc["mount"]["lock_offset"] = "$position"
                if variant == "wrong_pitch":
                    doc["relations"].pop("part_pitch")
                    b["part_pitch"] = pitch + span / 3
                if variant == "oversize":
                    b["pin_diameter"] = bore * 1.5
                motion, _, ranked, _, _ = recommendations(replay(doc))
                feasible = [r for r in ranked if r["candidate"]]
                outcome = (
                    feasible[0]["op"]
                    if feasible and motion != "unspecified"
                    else "choice"
                    if feasible
                    else "none"
                )
                expected = {
                    "fixed": "round_bores",
                    "slide": "parallel_slots",
                    "open": "choice",
                    "lock": "parallel_slots",
                    "wrong_pitch": "none",
                    "oversize": "none",
                }[variant]
                dof = (
                    feasible[0]["pose_dof"]
                    if feasible and motion != "unspecified"
                    else None
                )
                split = "test" if i % 5 == 0 else "val" if i % 5 == 1 else "train"
                key = f"family-{i}/{variant}"
                matched = outcome == expected and (
                    variant not in ("fixed", "slide", "lock")
                    or dof == int(variant == "slide")
                )
                rows.append(
                    {
                        "id": key,
                        "split": split,
                        "variant": variant,
                        "matches_oracle": matched,
                        "actual": outcome,
                        "dof": dof,
                    }
                )
                examples.write(
                    json.dumps(
                        {
                            "id": key,
                            "family": i,
                            "split": split,
                            "document": doc,
                            "expected": expected,
                            "expected_preference_dof": {
                                "fixed": 0,
                                "slide": 1,
                                "lock": 0,
                            }.get(variant),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    return rows


def append(path, data):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def worker(source, folder):
    from contextlib import nullcontext
    from fusion import FUSION
    from history import DesignError

    rows = json.loads((folder / "queue.json").read_text(encoding="utf8"))
    with zipfile.ZipFile(FUSION) if source == "fusion" else nullcontext() as archive:
        for row in rows:
            with (folder / "current").open("a", encoding="utf8") as pointer:
                pointer.write(row["id"] + "\n")
            try:
                body = public_shape(source, row, archive)
                verdict = trial(body)
            except Exception as exc:
                if not isinstance(
                    exc, (ValueError, RuntimeError, KeyError, DesignError)
                ) and not type(exc).__module__.startswith("OCP."):
                    raise
                verdict = {"status": "source_or_geometry_error", "reason": str(exc)}
            append(folder / "runs.jsonl", {"id": row["id"], **verdict})


def public(source, count, out):
    from tempfile import TemporaryDirectory
    from isolated_gate import running_worker

    cases = source_cases(source, count)
    with TemporaryDirectory(dir=out) as temp:
        folder = Path(temp)
        journal = folder / "runs.jsonl"
        journal.touch()
        done = {}
        while todo := [r for r in cases if r["id"] not in done]:
            marker = folder / "current"
            marker.unlink(missing_ok=True)
            (folder / "queue.json").write_text(json.dumps(todo), encoding="utf8")
            previous = None
            started = monotonic()
            with running_worker(
                [sys.executable, __file__, source, "--worker", str(folder)]
            ) as proc:
                while proc.poll() is None:
                    current = (
                        marker.read_text(encoding="utf8")
                        .rpartition("\n")[0]
                        .rsplit("\n", 1)[-1]
                        if marker.exists()
                        else None
                    )
                    if current != previous:
                        previous, started = current, monotonic()
                    if monotonic() - started > 90:
                        break
                    sleep(0.15)
                timed = proc.poll() is None
            done = {
                r["id"]: r
                for r in map(
                    json.loads, journal.read_text(encoding="utf8").splitlines()
                )
            }
            if len(done) < len(cases):
                active = (
                    marker.read_text(encoding="utf8").splitlines()[-1]
                    if marker.exists()
                    else None
                )
                if not active or active in done or not (timed or proc.returncode):
                    raise RuntimeError(
                        "Benchmark process failed outside a recorded case"
                    )
                entry = {
                    "id": active,
                    "status": "timeout" if timed else "worker_failure",
                    "exit": proc.returncode,
                }
                append(journal, entry)
                done[active] = entry
        return [done[r["id"]] for r in cases]


def summarize(folder):
    from hashlib import sha256

    corpora = {}
    for source in ("zero", "fusion", "deepcad"):
        data = json.loads((folder / (source + ".json")).read_bytes())
        rows = data["rows"]
        verified = [r for r in rows if r["status"] == "verified"]
        corpora[source] = {
            "scheduled": len(rows),
            "ordered_ids_sha256": sha256(
                "\n".join(r["id"] for r in rows).encode()
            ).hexdigest(),
            "outcomes": data["counts"],
            "verified_profiles": Counter(r["profile"] for r in verified),
            "verified_example_ids": [r["id"] for r in verified[:3]],
        }
    synthetic_data = json.loads((folder / "synthetic.json").read_bytes())
    examples = [
        json.loads(line)
        for line in (folder / "synthetic.jsonl").read_text(encoding="utf8").splitlines()
    ]
    tested = {r["id"]: r for r in synthetic_data["rows"]}
    if len(tested) != len(examples) or {r["id"] for r in examples} != tested.keys():
        raise ValueError("Synthetic task and evaluation identities differ")
    return {
        "protocol": "Find a planar seat with two bores or parallel straight slots on an independently sourced part. Build a matching virtual pin jig from that candidate and verify generated mates. No author task, matching partner or joint labels are supplied.",
        "public_sampling": {
            "zero": "Zero-To-CAD-1m revision 09dbd1805a5e73a2757f380b93042b8089cd4f3f; cleaned official-test CadQuery histories ordered by signature, full replay.",
            "fusion": "Fusion 360 Gallery Reconstruction r1.0.1; cleaned test designs ordered by design ID. Read the author STEP snapshot at the last extrusion mark in the original timeline.",
            "deepcad": "DeepCAD original cad_json; official test IDs in archive order. Replay the complete sequence for supported single-region, one-sided distance extrusions on one solid, retaining sketch transforms and boolean order.",
        },
        "public": corpora,
        "synthetic": {
            "generator": "assembly_benchmark.py synthetic",
            "seed": synthetic_data["seed"],
            "families": len({r["family"] for r in examples}),
            "scheduled": len(examples),
            "oracle_agreement": sum(r["matches_oracle"] for r in tested.values()),
            "by_split": Counter(r["split"] for r in examples),
            "by_task": Counter(r["variant"] for r in tested.values()),
            "use": "Metamorphic tests with generated labels. These examples were not used to train a model.",
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", choices=("zero", "fusion", "deepcad", "synthetic", "summary")
    )
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--families", type=int, default=12)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--out", type=Path, default=ROOT / "out/assembly-benchmark")
    p.add_argument("--worker", type=Path)
    a = p.parse_args()
    if a.worker:
        worker(a.source, a.worker)
    elif a.source == "summary":
        report = summarize(a.out)
        (a.out / "summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    else:
        if a.limit < 1 or a.families < 1:
            p.error("Sample sizes must be positive.")
        a.out.mkdir(parents=True, exist_ok=True)
        rows = (
            synthetic(a.families, a.seed, a.out)
            if a.source == "synthetic"
            else public(a.source, a.limit, a.out)
        )
        counts = Counter(r.get("status", str(r.get("matches_oracle"))) for r in rows)
        report = {
            "source": a.source,
            "scheduled": len(rows),
            "counts": counts,
            "rows": rows,
        }
        if a.source == "synthetic":
            report["seed"] = a.seed
        (a.out / (a.source + ".json")).write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
        print(a.source, len(rows), counts, flush=True)
