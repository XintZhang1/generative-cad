"""Create or ingest JSONL design histories, clean by OCCT replay, split by source design."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from history import DesignError, canonical, program_key
from kernel import simplify
from rendering import conditions, fit_camera, triangles


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FAMILIES = {
    "bearing_plate": (92, 65, 9, ["four", "boss", "bore"]),
    "flange": (72, 66, 6, ["boss", "bore", "four"]),
    "slide_rail": (116, 42, 9, ["pair", "pocket"]),
    "cover": (85, 71, 5, ["pocket", "four"]),
    "pedestal": (61, 57, 13, ["boss", "bore"]),
    "strap": (100, 34, 5, ["pair"]),
    "locator": (72, 50, 10, ["hole", "pocket"]),
}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)


def write_json(path, value):
    path.write_text(json_text(value) + "\n", encoding="utf-8")


def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    yield {"id": f"line-{number}", "_error": str(exc)}


def synthetic(groups, variants):
    rng = random.Random(30491)
    rows = []
    for family, (length, width, thickness, recipe) in FAMILIES.items():
        for g in range(groups):
            group = f"{family}/{g:03}"
            dims = [v * rng.uniform(0.87, 1.14) for v in (length, width, thickness)]
            hole_fraction = rng.uniform(0.046, 0.064)
            boss_fraction = rng.uniform(0.18, 0.255)
            for v in range(variants):
                part_length, w, t = [round(n * rng.uniform(0.94, 1.06), 1) for n in dims]
                r = round(min(w, part_length) * hole_fraction, 2)
                br = round(min(part_length, w) * boss_fraction, 2)
                events = [
                    {
                        "op": "plate",
                        "id": "base",
                        "length": part_length,
                        "width": w,
                        "thickness": round(t * 0.82, 2),
                    }
                ]
                for kind in recipe:
                    if kind in ("pair", "four"):
                        dx = round(part_length * rng.uniform(0.35, 0.39), 2)
                        dy = round(w * rng.uniform(0.31, 0.36), 2)
                        ys = [-dy, dy] if kind == "four" else [0.0]
                        for i, (x, y) in enumerate((x, y) for y in ys for x in (-dx, dx)):
                            events.append({"op": "hole", "id": f"fix{i + 1}", "x": x, "y": y, "radius": r})
                    elif kind == "boss":
                        events.append(
                            {
                                "op": "boss",
                                "id": "hub",
                                "x": 0,
                                "y": 0,
                                "radius": br,
                                "height": round(t * rng.uniform(0.9, 1.5), 2),
                            }
                        )
                    elif kind == "bore":
                        events.append(
                            {
                                "op": "bore",
                                "id": "shaft",
                                "on": "hub",
                                "radius": round(br * rng.uniform(0.41, 0.59), 2),
                            }
                        )
                    elif kind == "pocket":
                        offset = 0.10 * part_length if family == "locator" else 0.0
                        events.append(
                            {
                                "op": "pocket",
                                "id": "seat",
                                "x": round(offset, 2),
                                "y": 0.0,
                                "length": round(part_length * rng.uniform(0.34, 0.47), 2),
                                "width": round(w * rng.uniform(0.30, 0.48), 2),
                                "depth": round(t * rng.uniform(0.38, 0.64), 2),
                            }
                        )
                    elif kind == "hole":
                        events.append(
                            {
                                "op": "hole",
                                "id": "pin",
                                "x": round(-0.32 * part_length, 2),
                                "y": 0,
                                "radius": r,
                            }
                        )
                events.append({"op": "edit", "target": "base", "thickness": t})
                rows.append(
                    {"id": f"{group}/{v:02}", "source_design": group, "family": family, "events": events}
                )
    # Known controls measure whether the cleaner really rejects duplicates and invalid geometry.
    duplicate = {**deepcopy(rows[0]), "id": "control/duplicate"}
    outside = {**deepcopy(rows[0]), "id": "control/outside"}
    outside["events"][1]["x"] = outside["events"][0]["length"]
    rows.extend([duplicate, outside])
    return rows


def split_for(group):
    bucket = int.from_bytes(hashlib.sha256(group.encode()).digest()[:4], "big") % 100
    return "train" if bucket < 72 else "val" if bucket < 86 else "test"


def prepare(raw_path, output, size):
    kept, rejected, views, owner = [], [], [], []
    keys, ids = set(), set()
    for i, row in enumerate(read_lines(raw_path)):
        try:
            if not isinstance(row, dict) or "_error" in row:
                raise DesignError("Invalid JSON row.")
            group, row_id = row.get("source_design"), row.get("id")
            if not isinstance(group, str) or not group or not isinstance(row_id, str) or not row_id:
                raise DesignError("Missing source_design or row id.")
            if row_id in ids:
                raise DesignError("Duplicate row id.")
            key = program_key(canonical(row["events"]))
            if key in keys:
                raise DesignError("Duplicate canonical program.")
            ops, state, proof = simplify(row["events"], require_effect=True)
            split = split_for(group)
            mesh = triangles(state.shape)
            rng = random.Random(row_id)
            buffers = []
            for az, el in [(-55, 36), (rng.uniform(-75, -30), rng.uniform(32, 50))]:
                buffers.append(conditions(mesh, fit_camera([mesh], az, el), size))
            owner.extend([len(kept)] * len(buffers))
            views.extend(buffers)
            ids.add(row_id)
            keys.add(key)
            kept.append(
                {
                    "id": row_id,
                    "source_design": group,
                    "family": row.get("family", "external"),
                    "split": split,
                    "ops": ops,
                    "raw_events": len(row["events"]),
                    "volume_mm3": state.volume,
                    "difference_mm3": proof["raw_only_mm3"] + proof["simplified_only_mm3"],
                }
            )
        except (KeyError, ValueError, RuntimeError) as exc:
            rejected.append({"id": row.get("id", i) if isinstance(row, dict) else i, "reason": str(exc)})
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}, retained {len(kept)}", flush=True)
    if not kept:
        raise ValueError("No usable training data.")
    write_lines(output / "clean.jsonl", kept)
    np.savez_compressed(output / "views.npz", condition=np.stack(views), owner=np.array(owner))
    counts = Counter(r["split"] for r in kept)
    stats = {
        "input": len(kept) + len(rejected),
        "retained": len(kept),
        "splits": dict(counts),
        "unique_source_designs": len({r["source_design"] for r in kept}),
        "groups_by_split": {s: len({r["source_design"] for r in kept if r["split"] == s}) for s in counts},
        "camera_views": len(views),
        "view_size": size,
        "rejected": rejected,
    }
    write_json(output / "cleaning.json", stats)
    print(json_text(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSONL with id, source_design and events; mm")
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--groups", type=int, default=10, help="source designs per procedural family")
    parser.add_argument("--variants", type=int, default=5)
    parser.add_argument("--size", type=int, default=96)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.input
    if source is None:
        source = args.out / "synthetic_raw.jsonl"
        write_lines(source, synthetic(args.groups, args.variants))
    prepare(source, args.out, args.size)
