"""Compile the author's Fusion timelines into symbolic commands without dimensional literals."""

from collections import Counter
import hashlib
import json
from pathlib import PurePosixPath
import zipfile

from fetch_public import FUSION, PUBLIC
from prepare import write_json, write_lines


MODES = {
    "NewBodyFeatureOperation": "NEW_BODY",
    "JoinFeatureOperation": "JOIN",
    "CutFeatureOperation": "CUT",
    "IntersectFeatureOperation": "INTERSECT",
}
PREFIX = "r1.0.1/reconstruction/"
SYMBOLS = PUBLIC / "fusion_symbols.jsonl"


class OutsideGrammar(ValueError):
    pass


def symbols(keys, stem, limit):
    if limit is not None and len(keys) > limit:
        raise OutsideGrammar("symbol table exceeds supported size")
    return {key: f"{stem}{i}" for i, key in enumerate(keys)}


def references(obj, ids):
    edges = []
    for key, value in sorted(obj.items()):
        if isinstance(value, str) and value in ids:
            edges.extend((key.upper(), ids[value]))
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item in ids:
                    edges.extend((key.upper(), ids[item]))
    return edges


def sketch_tokens(sk, *, bounded=True):
    if any(k not in sk for k in ("curves", "points", "profiles")):
        raise OutsideGrammar("sketch missing curve, point or profile definitions")
    curves, points, regions = sk["curves"], sk["points"], sk["profiles"]
    ids = {**symbols(curves, "G", 32 if bounded else None), **symbols(points, "P", 64 if bounded else None)}
    rt = symbols(regions, "R", 16 if bounded else None)
    plane = (sk.get("reference_plane") or {}).get("type", "Unknown")
    tokens = ["SKETCH", "PLANE_FACE" if "Face" in plane else "PLANE_DATUM"]
    for key, c in curves.items():
        kind = {
            "SketchCircle": "CIRCLE",
            "SketchLine": "LINE",
            "SketchArc": "ARC",
            "SketchEllipse": "ELLIPSE",
            "SketchFittedSpline": "SPLINE",
        }.get(c["type"])
        if kind is None:
            raise OutsideGrammar("unsupported curve type")
        tokens.extend((ids[key], kind))
        tokens.extend(ids[c[k]] for k in ("start_point", "end_point", "center_point") if k in c)
        if c.get("construction_geom"):
            tokens.append("CONSTRUCTION")
    for c in sk.get("constraints", {}).values():
        edges = references(c, ids)
        if edges:
            tokens.extend(("REL", c["type"].removesuffix("Constraint").upper(), *edges))
    dim_names = {}
    for d in sk.get("dimensions", {}).values():
        parameter = d.get("parameter") or {}
        name = parameter.get("name")
        symbol = dim_names.setdefault(name, f"D{len(dim_names)}") if name else "D_FREE"
        tokens.extend(
            (
                "DIM",
                d["type"].removeprefix("Sketch").removesuffix("Dimension").upper(),
                symbol,
                *references(d, ids),
            )
        )
    for key, profile in regions.items():
        tokens.extend(("REGION", rt[key]))
        for loop in profile["loops"]:
            tokens.append("OUTER" if loop["is_outer"] else "INNER")
            for curve in loop["profile_curves"]:
                tokens.append(ids[curve["curve"]])
    tokens.append("END_SKETCH")
    return tokens


def ext_tokens(feature, sketches, *, bounded=True):
    selections = []
    for ref in feature["profiles"]:
        keys = list(sketches)
        age = len(keys) - 1 - keys.index(ref["sketch"])
        region = list(sketches[ref["sketch"]]["profiles"]).index(ref["profile"])
        if bounded and (age > 3 or region >= 16 or len(selections) >= 16):
            raise OutsideGrammar("selection exceeds reference vocabulary")
        source = ("USE_LAST", "USE_PREV", "USE_PREV2", "USE_PREV3")[age] if age <= 3 else f"USE_PREV{age}"
        selections.extend((source, f"R{region}"))
    if not selections:
        raise OutsideGrammar("empty extrusion selection")
    extent = feature["extent_type"]
    one = feature["extent_one"]
    if extent == "OneSideFeatureExtentType":
        extent_kind = one.get("type")
        distance = one.get("distance", {}).get("value")
        if extent_kind == "DistanceExtentDefinition" and distance is not None:
            direction = "FORWARD" if distance >= 0 else "REVERSE"
            limit = "NEW_LENGTH"
        elif extent_kind == "ThroughAllExtentDefinition":
            direction = "FORWARD" if one.get("is_positive_direction", True) else "REVERSE"
            limit = "THROUGH_ALL"
        else:
            raise OutsideGrammar("unsupported extent definition")
    elif extent == "SymmetricFeatureExtentType":
        direction = "BOTH_FULL" if one.get("is_full_length") else "BOTH_HALF"
        limit = "NEW_LENGTH"
    elif extent == "TwoSidesFeatureExtentType":
        direction, limit = "TWO_SIDES", "TWO_NEW_LENGTHS"
    else:
        raise OutsideGrammar("unsupported extent type")
    if feature.get("start_extent", {}).get("type") != "ProfilePlaneStartDefinition":
        raise OutsideGrammar("offset start plane")
    if any(
        abs((e or {}).get("taper_angle", {}).get("value", 0)) > 1e-9 for e in (one, feature.get("extent_two"))
    ):
        raise OutsideGrammar("tapered extrusion")
    return ["EXTRUDE", *selections, MODES[feature["operation"]], direction, limit, "END_OP"]


def compile_fusion(doc):
    tokens, marks, sketches = ["BOS_PUBLIC"], [], {}
    for ref in sorted(doc["timeline"], key=lambda v: v["index"]):
        key = ref["entity"]
        entity = doc["entities"][key]
        if entity["type"] == "Sketch":
            tokens.extend(sketch_tokens(entity))
            sketches[key] = entity
        elif entity["type"] == "ExtrudeFeature":
            command = ext_tokens(entity, sketches)
            marks.append({"start": len(tokens), "timeline": ref["index"], "entity": key, "command": command})
            tokens.extend(command)
        else:
            raise OutsideGrammar("unsupported timeline feature")
    if not marks or tokens[-1] != "END_OP":
        raise OutsideGrammar("no terminal extrusion")
    if len(tokens) > 2500:
        raise OutsideGrammar("program exceeds pilot limit")
    return tokens + ["STOP"], marks


def split_for_project(project):
    bucket = int.from_bytes(hashlib.sha256(project.encode()).digest()[:4], "big") % 100
    return "train" if bucket < 75 else "val" if bucket < 87 else "test"


def compile_archive():
    rows, seen, rejected = [], set(), Counter()
    with zipfile.ZipFile(FUSION) as z:
        files = sorted(n for n in z.namelist() if n.startswith(PREFIX) and n.endswith(".json"))
        for name in files:
            part = PurePosixPath(name).stem
            try:
                tokens, marks = compile_fusion(json.loads(z.read(name)))
                fingerprint = tuple(tokens)
                if fingerprint in seen:
                    raise OutsideGrammar("duplicate full symbolic program")
                seen.add(fingerprint)
                project = part.split("_")[0]
                rows.append(
                    {
                        "id": part,
                        "project": project,
                        "split": split_for_project(project),
                        "tokens": tokens,
                        "marks": marks,
                    }
                )
            except (KeyError, ValueError, IndexError, TypeError) as exc:
                reason = str(exc) if isinstance(exc, OutsideGrammar) else type(exc).__name__
                rejected[reason] += 1
    write_lines(SYMBOLS, rows)
    result = {
        "source": "Fusion 360 Gallery Reconstruction r1.0.1",
        "input": len(files),
        "retained": len(rows),
        "split": dict(Counter(r["split"] for r in rows)),
        "projects": len({r["project"] for r in rows}),
        "extrusions": sum(len(r["marks"]) for r in rows),
        "rejected": dict(rejected),
    }
    write_json(PUBLIC / "fusion_cleaning.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    compile_archive()
