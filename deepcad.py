"""Zero-shot command evaluation on an independent official DeepCAD test subset."""

import json
import tarfile
from pathlib import PurePosixPath

from command_lm import MODELS, load_lm
from evaluate import alternatives, pilot_command
from fusion import PUBLIC, OutsideGrammar, ext_tokens, symbols
from prepare import write_json
from refine import specialized
from ranking import ranks, settings


def sketch(sk):
    regions = sk["profiles"]
    region_ids = symbols(regions, "R", 16)
    curves = {}
    for profile in regions.values():
        for loop in profile["loops"]:
            for c in loop["profile_curves"]:
                curves[c["curve"]] = c["type"]
    ids = symbols(curves, "G", 32)
    tokens = ["SKETCH"]
    source_plane = (sk.get("reference_plane") or {}).get("type")
    if source_plane:
        tokens.append("PLANE_FACE" if "Face" in source_plane else "PLANE_DATUM")
    for key, kind in curves.items():
        tokens.extend([ids[key], {"Circle3D": "CIRCLE", "Line3D": "LINE", "Arc3D": "ARC"}[kind]])
    for name, profile in regions.items():
        tokens.extend(["REGION", region_ids[name]])
        for loop in profile["loops"]:
            tokens.append("OUTER" if loop["is_outer"] else "INNER")
            tokens.extend(ids[c["curve"]] for c in loop["profile_curves"])
    return tokens + ["END_SKETCH"]


def evaluate(limit=100):
    base, model = load_lm(), specialized()
    mix = settings()["mix"]
    path = PUBLIC / "deepcad.tar.gz"
    cases, seen = [], set()
    visited = 0
    with tarfile.open(path, "r:gz") as archive:
        split = set(json.load(archive.extractfile("data/train_val_test_split.json"))["test"])
        with tarfile.open(fileobj=archive.extractfile("data/cad_json.tar.gz"), mode="r|gz") as inner:
            for item in inner:
                key = "/".join(PurePosixPath(item.name).with_suffix("").parts[-2:])
                if not item.name.endswith(".json") or key not in split:
                    continue
                visited += 1
                doc = json.load(inner.extractfile(item))
                tokens, sketches, marks = ["BOS_PUBLIC"], {}, []
                try:
                    for event in doc["sequence"]:
                        e = doc["entities"][event["entity"]]
                        if e["type"] == "Sketch":
                            tokens.extend(sketch(e))
                            sketches[event["entity"]] = e
                        elif e["type"] == "ExtrudeFeature":
                            cmd = ext_tokens(e, sketches)
                            marks.append((len(tokens), cmd))
                            tokens.extend(cmd)
                    if len(marks) < 2 or not pilot_command(marks[-1][1]):
                        continue
                    pos, cmd = marks[-1]
                    if tokens[pos - 1] != "END_SKETCH" or tuple(tokens) in seen:
                        continue
                    seen.add(tuple(tokens))
                    active = next(reversed(sketches.values()))
                    choices = alternatives(len(active["profiles"]))
                    ranked = ranks(base, model, tokens[:pos], active, choices, mix)
                    cases.append(
                        {
                            "id": key,
                            "authored": cmd,
                            "predicted": list(ranked[0][0]),
                            "top3": any(list(c) == cmd for c, _ in ranked[:3]),
                        }
                    )
                except (KeyError, OutsideGrammar, ValueError, IndexError):
                    continue
                if len(cases) >= limit:
                    break
    summary = {
        "source": "DeepCAD author archive / official test IDs in archive order",
        "trained_on_deepcad": False,
        "visited_official_test_designs": visited,
        "accepted": len(cases),
        "top1_command_match": sum(c["authored"] == c["predicted"] for c in cases),
        "top3_command_match": sum(c["top3"] for c in cases),
        "scope": "one remaining one-sided add/cut/intersect of a visible sketch region; command-only transfer",
    }
    write_json(MODELS / "deepcad_evaluation.json", {**summary, "cases": cases})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    evaluate()
