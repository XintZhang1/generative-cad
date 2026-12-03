"""Promote the original plate feature dialect to the editable general CAD dialect."""

from copy import deepcopy

from cad_sequence import DIALECT, replay
from history import DesignError, FIELDS, members
from kernel import difference
from symbolic import NeedValues, as_document, simplified


def is_plate(source):
    history = (
        source
        if isinstance(source, list)
        else source.get("history")
        if isinstance(source, dict) and "dialect" not in source
        else None
    )
    return (
        isinstance(history, list)
        and bool(history)
        and isinstance(history[0], dict)
        and history[0].get("op") == "plate"
    )


def import_plate(source):
    old = as_document(source)
    try:
        _, body, _ = simplified(old)
    except NeedValues:
        body = None
    features = {}
    for event in old["history"]:
        if event["op"] == "edit":
            target = features.get(event["target"])
            if not target or set(event) - {"op", "target", *FIELDS[target["op"]]}:
                raise DesignError("Invalid plate edit.")
            target.update({k: v for k, v in event.items() if k not in {"op", "target"}})
        else:
            for f in members(event):
                if (
                    f["op"] not in FIELDS
                    or f["id"] in features
                    or set(f) != {"op", "id", *FIELDS[f["op"]]}
                ):
                    raise DesignError("Invalid or duplicate plate feature.")
                features[f["id"]] = deepcopy(f)
    doc = {
        **old,
        "dialect": DIALECT,
        "history": [],
        "quantities": dict.fromkeys(
            set(old["bindings"]) | set(old["relations"]), "length"
        ),
    }
    zero = "plate_origin"
    while zero in doc["quantities"]:
        zero += "_"
    doc["bindings"][zero] = 0
    doc["quantities"][zero] = "length"
    doc["plate_import"] = {
        "identity": {},
        "original_edits": [e for e in old["history"] if e["op"] == "edit"],
    }

    def step(op, on, *args, **kwargs):
        name = "plate_feature_" + str(len(doc["history"]))
        row = {
            "id": name,
            "op": op,
            "args": [("$" + zero if v == "@origin" else v) for v in args],
        }
        if kwargs:
            row["kwargs"] = kwargs
        if on is not None:
            row["on"] = on
        doc["history"].append(row)
        return name

    datum = step("Workplane", None, "XY")
    origin = step("Vector", None, *["$" + zero] * 3)
    active = top = None
    for name, f in features.items():
        kind = f["op"]
        if (kind == "plate") != (active is None):
            raise DesignError("A plate history begins with exactly one plate.")
        if kind == "plate":
            active = step(
                "extrude", step("rect", datum, f["length"], f["width"]), f["thickness"]
            )
            top = step("workplane", datum, f["thickness"])
        elif kind in {"boss", "pocket"}:
            at = step("center", top, f["x"], f["y"])
            if kind == "boss":
                tool = step("extrude", step("circle", at, f["radius"]), f["height"])
                active = step("union", active, "@" + tool)
            else:
                depth = f["depth"]
                backwards = depth[1:] if depth.startswith("-") else "-" + depth
                tool = step(
                    "extrude", step("rect", at, f["length"], f["width"]), backwards
                )
                active = step("cut", active, "@" + tool)
        else:
            center = features.get(f.get("on")) if kind == "bore" else f
            if not center or kind == "bore" and center["op"] != "boss":
                raise DesignError("A bore requires an existing boss.")
            surface = step(
                "workplane", step("faces", active, ">Z"), origin="@" + origin
            )
            at = step("center", surface, center["x"], center["y"])
            active = step("cutThruAll", step("circle", at, f["radius"]))
        doc["plate_import"]["identity"][name] = active
    doc["result"] = active
    if (
        body is not None
        and not difference(body.geometry, replay(doc).construction_shape)["equivalent"]
    ):
        raise DesignError(
            "Plate dialect promotion did not preserve the original material."
        )
    return doc
