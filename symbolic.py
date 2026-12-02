"""Editable CAD symbols, named relations, and the compact local command language."""

from copy import deepcopy
from itertools import product
from math import isfinite
import re

from history import DesignError, FIELDS, members
from kernel import simplify


NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")
ARITY = {"equal": 1, "opposite": 1, "half": 1, "double": 1, "midpoint": 2,
         "sum": 2, "difference": 2, "product": 2, "ratio": 2}
BASE = ("BASE", "RECT", "HORIZONTAL", "VERTICAL", "L_FREE", "W_FREE", "T_FREE", "END_OP")
LABEL = {
    "BOSS": "圆形凸台",
    "BORE": "同轴通孔",
    "POCKET": "矩形盲槽",
    "HOLE": "独立通孔",
    "PAIR": "双孔",
    "FOUR": "四孔",
    "STOP": "结束建模",
    "BASE": "底板",
    "GROUP": "多孔切除",
}


class NeedValues(DesignError):
    def __init__(self, names):
        self.names = sorted(set(names))
        super().__init__("待赋值的符号 " + ", ".join(self.names))


def empty_doc():
    return {"units": "mm", "bindings": {}, "relations": {}, "roles": {}, "history": []}


def as_document(source):
    if isinstance(source, dict):
        if source.get("units", "mm") != "mm" or not isinstance(source.get("history"), list):
            raise DesignError("A symbolic document needs history and millimetre units.")
        doc = {**empty_doc(), **deepcopy(source)}
    elif isinstance(source, list):
        doc = empty_doc()
        doc["history"] = deepcopy(source)
    else:
        raise DesignError("Expected a symbolic document or a legacy event array.")
    if any(not isinstance(doc[k], dict) for k in ("bindings", "relations", "roles")):
        raise DesignError("bindings, relations and roles must be JSON objects.")
    for name, val in doc["bindings"].items():
        if not NAME.fullmatch(name) or (
            val is not None and (type(val) not in (float, int) or abs(val) > 10000 or not isfinite(val))
        ):
            raise DesignError(f"Invalid symbol or binding {name!r}.")
    # Old numeric literals get independent symbols even when two values coincide.
    for i, event in enumerate(doc["history"]):
        if not isinstance(event, dict) or "op" not in event:
            raise DesignError("Invalid history event.")
        for j, item in enumerate(members(event)):
            for field, value in list(item.items()):
                if type(value) in (int, float):
                    name = f"literal_{i}_{j}_{field}"
                    while name in doc["bindings"] or name in doc["relations"]:
                        name += "_"
                    doc["bindings"][name] = value
                    item[field] = "$" + name
    for name, relation in doc["relations"].items():
        if name in doc["bindings"] and doc["bindings"][name] is not None:
            raise DesignError(f"Choose one definition for {name}.")
        if not isinstance(relation, dict) or relation.get("kind") not in ARITY:
            raise DesignError(f"Unknown relation for {name}.")
        args = relation.get("args")
        if (
            not NAME.fullmatch(name)
            or not isinstance(args, list)
            or len(args) != ARITY[relation["kind"]]
            or any(not isinstance(a, str) or not NAME.fullmatch(a) for a in args)
        ):
            raise DesignError(f"Invalid operands for {name}.")
    return doc


def terms(expr):
    if expr == "@origin":
        return 0, None
    if not isinstance(expr, str) or not expr.startswith(("$", "-$")):
        raise DesignError(f"Expected a symbol reference, received {expr!r}.")
    sign = -1 if expr.startswith("-") else 1
    name = expr.split("$", 1)[1]
    if not NAME.fullmatch(name):
        raise DesignError(f"Invalid symbol {name!r}.")
    return sign, name


def value(doc, expr, path=()):
    sign, name = terms(expr)
    if name is None:
        return 0.0
    if name in path:
        raise DesignError("Cyclic symbol relation: " + " → ".join((*path, name)))
    rel = doc["relations"].get(name)
    if rel is None:
        result = doc["bindings"].get(name)
        if result is None:
            raise NeedValues([name])
        if type(result) not in (float, int):
            raise DesignError(f"Non-numeric binding for {name}.")
    else:
        args, missing = [], set()
        for arg in rel["args"]:
            try:
                args.append(value(doc, "$" + arg, (*path, name)))
            except NeedValues as exc:
                missing.update(exc.names)
        if missing:
            raise NeedValues(missing)
        k = rel["kind"]
        if k == "sum":
            result = args[0] + args[1]
        elif k == "difference":
            result = args[0] - args[1]
        elif k == "product":
            result = args[0] * args[1]
        elif k == "ratio":
            if args[1] == 0:
                raise DesignError("Undefined ratio with a zero denominator.")
            result = args[0] / args[1]
        elif k == "midpoint":
            result = (args[0] + args[1]) / 2
        else:
            result = {"equal": 1.0, "opposite": -1.0, "half": 0.5, "double": 2.0}[k] * args[0]
    return sign * result


def numeric_events(doc, events):
    result = deepcopy(events)
    missing = set()
    for event in result:
        for item in members(event):
            for field, expr in list(item.items()):
                if field in ("op", "id", "target", "on"):
                    continue
                try:
                    item[field] = value(doc, expr)
                except NeedValues as exc:
                    missing.update(exc.names)
    if missing:
        raise NeedValues(missing)
    return result


def simplified(doc):
    ops, state, proof = simplify(numeric_events(doc, doc["history"]))
    features = {}
    for event in doc["history"]:
        if event["op"] == "edit":
            features[event["target"]].update({k: v for k, v in event.items() if k not in ("op", "target")})
        else:
            for f in members(event):
                features[f["id"]] = f.copy()
    symbolic = [
        {"op": "holes", "items": [features[h["id"]] for h in op["items"]]}
        if op["op"] == "holes"
        else features[op["id"]]
        for op in ops
    ]
    return symbolic, state, proof


def related(doc, a, b, kind):
    if kind == "equal" and a == b:
        return True
    sa, na = terms(a)
    sb, nb = terms(b)
    return sa == sb == 1 and doc["relations"].get(na) == {"kind": kind, "args": [nb]}


def mirror_layout(items):
    xs = [terms(h["x"]) for h in items]
    ys = [terms(h["y"]) for h in items]
    mirror_x = len({x[1] for x in xs}) == 1 and {x[0] for x in xs} == {-1, 1}
    mirror_y = len({y[1] for y in ys}) == 1 and {y[0] for y in ys} == {-1, 1}
    pairs = set(zip(xs, ys))
    if len(items) == 4 and mirror_x and mirror_y and len(pairs) == 4:
        return "MIRROR_XY"
    if len(items) == 2 and mirror_x and all(h["y"] == "@origin" for h in items):
        return "MIRROR_X"
    return "FREE_LAYOUT"


def clause(doc, op, prior):
    kind = op["op"]
    if kind == "plate":
        return BASE
    if kind == "holes":
        items = op["items"]
        tag = {2: "PAIR", 4: "FOUR"}.get(len(items), "GROUP")
        radius = (
            "R_SHARED"
            if all(related(doc, h["radius"], items[0]["radius"], "equal") for h in items)
            else "R_INDEPENDENT"
        )
        return tag, "CIRCLE", mirror_layout(items), radius, "END_OP"
    if kind == "bore":
        bosses = [f for f in prior if f["op"] == "boss"]
        parent = next(f for f in bosses if f["id"] == op["on"])
        ref = "COAXIAL_LAST" if parent is bosses[-1] else "COAXIAL_EARLIER"
        r = "HALF_PARENT_RADIUS" if related(doc, op["radius"], parent["radius"], "half") else "R_FREE"
        return "BORE", "CIRCLE", ref, r, "END_OP"
    pos = "CENTER" if op["x"] == op["y"] == "@origin" else "FREE_XY"
    if kind == "boss":
        h = "HEIGHT_EQ_PLATE" if related(doc, op["height"], prior[0]["thickness"], "equal") else "H_FREE"
        return "BOSS", "CIRCLE", pos, "R_FREE", h, "END_OP"
    if kind == "pocket":
        d = "DEPTH_HALF_PLATE" if related(doc, op["depth"], prior[0]["thickness"], "half") else "DEPTH_FREE"
        return "POCKET", "RECT", pos, "LW_FREE", d, "END_OP"
    return "HOLE", "CIRCLE", pos, "R_FREE", "END_OP"


def language(doc, ops):
    """Canonical identifiers are independent of user spelling and all bound values."""
    tokens, names, seen = ["BOS_LOCAL"], {}, set()
    graph = []

    def symbol(name):
        if name not in names:
            names[name] = f"S{len(names)}"
        return names[name]

    def emit(name, path=()):
        if name in path:
            raise DesignError("Cyclic symbolic declaration.")
        if name in seen:
            return
        seen.add(name)
        r = doc["relations"].get(name)
        if r:
            tokens.extend(["REL", symbol(name), r["kind"].upper(), *[symbol(a) for a in r["args"]]])
            graph.append({"from": name, "relation": r["kind"], "to": list(r["args"])})
            for arg in r["args"]:
                emit(arg, (*path, name))

    for i, op in enumerate(ops):
        tokens.extend(clause(doc, op, ops[:i]))
        for f in members(op):
            for field in FIELDS[f["op"]]:
                expr = f[field]
                if field == "on":
                    graph.append({"from": f["id"], "relation": "coaxial_with", "to": [expr]})
                    continue
                sign, name = terms(expr)
                tokens.extend([field.upper(), "ORIGIN" if name is None else "NEG" if sign < 0 else "REF"])
                if name is not None:
                    tokens.append(symbol(name))
                    emit(name)
                graph.append(
                    {
                        "from": f["id"] + "." + field,
                        "relation": "origin" if name is None else "opposite" if sign < 0 else "equal",
                        "to": [name] if name else [],
                    }
                )
        tokens.append("END_BIND")
    return tokens, graph


def commands(ops):
    has_boss = any(f["op"] == "boss" for f in ops)
    result = [("STOP",)]
    for pos in ("CENTER", "FREE_XY"):
        result.append(("HOLE", "CIRCLE", pos, "R_FREE", "END_OP"))
        for h in ("HEIGHT_EQ_PLATE", "H_FREE"):
            result.append(("BOSS", "CIRCLE", pos, "R_FREE", h, "END_OP"))
        for d in ("DEPTH_HALF_PLATE", "DEPTH_FREE"):
            result.append(("POCKET", "RECT", pos, "LW_FREE", d, "END_OP"))
    if has_boss:
        for r in ("HALF_PARENT_RADIUS", "R_FREE"):
            result.append(("BORE", "CIRCLE", "COAXIAL_LAST", r, "END_OP"))
    result.extend(
        [
            ("PAIR", "CIRCLE", "MIRROR_X", "R_SHARED", "END_OP"),
            ("FOUR", "CIRCLE", "MIRROR_XY", "R_SHARED", "END_OP"),
        ]
    )
    return result


def instantiate(doc, ops, cmd):
    """Bind a symbolic command to existing IDs. New independent lengths remain free."""
    doc = {**doc, "relations": doc["relations"].copy(), "bindings": doc["bindings"].copy()}
    used = {f["id"] for op in ops for f in members(op)}
    kind = cmd[0].lower()
    if kind == "stop":
        return None, doc

    def identifier(stem):
        n = 1
        while f"{stem}_{n}" in used:
            n += 1
        name = f"{stem}_{n}"
        used.add(name)
        return name

    fid = identifier(kind)

    def ref(role, field):
        name = doc["roles"].get(role, fid + "_" + field)
        if not NAME.fullmatch(name):
            raise DesignError("Invalid parameter role binding.")
        if name not in doc["relations"]:
            doc["bindings"].setdefault(name, None)
        return "$" + name

    def half(field, source):
        sign, source_name = terms(source)
        if sign != 1:
            raise DesignError("The parent dimension must be a positive symbol.")
        stem = fid + "_" + field
        name = stem
        while name in doc["bindings"] or name in doc["relations"]:
            name += "_"
        doc["relations"][name] = {"kind": "half", "args": [source_name]}
        return "$" + name

    t = ops[0]["thickness"]
    if kind in ("pair", "four"):
        dx, r = ref("mount_dx", "dx"), ref("mount_radius", "radius")
        dy = ref("mount_dy", "dy") if kind == "four" else None
        positions = product(["-" + dy, dy] if dy else ["@origin"], ["-" + dx, dx])
        holes = [{"op": "hole", "id": identifier("mount"), "x": x, "y": y, "radius": r} for y, x in positions]
        return {"op": "holes", "items": holes}, doc
    if kind == "bore":
        parent = next(f for f in reversed(ops) if f["op"] == "boss")
        radius = (
            half("radius", parent["radius"]) if "HALF_PARENT_RADIUS" in cmd else ref("bore_radius", "radius")
        )
        return {"op": "bore", "id": fid, "on": parent["id"], "radius": radius}, doc
    x = "@origin" if "CENTER" in cmd else ref(kind + "_x", "x")
    y = "@origin" if "CENTER" in cmd else ref(kind + "_y", "y")
    f = {"op": kind, "id": fid, "x": x, "y": y}
    if kind == "pocket":
        f.update(
            length=ref("pocket_length", "length"),
            width=ref("pocket_width", "width"),
            depth=half("depth", t) if "DEPTH_HALF_PLATE" in cmd else ref("pocket_depth", "depth"),
        )
    else:
        f["radius"] = ref(kind + "_radius", "radius")
        if kind == "boss":
            f["height"] = t if "HEIGHT_EQ_PLATE" in cmd else ref("boss_height", "height")
    return f, doc
