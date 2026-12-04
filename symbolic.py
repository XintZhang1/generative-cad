"""Editable dimensions and symbolic relations."""


from copy import deepcopy
from math import isfinite
import re
from history import DesignError, members
from kernel import simplify


NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\Z")


ARITY = {"equal": 1, "opposite": 1, "half": 1, "double": 1, "midpoint": 2,
         "sum": 2, "difference": 2, "product": 2, "ratio": 2}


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
            val is not None and (type(val) not in (float, int) or not isfinite(val))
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
