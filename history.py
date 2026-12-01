"""Editable, millimetre-based feature histories for a single XY plate."""

from copy import deepcopy
from math import hypot, isfinite


FIELDS = {
    "plate": ("length", "width", "thickness"),
    "boss": ("x", "y", "radius", "height"),
    "bore": ("on", "radius"),
    "hole": ("x", "y", "radius"),
    "pocket": ("x", "y", "length", "width", "depth"),
}


class DesignError(ValueError):
    pass


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise DesignError("Feature IDs and references must be nonempty strings.")
    return value


def validate_feature(feature):
    kind = feature.get("op")
    if not isinstance(kind, str) or kind not in FIELDS:
        raise DesignError(f"Unsupported feature {kind!r}.")
    identifier(feature.get("id"))
    expected = {"op", "id", *FIELDS[kind]}
    if set(feature) != expected:
        raise DesignError(f"{kind} expects fields {sorted(expected)}.")
    for key in FIELDS[kind]:
        value = feature[key]
        if key == "on":
            identifier(value)
        elif type(value) not in (int, float) or abs(value) > 10000 or not isfinite(value):
            raise DesignError(f"{kind}.{key} must be a finite dimension within 10000 mm.")
        elif key not in ("x", "y") and value < 0.01:
            raise DesignError(f"{kind}.{key} must be at least 0.01 mm.")


def members(operation):
    return operation["items"] if operation["op"] == "holes" else [operation]


def resolve(events):
    """Regenerate the feature tree with the most recent dimensions and stable IDs."""
    if not isinstance(events, list) or not events:
        raise DesignError("Expected a nonempty JSON array beginning with a plate.")
    features = []
    index = {}
    for event in events:
        if not isinstance(event, dict):
            raise DesignError("Each history event must be an object.")
        kind = event.get("op")
        if kind == "edit":
            target = identifier(event.get("target"))
            if target not in index:
                raise DesignError(f"Unknown edit target {target!r}.")
            feature = index[target]
            changes = set(event) - {"op", "target"}
            if not changes or not changes.issubset(FIELDS[feature["op"]]):
                raise DesignError(f"Invalid edit fields for {target!r}.")
            feature.update({key: event[key] for key in changes})
            validate_feature(feature)
            continue
        if kind == "holes":
            items = event.get("items")
            if set(event) != {"op", "items"} or not isinstance(items, list) or not items:
                raise DesignError("A holes operation needs a nonempty items array.")
            if any(not isinstance(i, dict) or i.get("op") != "hole" for i in items):
                raise DesignError("Every member of holes must be an independently named hole.")
        else:
            items = [event]
        for item in items:
            feature = deepcopy(item)
            validate_feature(feature)
            name = feature["id"]
            if name in index:
                raise DesignError(f"Duplicate feature ID {name!r}.")
            if (not features) != (feature["op"] == "plate"):
                raise DesignError("Create exactly one plate, as the first feature.")
            index[name] = feature
            features.append(feature)
    return features


def group_holes(features):
    result, pending = [], []

    def flush():
        if pending:
            result.append(pending[0] if len(pending) == 1 else {"op": "holes", "items": pending.copy()})
            pending.clear()

    for feature in features:
        if feature["op"] != "hole":
            flush()
            result.append(feature)
            continue
        if any(
            hypot(feature["x"] - h["x"], feature["y"] - h["y"]) <= feature["radius"] + h["radius"] + 1e-5
            for h in pending
        ):
            flush()
        pending.append(feature)
    flush()
    return result


def canonical(events):
    return group_holes(resolve(events))


def program_key(operations):
    """Ignore ID spelling and independent cut order within a simultaneous cut."""
    indices = {}
    key = []
    for operation in operations:
        parts = []
        for feature in members(operation):
            kind = feature["op"]
            values = tuple(
                indices.get(feature[k], -1) if k == "on" else float(feature[k]) for k in FIELDS[kind]
            )
            indices[feature["id"]] = len(indices)
            parts.append((kind, values))
        key.append(tuple(sorted(parts)))
    return tuple(key)
