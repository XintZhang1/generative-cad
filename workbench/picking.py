"""Resolve a tessellated face of a committed body to its upstream design dimensions."""

from bisect import bisect_right
from math import hypot

from intranet.compiler import GEOMETRY_M, Rejection


def _surface(op, values, vertices):
    x, y, z, *sizes = values
    local = [(px - x, py - y, pz - z) for px, py, pz in vertices]
    tol = GEOMETRY_M
    if op == "box":
        if any(
            not -tol <= p[i] <= limit + tol
            for p in local
            for i, limit in enumerate(sizes)
        ):
            return []
        for i, label in enumerate(("长度", "宽度", "高度")):
            if any(all(abs(p[i] - end) <= tol for p in local) for end in (0, sizes[i])):
                return [(i + 3, label, 1)]
        return []
    bottom, top, height = (sizes[0], sizes[-2], sizes[-1])
    if any(not -tol <= p[2] <= height + tol for p in local):
        return []
    for end, radius in ((0, bottom), (height, top)):
        if all(abs(p[2] - end) <= tol and hypot(*p[:2]) <= radius + tol for p in local):
            return [(len(values) - 1, "高度", 1)]
    if all(
        abs(hypot(*p[:2]) - (bottom + (top - bottom) * p[2] / height))
        <= tol * (1 + abs(top - bottom) / height)
        for p in local
    ):
        if op == "cylinder":
            return [(3, "直径", 2)]
        return [(3, "底部直径", 2), (4, "顶部直径", 2), (5, "高度", 1)]
    return []


def inspect_pick(job, history, symbols, mesh, body, triangle):
    indices, points = mesh["i"], mesh["p"]
    if type(triangle) is not int or not 0 <= triangle < len(indices) // 3:
        raise Rejection("INVALID_PICK")
    vertices = [
        points[i * 3 : i * 3 + 3] for i in indices[3 * triangle : 3 * triangle + 3]
    ]
    ends = mesh.get("face_ends", [])
    face = bisect_right(ends, triangle)
    span = (
        [ends[face - 1] if face else 0, ends[face]]
        if face < len(ends)
        else [triangle, triangle + 1]
    )
    producers = {s["id"]: s for s in [*job.get("relations", []), *history] if "id" in s}
    bindings = job["bindings"]

    def inputs(symbol):
        pending, seen, result = [symbol], set(), []
        while pending:
            token = pending.pop()
            if token in seen:
                continue
            seen.add(token)
            if token in bindings:
                result.append(token)
            else:
                rel = producers.get(token, {})
                if rel.get("op") == "derive":
                    pending.extend(arg[1:] for arg in reversed(rel["args"][1:]))
        return result

    features, seen, pending = [], set(), [body]
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        step = producers.get(key, {})
        op, args = step.get("op"), step.get("args", [])
        if op in ("cut", "fuse", "common"):
            pending.extend(a[1:] for a in reversed(args))
            continue
        if op not in ("cylinder", "cone", "box"):
            continue
        values = [symbols[arg[1:]] for arg in args]
        for i, label, factor in _surface(op, values, vertices):
            symbol = args[i][1:]
            features.append(
                {
                    "feature": key,
                    "symbol": symbol,
                    "label": label,
                    "factor": factor,
                    "value_m": values[i],
                    "bindings": inputs(symbol),
                }
            )
    return {
        "body": body,
        "face": face if face < len(ends) else None,
        "triangles": span,
        "dimensions": features,
    }
