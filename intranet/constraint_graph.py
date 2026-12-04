"""Lower symbolic point relations to a metric solver and certify its returned coordinates."""

import math
import sys
from .compiler import GEOMETRY_M, WORLD_M, Rejection, length, name

FORMS = {
    "coincident": {"a": "point", "b": "point"},
    "distance": {"a": "point", "b": "point", "value": "$length"},
    "offset_x": {"a": "point", "b": "point", "value": "$signed_length"},
    "offset_y": {"a": "point", "b": "point", "value": "$signed_length"},
    "offset_z": {"a": "point", "b": "point", "value": "$signed_length"},
    "equal_length": {"unknown": "output_name", "known": "input_name"},
}


def dimension(relations, default=2):
    dims = {
        len(r[k]) for r in relations for k in ("a", "b") if isinstance(r.get(k), list)
    }
    if len(dims) > 1 or dims - {2, 3}:
        raise Rejection("SOLVER_POINT_DIMENSION")
    return next(iter(dims), default)


def matrix_rank(rows, n):
    # Elements are derivatives of metres with respect to metres. Near singular graphs
    # are conservatively reported as underconstrained at the precision of the Jacobian.
    m = [row.copy() for row in rows]
    eps = math.sqrt(sys.float_info.epsilon) * max(
        (abs(x) for row in m for x in row), default=1.0
    )
    rank = 0
    for col in range(n):
        if rank == len(m):
            break
        pivot = max(range(rank, len(m)), key=lambda j: abs(m[j][col]))
        if abs(m[pivot][col]) <= eps:
            continue
        m[rank], m[pivot] = m[pivot], m[rank]
        for j in range(rank + 1, len(m)):
            factor = m[j][col] / m[rank][col]
            for k in range(col + 1, n):
                m[j][k] -= factor * m[rank][k]
        rank += 1
    return rank


class PointGraph:
    def __init__(self, request, *, default_dimension=2):
        self.unknowns = [name(s) for s in request["unknowns"]]
        self.known = request["known_m"]
        relations = request["constraints"]
        if (
            not relations
            or not self.unknowns
            or len(self.unknowns) > 64
            or len(relations) > 128
        ):
            raise Rejection("SOLVER_GRAPH_SIZE")
        if (
            len(set(self.unknowns)) != len(self.unknowns)
            or set(self.unknowns) & self.known.keys()
        ):
            raise Rejection("INVALID_UNKNOWNS")
        if any(not isinstance(r, dict) for r in relations):
            raise Rejection("INVALID_CONSTRAINT")
        self.d = dimension(relations, default_dimension)
        self.points, self.equations, self.symbols = [], [], []
        self._point_ids = {}
        self.slots = {s: [] for s in self.unknowns}
        self.tol = length(request["tolerance_m"])
        if not 0 < self.tol <= GEOMETRY_M:
            raise Rejection("INVALID_SOLVER_TOLERANCE")
        for r in relations:
            self._relation(r)
        self.design_equations = self.equations.copy()
        self._bind_coordinates()
        if not all(self.slots.values()):
            raise Rejection("UNDERCONSTRAINED", "unused output symbol")

    def _symbol(self, token):
        if not isinstance(token, str) or not token.startswith("$"):
            raise Rejection("EXPECTED_SYMBOL")
        key = name(token[1:])
        if key not in self.known and key not in self.slots:
            raise Rejection("UNKNOWN_SYMBOL", key)
        return key

    def _native_point(self, values, fixed):
        if any(abs(x) > WORLD_M for x in values):
            raise Rejection("WORLD_BOUNDS")
        self.points.append({"at": list(values), "fixed": fixed})
        return len(self.points) - 1

    def _point(self, keys):
        if keys in self._point_ids:
            return self._point_ids[keys]
        # A small nonzero starting pose breaks the zero-distance singularity. A unique
        # solution must still be certified from native output; seeds are never returned.
        at = [
            0.0
            if k is None
            else length(self.known[k])
            if k in self.known
            else (self.unknowns.index(k) + 1) * 0.001
            for k in keys
        ]
        i = self._native_point(at, all(k not in self.slots for k in keys))
        self._point_ids[keys] = i
        self.symbols.append(keys)
        for axis, k in enumerate(keys):
            if k in self.slots:
                self.slots[k].append((i, axis))
        return i

    def _axis(self, axis):
        return [float(i == axis) for i in range(self.d)]

    def _projection(self, a, b, direction, value=0.0):
        self.equations.append(
            {
                "type": "projection",
                "a": a,
                "b": b,
                "direction": direction,
                "value": value,
            }
        )

    def _relation(self, row):
        kind = row.get("kind")
        if not isinstance(kind, str) or kind not in FORMS:
            raise Rejection("UNSUPPORTED_CONSTRAINT")
        if kind == "equal_length":
            if set(row) - {"kind", "known", "unknown"} or "known" not in row:
                raise Rejection("INVALID_CONSTRAINT")
            target = row.get(
                "unknown", self.unknowns[0] if len(self.unknowns) == 1 else None
            )
            source = name(row["known"])
            if name(target) not in self.slots or source not in self.known:
                raise Rejection("INVALID_EQUAL_LENGTH")
            rest = (None,) * (self.d - 1)
            a = self._point((source,) + rest)
            b = self._point((target,) + rest)
            # Only the first coordinate is a dimension in this relation.
            self._projection(a, b, self._axis(0))
            return
        if set(row) != {"kind", *FORMS[kind]} or any(
            not isinstance(row[k], list) or len(row[k]) != self.d for k in ("a", "b")
        ):
            raise Rejection("INVALID_CONSTRAINT", kind)
        a, b = [self._point(tuple(self._symbol(t) for t in row[k])) for k in ("a", "b")]
        if kind == "coincident":
            self.equations.append({"type": "coincident", "a": a, "b": b})
            return
        key = self._symbol(row["value"])
        if key not in self.known:
            raise Rejection("UNBOUND_DRIVING_DIMENSION", key)
        v = length(self.known[key])
        if kind == "distance":
            if v < 0:
                raise Rejection("NEGATIVE_DISTANCE")
            if v == 0:
                self.equations.append({"type": "coincident", "a": a, "b": b})
            else:
                self.equations.append({"type": "distance", "a": a, "b": b, "value": v})
            return
        axis = "xyz".index(kind[-1])
        if axis >= self.d:
            raise Rejection("SOLVER_POINT_DIMENSION")
        self._projection(a, b, self._axis(axis), v)

    def _bind_coordinates(self):
        anchors = {}

        def fixed(at):
            k = tuple(at)
            if k not in anchors:
                anchors[k] = self._native_point(k, True)
            return anchors[k]

        for p, keys in enumerate(self.symbols):
            if self.points[p]["fixed"]:
                continue
            for axis, k in enumerate(keys):
                if k not in self.slots:
                    a = fixed(self.points[p]["at"])
                    self._projection(a, p, self._axis(axis))
        for entries in self.slots.values():
            if len(entries) < 2:
                continue
            first, axis = entries[0]
            if all(ax == axis for _, ax in entries):
                for other, _ in entries[1:]:
                    self._projection(first, other, self._axis(axis))
            else:
                # A diagonal auxiliary point represents one scalar on every axis.
                v = self.points[first]["at"][axis]
                diagonal = self._native_point([v] * self.d, False)
                origin = fixed([0.0] * self.d)
                for ax in range(1, self.d):
                    direction = [0.0] * self.d
                    direction[0], direction[ax] = math.sqrt(0.5), -math.sqrt(0.5)
                    self._projection(origin, diagonal, direction)
                for other, ax in entries:
                    self._projection(diagonal, other, self._axis(ax))

    def packet(self, sign=1):
        eqs = [
            dict(e, value=e["value"] * sign) if e["type"] == "projection" else e
            for e in self.equations
        ]
        return {
            "dimension": self.d,
            "tolerance_m": self.tol,
            "extent_m": 2 * WORLD_M,
            "points": self.points,
            "equations": eqs,
        }

    def _derivatives(self, e, points):
        a, b = e["a"], e["b"]
        delta = [y - x for x, y in zip(points[a], points[b])]
        if e["type"] == "coincident":
            return [(delta[i], self._axis(i)) for i in range(self.d)]
        if e["type"] == "projection":
            g = e["direction"]
            return [(sum(x * y for x, y in zip(delta, g)) - e["value"], g)]
        magnitude = math.hypot(*delta)
        return [
            (
                magnitude - e["value"],
                [v / magnitude for v in delta] if magnitude else [0.0] * self.d,
            )
        ]

    def certify(self, response):
        if not isinstance(response, dict) or response.get("status") != "solved":
            raise Rejection(
                "CONSTRAINTS_UNSOLVED",
                (
                    response.get("code", "NATIVE_UNSOLVED")
                    if isinstance(response, dict)
                    else "NATIVE_REPLY"
                ),
            )
        points = response.get("points")
        if (
            not isinstance(points, list)
            or len(points) != len(self.points)
            or any(not isinstance(p, list) or len(p) != self.d for p in points)
        ):
            raise Rejection("INVALID_SOLVER_READBACK")
        points = [[length(v) for v in p] for p in points]
        if any(abs(v) > WORLD_M for p in points for v in p):
            raise Rejection("WORLD_BOUNDS")
        errors = [
            math.dist(p, spec["at"])
            for p, spec in zip(points, self.points)
            if spec["fixed"]
        ]
        for e in self.equations:
            residuals = [r for r, _ in self._derivatives(e, points)]
            errors.append(math.hypot(*residuals))
        for entries in self.slots.values():
            vals = [points[index][axis] for index, axis in entries]
            errors.append(max(vals) - min(vals))
        rows = []
        for e in self.design_equations:
            for _, gradient in self._derivatives(e, points):
                deriv = dict.fromkeys(self.unknowns, 0.0)
                for point, sign in ((e["a"], -1), (e["b"], 1)):
                    for k, g in zip(self.symbols[point], gradient):
                        if k in deriv:
                            deriv[k] += sign * g
                rows.append(list(deriv.values()))
        dof = len(self.unknowns) - matrix_rank(rows, len(self.unknowns))
        error = max(errors, default=0.0)
        if error > self.tol:
            raise Rejection("UNCERTIFIED_SOLUTION", f"max_residual_m={error:g}")
        if dof:
            raise Rejection("UNDERCONSTRAINED", f"degrees_of_freedom={dof}")
        values = {
            k: points[entries[0][0]][entries[0][1]] for k, entries in self.slots.items()
        }
        return {
            "status": "solved",
            "values_m": values,
            "degrees_of_freedom": 0,
            "max_residual_m": error,
        }
