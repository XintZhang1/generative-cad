"""Compile versioned, symbolic drawing requirements independently of the CAD sequence."""

from dataclasses import asdict, dataclass
from copy import deepcopy

from history import DesignError
from symbolic import NAME

SCHEMA = "cad-drawing/1"


class DrawingError(DesignError):
    def __init__(self, code, path, detail, **evidence):
        self.diagnostic = {"source": "drawing_compiler", "code": code, "path": path,
                           "detail": detail, **evidence}
        self.rewind = None
        super().__init__(f"{code} at {path}: {detail}")


@dataclass(frozen=True)
class AxialOpening:
    id: str
    diameter: str
    datum: str
    inset: str | None = None
    op = "axial.opening"


@dataclass(frozen=True)
class AssemblyMobility:
    id: str
    motion: str
    op = "assembly.mobility"


@dataclass(frozen=True)
class AxialProfile:
    id: str
    stock: str
    pilot: str
    entry: str
    depth: str | None = None
    included: str | None = None
    op = "axial.profile"


@dataclass(frozen=True)
class MountOpening:
    id: str
    width: str
    op = "assembly.port_width"


@dataclass(frozen=True)
class DrawingPlan:
    checks: tuple

    def export(self):
        return {"schema": SCHEMA, "instructions": [
            {"op": c.op, **{k: v for k, v in asdict(c).items() if v is not None}}
            for c in self.checks]}

    def describe(self, active):
        """Drawing semantics supplement dimensional analysis. A length can be a diameter or a radius."""
        if not self.checks:
            return {}
        facts = {"ir": self.export()}
        diameters = {c.diameter for c in self.checks if isinstance(c, AxialOpening)}
        if diameters:
            facts["circular_features"] = {
                "cboreHole": ["through diameter", "entry diameter", "flat recess depth"],
                "cskHole": ["through diameter", "entry diameter", "included angle"],
                "circle": ["radius"], "hole": ["diameter", "optional depth"],
                "placement": "An empty workplane stack uses its origin. A solid on the stack places point features at its centre.",
            }
        if active and active.get("op") == "circle":
            args = active.get("args", [])
            radius = args[0] if args else active.get("kwargs", {}).get("radius")
            if isinstance(radius, str) and radius in diameters:
                facts["advisory"] = {"code": "RADIUS_USES_DRAWING_DIAMETER",
                                     "feature": active["id"], "symbol": radius,
                                     "effect": "This circle has twice the specified opening diameter."}
        return {"drawing_program": facts}


class DrawingCompiler:
    """One document-local IR cache, with dimension types as dependencies and values late bound."""

    def __init__(self):
        self.source = self.plan = None
        self.dimensions = ()

    def compile(self, doc):
        source = doc.get("drawing_contract")
        if source is None and "drawing_contract" not in doc:
            return DrawingPlan(())
        if not isinstance(source, dict) or source.get("schema") != SCHEMA:
            raise DrawingError("DRAWING_SCHEMA", "/drawing_contract", f"Expected {SCHEMA}.")
        checks = source.get("checks")
        if set(source) != {"schema", "checks"} or not isinstance(checks, list) or not checks:
            raise DrawingError("DRAWING_CHECKS", "/drawing_contract/checks", "Supply a nonempty check list.")

        def declared(name, unit):
            return (name in doc.get("bindings", {}) or name in doc.get("relations", {})
                    ) and doc.get("quantities", {}).get(name) == unit

        features = {f.get("id") for f in doc.get("history", ()) if isinstance(f, dict)}
        mount = doc.get("mount")
        has_mount = isinstance(mount, dict) and {"part_face", "part_axis"} <= mount.keys()
        if (self.source == source and all(declared(k, u) for k, u in self.dimensions)
                and all(c.stock in features for c in self.plan.checks if isinstance(c, AxialProfile))
                and (has_mount or not any(isinstance(c, MountOpening) for c in self.plan.checks))):
            return self.plan
        ids, refs, ir = set(), set(), []

        def dimension(row, field, unit, path):
            ref = row.get(field)
            if not isinstance(ref, str) or not ref.startswith("$") or not NAME.fullmatch(ref[1:]):
                raise DrawingError("DRAWING_SYMBOL", path + "/" + field, "Expected a symbolic reference.")
            if ref[1:] not in doc.get("bindings", {}) and ref[1:] not in doc.get("relations", {}):
                raise DrawingError("DRAWING_UNKNOWN_SYMBOL", path + "/" + field, f"Unknown drawing symbol {ref}.")
            if not declared(ref[1:], unit):
                raise DrawingError("DRAWING_UNIT", path + "/" + field, f"{ref} must have quantity {unit}.")
            refs.add((ref[1:], unit))

        for index, row in enumerate(checks):
            path = f"/drawing_contract/checks/{index}"
            if not isinstance(row, dict):
                raise DrawingError("DRAWING_TYPE", path, "Expected an instruction.")
            name, op = row.get("id"), row.get("op")
            if not isinstance(name, str) or not NAME.fullmatch(name) or name in ids:
                raise DrawingError("DRAWING_ID", path + "/id", "Expected a unique check identifier.")
            ids.add(name)
            if op == AxialOpening.op:
                if set(row) - {"op", "id", "diameter", "datum", "inset"} or row.get("datum") not in ("top", "bottom"):
                    raise DrawingError("DRAWING_OPERANDS", path, "Use a horizontal end datum, a diameter and optional inset.")
                for field in ("diameter", "inset") if "inset" in row else ("diameter",):
                    dimension(row, field, "length", path)
                ir.append(AxialOpening(name, row["diameter"], row["datum"], row.get("inset")))
            elif op == AxialProfile.op:
                base = {"id", "op", "stock", "pilot", "entry"}
                if set(row) not in (base | {"depth"}, base | {"included"}):
                    raise DrawingError("DRAWING_OPERANDS", path, "Provide the stock, both diameters and recess depth or included angle.")
                if not isinstance(row["stock"], str) or row["stock"] not in features:
                    raise DrawingError("DRAWING_STOCK", path + "/stock", "Reference a supplied stock feature.")
                for field in ("pilot", "entry", "depth" if "depth" in row else "included"):
                    dimension(row, field, "angle_deg" if field == "included" else "length", path)
                ir.append(AxialProfile(name, row["stock"], row["pilot"], row["entry"], row.get("depth"), row.get("included")))
            elif op == MountOpening.op:
                if set(row) != {"op", "id", "width"} or not has_mount:
                    raise DrawingError("DRAWING_OPERANDS", path, "Specify the moving plate interface and its opening width.")
                dimension(row, "width", "length", path)
                ir.append(MountOpening(name, row["width"]))
            elif op == AssemblyMobility.op:
                if set(row) != {"op", "id", "motion"} or row.get("motion") not in ("fixed", "slide"):
                    raise DrawingError("DRAWING_OPERANDS", path, "Specify fixed or slide for the planar two-pin interface.")
                ir.append(AssemblyMobility(name, row["motion"]))
            else:
                raise DrawingError("DRAWING_OPCODE", path + "/op", "Unregistered drawing instruction.")
        self.source, self.dimensions, self.plan = deepcopy(source), tuple(sorted(refs)), DrawingPlan(tuple(ir))
        return self.plan


def evaluate(plan, state):
    from cad_bore_check import axial_profile, axial_stations
    from native_faults import component

    if not plan.checks:
        return {}
    stations = [c for c in plan.checks if isinstance(c, AxialOpening)]
    with component("geometry"):
        measured = axial_stations(state, stations) if stations else {}
    rows = []
    for check in plan.checks:
        if isinstance(check, AxialOpening):
            result = measured[check.id]
        elif isinstance(check, AxialProfile):
            with component("geometry"):
                result = axial_profile(state, check)
        elif isinstance(check, MountOpening):
            from cad_bore_check import mount_opening_width

            with component("geometry"):
                result = mount_opening_width(state, check.width)
        else:
            assembly = state.assembly
            expected = int(check.motion == "slide")
            matched = assembly.get("status") == "verified" and assembly.get("pose_dof") == expected
            result = {"code": "OK" if matched else "MOBILITY_MISMATCH",
                      "expected_motion": check.motion, "observed_dof": assembly.get("pose_dof"),
                      "interface_status": assembly.get("status")}
        rows.append({"id": check.id, "op": check.op, **result})
    checks = {"schema": SCHEMA, "checks": rows, "status": "verified" if all(r["code"] == "OK" for r in rows) else "unmet"}
    if (checks["status"] == "verified" and any(isinstance(c, MountOpening) for c in plan.checks)
            and state.assembly.get("status") == "verified" and not state.document.get("assembly_constraints")):
        checks["available_decision"] = {"kind": "mate", "constraints": "@solved"}
    return {"drawing_checks": checks}


def require_passed(result):
    checks = result.get("drawing_checks", {})
    if checks.get("status") == "unmet":
        failed = [r for r in checks["checks"] if r["code"] != "OK"]
        raise DrawingError("DRAWING_UNMET", "/drawing_contract/checks",
                           "The current solid or assembly misses these drawing requirements.", failed=failed)
