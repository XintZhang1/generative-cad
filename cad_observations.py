"""Measurements for a decision round. Numeric design bindings stay in the CAD document."""

from collections import Counter
from math import isfinite

import cadquery as cq
from OCP.Precision import Precision

from cad_sequence import geometry, replay
from history import DesignError
from native_faults import BackendFault
from local_topology import GEOMETRIC_MM, MM_PER_M
from symbolic import NeedValues, value


def symbol_table(doc):
    table = {}
    for name in sorted(set(doc["bindings"]) | set(doc["relations"])):
        row = {"quantity": doc.get("quantities", {}).get(name, "undeclared")}
        if name in doc["relations"]:
            row["equation"] = doc["relations"][name]
        try:
            value(doc, "$" + name)
            row["state"] = "resolved"
        except NeedValues as exc:
            row.update(state="unbound", needs=exc.names)
        except DesignError as exc:
            row.update(state="invalid", error=str(exc))
        table[name] = row
    return table


def shape_facts(shape):
    if shape is None:
        return {"status": "no_shape"}
    obj = cq.Shape.cast(shape)
    return {
        "status": "measured",
        "valid": obj.isValid(),
        "solids": len(obj.Solids()),
        "edges": len(obj.Edges()),
        "face_types": dict(
            sorted(Counter(face.geomType() for face in obj.Faces()).items())
        ),
    }


def feature_facts(execution, name):
    if execution is None or name not in execution.objects:
        raise DesignError("Inspect an existing feature ID.")
    obj = execution.objects[name]
    raw, _ = geometry(obj)
    return {"id": name, "receiver_type": type(obj).__name__, **shape_facts(raw)}


def topology_page(execution, target):
    from local_topology import topology, topology_shape

    parts = target.split("/")
    if (
        len(parts) != 4
        or parts[2] not in {"edges", "faces", "loops", "vertices", "regions", "shells"}
        or not parts[3].isdecimal()
    ):
        raise DesignError("Use topology/feature/collection/nonnegative_offset.")
    _, name, key, raw_offset = parts
    if execution is None or name not in execution.objects:
        raise DesignError("Unknown feature.")
    raw, _ = geometry(execution.objects[name])
    if raw is None:
        raise DesignError("Feature has no native shape.")
    try:
        record = topology(topology_shape(raw))
    except ValueError as exc:
        raise BackendFault("geometry", "local_topology_invariant", str(exc)) from exc
    start, rows = int(raw_offset), record[key]
    return {
        "feature": name,
        "collection": key,
        "units": "m",
        "bounds_m": record["bounds_m"],
        "count": len(rows),
        "rows": rows[start : start + 24],
        "next_offset": start + 24 if start + 24 < len(rows) else None,
    }


def traction_check(execution, setup):
    if setup is None:
        return {"status": "not_configured"}
    if (
        not isinstance(setup, dict)
        or set(setup)
        - {
            "load_face",
            "support_face",
            "normal_force_n",
            "allowable_traction_pa",
            "required",
        }
        or type(setup.get("required", False)) is not bool
    ):
        raise DesignError("Invalid cae_setup.")
    info = {
        "source": "OCCT face area / nominal normal traction",
        "required": setup.get("required", False),
    }
    numbers = [setup.get(k) for k in ("normal_force_n", "allowable_traction_pa")]
    selectors = [setup.get(k) for k in ("load_face", "support_face")]
    if (
        any(type(x) not in (float, int) or not isfinite(x) for x in numbers)
        or numbers[1] <= 0
        or any(not isinstance(s, str) or not s for s in selectors)
    ):
        return {**info, "status": "missing_inputs"}
    info.update(load_face=selectors[0], support_face=selectors[1])
    if execution is None or execution.construction_shape is None:
        return {**info, "status": "no_body"}
    body = cq.Shape.cast(execution.construction_shape)
    solids = body.Solids()
    if len(solids) != 1:
        return {**info, "status": "requires_one_solid"}
    try:
        selected = [cq.Workplane(obj=solids[0]).faces(s).vals() for s in selectors]
        if any(len(group) != 1 for group in selected):
            return {**info, "status": "ambiguous_region"}
        load, support = (group[0] for group in selected)
        if (
            load.isSame(support)
            or load.geomType() != "PLANE"
            or support.geomType() != "PLANE"
            or not load.normalAt()
            .toDir()
            .IsOpposite(support.normalAt().toDir(), Precision.Angular_s())
        ):
            return {**info, "status": "requires_opposed_planes"}
        area = load.Area() / MM_PER_M**2
        if not isfinite(area) or area <= 0:
            raise BackendFault(
                "cae",
                "invalid_face_area",
                "A selected planar face has no finite positive area.",
            )
        stress = abs(numbers[0]) / area
        if not isfinite(stress):
            raise BackendFault(
                "cae",
                "nonfinite_traction",
                "Nominal traction overflowed for finite inputs.",
            )
        return {
            **info,
            "status": "within_limit" if stress <= numbers[1] else "over_limit",
            "measurements_si": {"load_area_m2": area, "nominal_traction_pa": stress},
        }
    except (ValueError, TypeError) as exc:
        return {**info, "status": "region_error", "reason": str(exc)}


def mount_observation(current, mount):
    from assembly_constraints import InterfaceError, propose_mates, selected_pair
    from mount_dimensions import length_mm, required_travel

    if current is None or current.construction_shape is None:
        return {"status": "no_body"}
    doc = current.document
    try:
        base = {
            k: doc[k]
            for k in ("dialect", "units", "bindings", "relations", "quantities")
            if k in doc
        }
        frame_shape = replay(
            {**base, "history": mount["frame_history"]}
        ).construction_shape
        if frame_shape is None:
            raise InterfaceError("Frame has no solid.")
        frame, body = (
            cq.Shape.cast(frame_shape),
            cq.Shape.cast(current.construction_shape),
        )
        fixed = selected_pair(frame, mount["frame_face"], mount["frame_axis"])
        part = selected_pair(body, mount["part_face"], mount["part_axis"], moving=True)
        lock = mount.get("lock_offset")
        proof, _ = propose_mates(
            frame,
            fixed,
            body,
            part,
            length_mm(doc, mount["pin_diameter"]),
            length_mm(doc, lock) if lock else None,
            lock,
        )
        travel = proof["travel_interval_m"]
        return {
            "status": "verified",
            "source": "SolveSpace + OCCT",
            "pose_dof": proof["pose_dof"],
            "profile": proof["profile"],
            "constraints": proof["constraints"],
            "clearance_check": proof["clearance_check"],
            "required_travel_met": bool(
                (travel[1] - travel[0]) * MM_PER_M + GEOMETRIC_MM >= required_travel(doc, mount)
            ),
        }
    except (
        InterfaceError,
        DesignError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        return {
            "status": "unresolved",
            "source": "SolveSpace + OCCT",
            "reason": str(exc),
        }
