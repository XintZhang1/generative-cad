"""Civil work orders, prepared designer geometry and drawing-side acceptance checks.

Only source() is visible to the decision loop. The independent target solids and
dimension interventions below belong to the reviewer and offline evaluation.
"""

import json
from math import cos, radians, sin, tan
from pathlib import Path

import cadquery as cq

from cad_environment import CadEnvironment
from passage_sources import WORK_ORDERS, task_for
from quality_oracle import solid_equal
from quality.rover_drawing import JOBS as ROVER
from source_history import TRANSITIONS

ROOT = Path(__file__).resolve().parents[1]
REVIEWER = "Codex-authored drawing and automated OCCT/SolveSpace acceptance"
ORDERS = {
    "pump_seal_gland": ("Machine the centred stepped seat in the pump seal carrier. The pilot of diameter $shaft passes through. The flat-bottom seal recess has diameter $seat and depth $recess from the top face. Preserve the outside and the lower face.", {"shaft": .012, "seat": .024, "recess": .004}, {"seat": .027}),
    "cart_access_cover": ("Machine the centre fastening of the service cart access cover. Keep the lower face flat. The through clearance is $pilot, the flush top countersink has major diameter $head and included angle $included.", {"pilot": .006, "head": .014, "included": 90}, {"included": 82}),
    "robot_cable_saddle": ("Cut a blind, flat-bottom capsule pocket centred on the robot cable saddle's upper face. Its overall length along X is $pocket_length, its full width is $pocket_width, and it extends $depth below the top. Preserve the floor and exterior.", {"pocket_length": .041, "pocket_width": .012, "depth": .004}, {"depth": .006}),
    "inspection_port_gasket": ("Finish the inspection port gasket. The elliptical outside is supplied. Cut a concentric elliptical through aperture with semiaxes $aperture_x along X and $aperture_y along Y. Preserve the whole outside rim.", {"aperture_x": .026, "aperture_y": .012}, {"aperture_y": .014}),
    "conveyor_return_roller": ("Blend both external circular end edges of the solid conveyor return roller with the same tangent radius $blend. Keep both end faces flat in their centres and the intervening running surface cylindrical.", {"blend": .002}, {"blend": .003}),
    "camera_guide_collar": ("Give both circular rims of the upper annular face of the camera guide collar an equal-leg straight entry chamfer of $lead. The lower seating face and its two edges must stay square.", {"lead": .0015, "pilot": .014}, {"lead": .0023}),
    "ventilation_transition": ("Finish the solid pattern for the ventilation transition from its prepared pair of circular station wires. Join them with a straight tapered wall, closing both ends. Preserve both station radii and their axial separation.", {"inlet": .036, "outlet": .022, "rise": .065}, {"outlet": .027}),
    "actuator_stepped_spindle": ("Turn the supplied closed meridian of the inspection actuator spindle through a complete revolution about the Z axis. Preserve the step shoulder and both flat ends.", {"base_radius": .020, "tip_radius": .011, "shoulder_z": .016, "end_z": .043, "zero": 0}, {"shoulder_z": .020}),
    "terminal_protection_cup": ("Hollow the circular terminal cover from its upper face. Leave a constant wall and bottom thickness $wall; the outer cylinder, lower face and overall height must remain as supplied.", {"wall": .0025}, {"wall": .0035}),
    "index_table_flange": ("Drill the index-table flange from the supplied top plane. Put $count equally spaced through holes of diameter $pilot on bolt-circle radius $pitch_radius over $sweep; the first is on positive X at $start_angle. Leave the centre solid.", {"count": 5, "pilot": .0045, "pitch_radius": .019, "sweep": 360, "start_angle": 0}, {"count": 7}),
}
ASSEMBLIES = {"bicycle_sliding_mount": 1, "robot_dowel_mount": 0}
SHIPS = {
    "napa_trim_transfer": ("napa", "window-2"),
    "kcs_trim_transfer": ("kcs", "window-1"),
    "kcs_accommodation_water": ("kcs", "window-2"),
}
STEP_ORDERS = {
    "prusa_extruder_body": "Original Prusa MK3S extruder body",
    "prusa_y_motor_holder": "Original Prusa MK3S Y-axis motor holder",
}
FRAME = "gunnerus_frame_zero"
ALL = [*ORDERS, *ASSEMBLIES, *SHIPS, FRAME, *STEP_ORDERS, *ROVER, *TRANSITIONS]


def steps(rows):
    return [
        {"id": identifier, "op": op, **({"on": receiver} if receiver else {}),
         **({"args": args} if args else {})}
        for identifier, receiver, op, *args in rows
    ]


def document(name):
    if name in TRANSITIONS:
        from source_history import document as original_document
        return original_document(name)
    if name in ROVER:
        from quality.rover_drawing import document as rover_document
        return rover_document(name)
    if name == FRAME:
        from quality.gunnerus_section import document as frame_document
        return frame_document()
    if name in STEP_ORDERS:
        from source_stock import catalog
        cut = catalog()[name]["suppressed_opening"]
        return {"dialect": "cadquery-2.8", "units": "m", "step_stock": name,
                "bindings": {"clearance_diameter": cut["diameter_mm"]/1000},
                "quantities": {"clearance_diameter": "length"},
                "history": [{"id": "drilling_datum", "op": "Workplane"}],
                "context": f"Restore the missing cylindrical clearance bore in the supplied {STEP_ORDERS[name]}. "
                           "The imported solid is on the prepared drilling datum with the origin at the requested entry. "
                           "Restore the through opening using $clearance_diameter. Preserve all other material and features."}
    if name in ASSEMBLIES:
        doc = json.loads((ROOT / "examples/bicycle_mount.json").read_bytes())
        if name == "bicycle_sliding_mount":
            doc["context"] = ("During trial fitting the bicycle bottle carrier must slide continuously along the down tube, "
                              "with both frame pins engaged and no locking mate at this stage. The drawing calls for two "
                              "through capsule slots along the mounting baseline, centred at the pair of mount points. "
                              "Each slot has overall length $slot_length and full width $diameter. The mating pins have "
                              "diameter $pin_diameter. Keep the plate between the slots intact. Adopt the sliding mates "
                              "when the assembled plate retains one degree of freedom and the specified $travel.")
        if name == "robot_dowel_mount":
            doc.pop("scene")
            doc["context"] = ("Locate the robot inspection head on its fixed datum plate using two round "
                              "through dowel bores at the supplied points and diameter. Commit the fixed "
                              "assembly mates. No sliding travel is required.")
            doc["mount"].update(motion="fixed", datum_names=["base datum"], required_travel="$zero")
        motion = "slide" if ASSEMBLIES[name] else "fixed"
        doc["drawing_contract"] = {"schema": "cad-drawing/1", "checks": [
            {"id": "guided_pose", "op": "assembly.mobility", "motion": motion}]}
        if name == "bicycle_sliding_mount":
            doc["drawing_contract"]["checks"].append({"id": "clearance", "op": "assembly.port_width",
                                                     "width": doc["mount"]["diameter"]})
        return doc
    task, sizes, _ = ORDERS[name]
    stock = [("xy", None, "Workplane", "XY")]
    if name == "ventilation_transition":
        stock += [("lower", "xy", "circle", "$inlet"), ("station", "lower", "workplane", "$rise"),
                  ("upper", "station", "circle", "$outlet")]
        bindings = sizes.copy()
    elif name == "actuator_stepped_spindle":
        stock = [("meridian", None, "Workplane", "XZ"),
                 ("outline", "meridian", "polyline", [
                     ["$zero", "$zero"], ["$base_radius", "$zero"], ["$base_radius", "$shoulder_z"],
                     ["$tip_radius", "$shoulder_z"], ["$tip_radius", "$end_z"], ["$zero", "$end_z"]]),
                 ("profile", "outline", "close")]
        bindings = sizes.copy()
    else:
        bindings = {"height": .018, **sizes}
        if name in {"cart_access_cover", "robot_cable_saddle"}:
            bindings.update(length=.085, width=.048)
            stock += [("blank", "xy", "box", "$length", "$width", "$height")]
        elif name == "inspection_port_gasket":
            bindings.update(outer_x=.037, outer_y=.022, height=.003)
            stock += [("contour", "xy", "ellipse", "$outer_x", "$outer_y"),
                      ("blank", "contour", "extrude", "$height")]
        else:
            bindings.update(radius=.028)
            stock += [("blank", "xy", "cylinder", "$height", "$radius")]
        if name == "camera_guide_collar":
            stock += [("top", "blank", "faces", ">Z"), ("axis", "top", "workplane"),
                      ("collar", "axis", "hole", "$pilot")]
        elif name not in {"terminal_protection_cup", "conveyor_return_roller"}:
            stock += [("top", "blank", "faces", ">Z"), ("plane", "top", "workplane")]
    quantities = {k: ("angle_deg" if k in {"included", "sweep", "start_angle"} else
                      "count" if k == "count" else "length") for k in bindings}
    doc = {"dialect": "cadquery-2.8", "units": "m", "history": steps(stock),
           "bindings": bindings, "quantities": quantities, "context": task}
    if name in {"pump_seal_gland", "cart_access_cover"}:
        top, bottom = ("$seat", "$shaft") if name == "pump_seal_gland" else ("$head", "$pilot")
        gauges = [{"id": "entry", "op": "axial.opening", "datum": "top", "diameter": top},
                  {"id": "exit", "op": "axial.opening", "datum": "bottom", "diameter": bottom}]
        if name == "pump_seal_gland":
            gauges.append({"id": "shoulder", "op": "axial.opening", "datum": "top",
                           "inset": "$recess", "diameter": "$shaft"})
        gauges.append({"id": "profile", "op": "axial.profile", "stock": "blank", "pilot": bottom,
                       "entry": top, **({"depth": "$recess"} if name == "pump_seal_gland" else {"included": "$included"})})
        doc["drawing_contract"] = {"schema": "cad-drawing/1", "checks": gauges}
    return doc


def source(name):
    if name in SHIPS:
        fixture, order = SHIPS[name]
        return {"fixture": fixture, "work_order": order, "context": task_for(fixture, order), "reviewer": REVIEWER,
                "reference_work_order": name}
    return {"document": document(name), "reviewer": REVIEWER, "reference_work_order": name}


def certify(name, record, native_proof):
    """Recreate the evaluation from the immutable work order and the actually adopted actions."""
    if name not in ALL or any(e["kind"] == "designer_edit" for e in record["events"]):
        raise ValueError("This reference drawing evaluator needs its original, unedited work order.")
    given, expected = record["source"], source(name)
    if name in SHIPS:
        same = all(given.get(k) == expected[k] for k in ("fixture", "work_order", "context"))
    else:
        # Drawing compiler diagnostics evolve independently of input geometry and design intent.
        geometry_keys = ("context", "history", "bindings", "quantities", "relations", "units", "step_stock", "source_transition", "mount")
        same = all(given.get("document", {}).get(k) == expected["document"].get(k) for k in geometry_keys)
    if not same:
        raise ValueError(f"Published input does not belong to work order {name}.")
    actions = [e["decision"] for e in record["events"] if e["kind"] == "accepted"]
    checks = drawing_check(name, actions, native_proof)
    if not checks or any(value is not True for value in checks.values()):
        raise ValueError(f"Independent reference drawing failed for {name}: {checks}")
    return {"schema": "cad-work-order/1", "work_order": name, "checks": checks}


def expected_solid(name, bindings):
    """Independent drawing geometry in kernel millimetres. No candidate or prompt is used."""
    d = {k: (v if k in {"included", "count", "start_angle", "sweep"} else 1000*v)
         for k, v in bindings.items()}
    h = d.get("height", 0)
    origin = cq.Vector(0, 0, -h/2)
    up = cq.Vector(0, 0, 1)

    def cylinder(r, height, z, x=0, y=0):
        return cq.Solid.makeCylinder(r, height, cq.Vector(x, y, z), up)

    if name == "ventilation_transition":
        return cq.Solid.makeCone(d["inlet"], d["outlet"], d["rise"])
    if name == "actuator_stepped_spindle":
        base = cylinder(d["base_radius"], d["shoulder_z"], 0)
        return base.fuse(cylinder(d["tip_radius"], d["end_z"] - d["shoulder_z"], d["shoulder_z"])).clean()
    if name == "inspection_port_gasket":
        ring = cq.Workplane("XY").ellipse(d["outer_x"], d["outer_y"]).extrude(h).val()
        return ring.cut(cq.Workplane("XY").ellipse(d["aperture_x"], d["aperture_y"]).extrude(h).val())
    if name in {"cart_access_cover", "robot_cable_saddle"}:
        blank = cq.Solid.makeBox(d["length"], d["width"], h, cq.Vector(-d["length"]/2, -d["width"]/2, -h/2))
    else:
        blank = cq.Solid.makeCylinder(d["radius"], h, origin, up)
    if name == "pump_seal_gland":
        return blank.cut(cylinder(d["shaft"]/2, h, -h/2)).cut(cylinder(d["seat"]/2, d["recess"], h/2-d["recess"]))
    if name == "cart_access_cover":
        small, large = d["pilot"]/2, d["head"]/2
        dep = (large-small)/tan(radians(d["included"]/2))
        cone = cq.Solid.makeCone(small, large, dep, cq.Vector(0, 0, h/2-dep), up)
        return blank.cut(cylinder(small, h, -h/2)).cut(cone)
    if name == "robot_cable_saddle":
        r, dep = d["pocket_width"]/2, d["depth"]
        span = d["pocket_length"] - 2*r
        bottom = h/2-dep
        tool = cq.Solid.makeBox(span, 2*r, dep, cq.Vector(-span/2, -r, bottom))
        for x in (-span/2, span/2):
            tool = tool.fuse(cylinder(r, dep, bottom, x))
        return blank.cut(tool.clean()).clean()
    if name == "conveyor_return_roller":
        return blank.fillet(d["blend"], [e for e in blank.Edges() if e.geomType() == "CIRCLE"])
    if name == "camera_guide_collar":
        ring = blank.cut(cylinder(d["pilot"]/2, h, -h/2)).Solids()[0]
        upper = [e for e in ring.Edges() if e.geomType() == "CIRCLE" and e.Center().z > 0]
        return ring.chamfer(d["lead"], None, upper)
    if name == "terminal_protection_cup":
        return blank.cut(cylinder(d["radius"]-d["wall"], h-d["wall"], -h/2+d["wall"]))
    if name == "index_table_flange":
        for i in range(d["count"]):
            a = radians(d["start_angle"] + i * d["sweep"] / d["count"])
            blank = blank.cut(cylinder(d["pilot"]/2, h, -h/2, d["pitch_radius"]*cos(a), d["pitch_radius"]*sin(a)))
        return blank
    raise KeyError(name)


def drawing_check(name, decisions, proof):
    if name in TRANSITIONS:
        return {"complete_saved_successor": proof.get("history_reference", {}).get("status") == "verified"}
    if name in ROVER:
        from quality.rover_drawing import check
        return check(name, decisions)
    if name == FRAME:
        from quality.gunnerus_section import check
        return check(decisions)
    if name in STEP_ORDERS:
        return {"complete_original_STEP": proof.get("step_reference", {}).get("status") == "verified"}
    if name in SHIPS:
        fixture, window = SHIPS[name]
        role = next(role for key, _, role in WORK_ORDERS[fixture] if key == window)
        from passage_sources import load_fixture
        ref = load_fixture(fixture).scene.route_symbols[role][0]
        return {"selected_route": proof["material_at_route"][ref] is False,
                "other_route_retained": list(proof["material_at_route"].values()).count(True) == 1,
                "four_native_interventions": len(proof["passed_interventions"]) == 4}
    checks = {}
    if name in ASSEMBLIES:
        a = proof["assembly"]
        checks.update(verified_mates=a["status"] == "verified", required_travel=a["required_travel_met"],
                      drawing_mobility=a["pose_dof"] == ASSEMBLIES[name])
    changed = {"frame_pitch": .070} if name in ASSEMBLIES else ORDERS[name][2]
    for label, changes in [("nominal_solid", {}), ("dimension_intervention_solid", changed)]:
        doc = document(name)
        doc["bindings"].update(changes)
        env = CadEnvironment(doc)
        state = env.initial
        for decision in decisions:
            state = env.apply(state, decision)
        env.finish(state)
        target = mount_solid(doc, ASSEMBLIES[name]) if name in ASSEMBLIES else expected_solid(name, doc["bindings"])
        checks[label] = solid_equal(state.execution.construction_shape, target.wrapped)
    return checks


def mount_solid(doc, sliding):
    from mount_dimensions import length_mm

    size = lambda name: length_mm(doc, "$" + name)
    plane = cq.Workplane("XY")
    part = plane.rect(size("length"), size("width")).extrude(size("thickness")).val()
    for side in (-1, 1):
        centre = plane.center(side * size("part_half"), 0)
        profile = (centre.slot2D(size("slot_length"), size("diameter"))
                   if sliding else centre.circle(size("diameter") / 2))
        part = part.cut(profile.extrude(size("thickness")).val())
    return part


def mounting_stock_check(name, observation, decisions, proposed):
    """Reject irreversible overcut against the drawing without prescribing any operation."""
    if name not in ASSEMBLIES or proposed["kind"] != "cad" or observation["kernel"].get("solids") != 1:
        return None
    from local_topology import GEOMETRIC_MM
    env = CadEnvironment(document(name))
    node = env.initial
    for decision in [*decisions, proposed]:
        node = env.apply(node, decision)
    target = mount_solid(node.document, ASSEMBLIES[name])
    actual = cq.Shape.cast(node.execution.construction_shape)
    if target.cut(actual).Volume() > target.Area() * GEOMETRIC_MM:
        return ("This cut removes stock outside the two required mounting openings. "
                "Both opening centres are the two declared mount points. Keep the middle of the plate solid.")
    return None
