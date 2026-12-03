"""Recover missing reflected laser-cut contours in NASA/JPL Open Source Rover body drawings."""
from hashlib import sha256

import ezdxf
from cad_environment import CadEnvironment
from local_topology import GEOMETRIC_MM
from quality.gunnerus_section import circles
from source_stock import ROOT, catalog

# Visible source handles, withheld evaluation handles, reflection axis, in the original drawing frame.
JOBS = {
    "rover_back_plate_standoff": (("A24", "A25"), ("A26", "A27"), "x"),
    "rover_front_plate_standoff": (("A24", "A25"), ("A26", "A27"), "x"),
    "rover_side_plate": (("A35", "A37"), ("A36", "A38"), "y"),
    "rover_top_front": (("A24",), ("A25",), "x"),
    "rover_top_rear": (("A13",), ("A14",), "x"),
}


def read(name):
    meta = catalog()[name]
    file = ROOT / meta["local"]
    if sha256(file.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("The rover laser-cut drawing changed.")
    d = ezdxf.readfile(file)
    if d.units != 4:
        raise ValueError("Expected the original millimetre DXF.")
    return d


def document(name):
    d = read(name)
    visible, hidden, axis = JOBS[name]
    roots = [d.entitydb[h] for h in visible]
    radius = roots[0].dxf.radius
    assert all(abs(e.dxf.radius-radius) < GEOMETRIC_MM for e in roots)
    values = {"rim_radius": radius/1000}
    coords = []
    for prefix, entity in zip(("first", "second"), roots):
        p = entity.dxf.center
        values[prefix+"_x"], values[prefix+"_y"] = p.x/1000, p.y/1000
        coords.append(["$"+prefix+"_x", "$"+prefix+"_y"])
    return {"dialect": "cadquery-2.8", "units": "m", "bindings": values,
            "quantities": {k: "length" for k in values},
            "context": ("Repair the mirrored set of missing circular laser-cut contours in NASA JPL's actual "
                        + name.removeprefix("rover_").replace("_", " ") + " drawing. Reflection changes the sign of "
                        + axis.upper() + " only. Keep the other coordinate and rim radius. Deliver only the missing "
                        "circles as the active drawing patch on the original sheet. Retain the source features; no extrusion."),
            "process_environment": {"source_drawing": [
                f"Original JPL rover drawing contains {len(d.modelspace())} source entities before the restoration experiment.",
                "The original drawing is immutable. The new layer carries the restored circular boundaries."]},
            "history": [{"id": "sheet", "op": "Workplane", "args": ["XY"]},
                        {"id": "source_centres", "on": "sheet", "op": "pushPoints", "args": [coords]},
                        {"id": "source_rims", "on": "source_centres", "op": "circle", "args": ["$rim_radius"]}]}


def check(name, decisions):
    d = read(name)
    env = CadEnvironment(document(name))
    state = env.initial
    for a in decisions:
        state = env.apply(state, a)
    observed, edges = circles(state.execution.construction_shape)
    _, hidden, _ = JOBS[name]
    targets = [(*d.entitydb[h].dxf.center, d.entitydb[h].dxf.radius) for h in hidden]
    return {"all_held_out_DXF_circles": all(any(all(abs(a-b) <= GEOMETRIC_MM for a, b in zip(t, p))
                                               for p in observed) for t in targets),
            "no_extra_curves": edges == len(observed) == len(targets), "original_plane": state.execution.volume == 0}
