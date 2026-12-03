"""Masked reconstruction from C-JOB/NTNU transverse construction drawing 25.1142-100-122."""
from hashlib import sha256
from pathlib import Path

import cadquery as cq
import ezdxf

from cad_environment import CadEnvironment
from local_topology import GEOMETRIC_MM
from source_stock import ROOT, catalog

DATUM = "E496460BAFD01232"
VISIBLE = ("E496460BAFD01353", "E496460BAFD01354")
MASKED = ("E496460BAFD01355", "E496460BAFD01356")


def drawing():
    meta = catalog()["gunnerus_transverse"]
    file = ROOT / meta["local"]
    if sha256(file.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Transverse section DXF changed.")
    return ezdxf.readfile(file).entitydb


def document():
    db = drawing()
    datum = db[DATUM].dxf.start
    a, b = (db[h].dxf for h in VISIBLE)
    # The local origin uses the centreline and the level of the first visible circle.
    bindings = dict(port_inner=(a.center.x-datum.x)/1000, port_outer=(b.center.x-datum.x)/1000,
                    rise=(b.center.y-a.center.y)/1000, level=0, rim_radius=a.radius/1000)
    return {"dialect": "cadquery-2.8", "units": "m", "bindings": bindings,
            "quantities": {k: "length" for k in bindings}, "history": [
                {"id": "sheet", "op": "Workplane", "args": ["XY"]},
                {"id": "port_centres", "on": "sheet", "op": "pushPoints",
                 "args": [[["$port_inner", "$level"], ["$port_outer", "$rise"]]]},
                {"id": "port_rims", "on": "port_centres", "op": "circle", "args": ["$rim_radius"]}],
            "context": "Restore the missing starboard pair of circular drawing contours at Frame Zero of R/V Gunnerus. The sheet workplane is centred on the ship centreline. The preserved port rims have negative X. Reflect both centres across local X equals zero, keeping each original Y and rim radius. Deliver the two missing closed circles as the active feature. The original port features stay in their original drawing layer. This is a drawing restoration: do not make solids.",
            "process_environment": {"drawing": ["C-JOB construction plan transverse section, Section Zero. The local horizontal axis is transverse; the vertical axis is height. Draw the two missing rim curves only."]}}


def circles(shape):
    edges = cq.Shape.cast(shape).Edges() if shape is not None else []
    return [(e.arcCenter().x, e.arcCenter().y, e.arcCenter().z, e.radius())
            for e in edges if e.geomType() == "CIRCLE" and e.IsClosed()], len(edges)


def check(decisions):
    # Withheld DXF entity geometry is read only by the independent scorer.
    doc = document()
    env = CadEnvironment(doc)
    state = env.initial
    for a in decisions:
        state = env.apply(state, a)
    output, edge_count = circles(state.execution.construction_shape)
    db = drawing()
    origin = db[DATUM].dxf.start.x, db[VISIBLE[0]].dxf.center.y
    targets = [(db[h].dxf.center.x-origin[0], db[h].dxf.center.y-origin[1], 0, db[h].dxf.radius) for h in MASKED]
    matches = [any(all(abs(x-y) <= GEOMETRIC_MM for x, y in zip(v, t)) for v in output) for t in targets]
    return {"both_centres_and_radii_match_withheld_DXF": all(matches), "exactly_two_closed_circles": len(output) == edge_count == 2,
            "no_extrusion": state.execution.volume == 0}
