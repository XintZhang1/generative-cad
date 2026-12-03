"""Read original FreeCAD body histories and replay a selected transition using stored native B-reps."""
from functools import lru_cache
from hashlib import file_digest
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile
import re

import cadquery as cq
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from history import DesignError
from source_stock import ROOT, catalog, solid_difference

ASSET = "brushograph_xy"
TRANSITIONS = {"brush_y_rail": "Fillet005", "brush_x_carriage": "Fillet012",
               "brush_x_endstop": "Fillet014", "brush_y_rack_fit": "Fillet"}


@lru_cache(maxsize=1)
def archive():
    meta = catalog()[ASSET]
    path = ROOT / meta["local"]
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise DesignError("FreeCAD source changed.")
    with ZipFile(path) as z:
        root = ElementTree.fromstring(z.read("Document.xml"))
    types = {e.attrib["name"]: e.attrib["type"] for e in root.findall("Objects/Object")}
    props = {o.attrib["name"]: {p.attrib["name"]: p for p in o.findall("Properties/Property")}
             for o in root.findall("ObjectData/Object")}
    return path, types, props


def body_history():
    _, types, props = archive()
    return {p["Label"].find("String").attrib["value"]: [
        {"id": a.attrib["value"], "type": types[a.attrib["value"]]}
        for a in p["Group"].findall("LinkList/Link")]
        for name, p in props.items() if types[name] == "PartDesign::Body"}


@lru_cache(maxsize=4)
def transition(key):
    target_id = TRANSITIONS[key]
    path, _, props = archive()
    p = props[target_id]
    predecessor = p["Base"].find("LinkSub")
    base_id = predecessor.attrib["value"]
    with ZipFile(path) as z:
        def shape(name):
            member = props[name]["Shape"].find("Part").attrib["file"]
            return cq.Shape.importBrep(BytesIO(z.read(member)))
        initial, target = shape(base_id), shape(target_id)
    refs = tuple(s.attrib["value"] for s in predecessor.findall("Sub"))
    radius_mm = float(p["Radius"].find("Float").attrib["value"])
    if len(initial.Solids()) != 1 or len(target.Solids()) != 1 or radius_mm <= 0:
        raise DesignError("The archived history transition does not describe a single solid.")
    change = solid_difference(target, initial.wrapped)
    if change["status"] != "unmet" or "excess_mm3" not in change:
        raise DesignError("The stored predecessor must measurably differ from its successor.")
    return initial, target, refs, radius_mm


def workplane(key):
    initial, _, refs, _ = transition(key)
    base = cq.Shape.cast(BRepBuilderAPI_Copy(initial.wrapped, False, False).Shape())
    stack = []
    for ref in refs:
        match = re.fullmatch(r"(Edge|Face)([1-9][0-9]*)", ref)
        if not match:
            raise DesignError(f"Unsupported original selection {ref}.")
        topology = base.Edges() if match[1] == "Edge" else base.Faces()
        stack.append(topology[int(match[2])-1])
    return cq.Workplane("XY", obj=base).newObject(stack)


def document(key):
    _, _, refs, radius = transition(key)
    target_id = TRANSITIONS[key]
    part, history = next((n, rows) for n, rows in body_history().items() if any(r["id"] == target_id for r in rows))
    prefix = history[:next(i for i, r in enumerate(history) if r["id"] == target_id)]
    return {"dialect": "cadquery-2.8", "units": "m", "source_transition": key,
            "bindings": {"edge_radius": radius/1000}, "quantities": {"edge_radius": "length"},
            "context": f"Finish the selected edge treatment of the {part.replace('_',' ')} of the openBrushograph X–Y painting gantry. "
                       "Use a tangent circular blend of $edge_radius on the designer selection and preserve all other material. "
                       "The workplane carries the original selected topology and its parent solid.",
            "process_environment": {"original_history": [r["id"]+" "+r["type"] for r in prefix],
                                    "selection": list(refs)},
            "history": [{"id": "selected_topology", "op": "Workplane"}]}


def compare_target(key, shape):
    base, target, _, _ = transition(key)
    result = solid_difference(target, shape)
    return {**result, "source_sha256": catalog()[ASSET]["sha256"],
            "predecessor_faces": len(base.Faces()), "original_result_faces": len(target.Faces())}
