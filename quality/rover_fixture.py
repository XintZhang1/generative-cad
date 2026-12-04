"""A new three-part shop fixture, dimensioned from the public JPL gap-slat drawing."""

import json
import math
from hashlib import sha256
from pathlib import Path

from intranet.compiler import GEOMETRY_M, Rejection

ROOT = Path(__file__).resolve().parents[1]
EDIT = ("Shop change: the available stock is now 10 mm thick. On the RIGHT station the clamp foot "
        "sweeps across the top. Replace the flanged bushing at that station with a straight, "
        "headless removable guide flush with the stock top and bottom. Keep the LEFT flanged "
        "bushing and both original drill axes. Rebuild dependent geometry.")


def drawing_set():
    import ezdxf
    sources = json.loads((ROOT / "quality/engineering_sources.json").read_text())
    sheets = {}
    for k, meta in sources.items():
        if not k.startswith("rover_") or not meta["path"].endswith(".dxf"):
            continue
        path = ROOT / meta["local"]
        if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Drawing changed: {k}")
        drawing = ezdxf.readfile(path)
        if drawing.units != 4:
            raise ValueError("Source units must be mm")
        def xy(p):
            return [p.x, p.y]
        entities = []
        for e in drawing.modelspace():
            d, typ = e.dxf, e.dxftype()
            if typ == "LINE":
                geo = {"start_mm": xy(d.start), "end_mm": xy(d.end)}
            elif typ in ("ARC", "CIRCLE"):
                geo = {"center_mm": xy(d.center), "radius_mm": d.radius}
                if typ == "ARC":
                    geo.update(start_deg=d.start_angle, end_deg=d.end_angle)
            else:
                raise ValueError(f"Unsupported source entity: {typ}")
            entities.append({"handle": d.handle, "entity": typ, **geo})
        sheets[k] = {"revision_sha256": meta["sha256"], "entities": entities}
    return sheets


def work_order():
    sheets = drawing_set()
    holes = sorted((e for e in sheets["rover_gap_slat"]["entities"] if e["entity"] == "CIRCLE"),
                   key=lambda e: e["center_mm"][0])
    left, right = holes
    if left["center_mm"][1] != right["center_mm"][1] or left["radius_mm"] != right["radius_mm"]:
        raise ValueError("Gap-slat axes no longer match the interface")
    params = {"zero": 0, "left_x": left["center_mm"][0]/1000, "right_x": right["center_mm"][0]/1000,
              "axis_y": left["center_mm"][1]/1000, "bore_r": left["radius_mm"]/1000, "stock_h": .008,
              "end_margin": .014, "side_margin": .012, "shank_r": .004, "radial_clearance": .0001,
              "head_r": .0065, "head_h": .002, "cut_extra": .001}
    terms = {"span": ["sub", "$right_x", "$left_x"], "end_span": ["twice", "$end_margin"],
             "blank_l": ["add", "$span", "$end_span"], "blank_w": ["twice", "$side_margin"],
             "min_x": ["sub", "$left_x", "$end_margin"], "min_y": ["sub", "$axis_y", "$side_margin"],
             "seat_r": ["add", "$shank_r", "$radial_clearance"], "below": ["neg", "$cut_extra"],
             "head_top": ["add", "$stock_h", "$head_h"], "extra_both": ["twice", "$cut_extra"],
             "stock_cutter_h": ["add", "$stock_h", "$extra_both"],
             "guide_cutter_h": ["add", "$head_top", "$extra_both"]}
    return {"project": "JPL gap-slat removable two-station drill guide", "units": "m",
            "brief": ("Design from an empty document. The included seven JPL body drawings are the assembly "
                      "interface dossier. Use the two circular holes on rover_gap_slat only as the drill pattern. "
                      "Produce a rectangular fixture base with centred margin stock outside the two axes. Provide "
                      "two separately removable flanged drill bushings. Shanks extend through the full stock from Z=zero "
                      "and have radial_clearance at the seat in the plate. Each flange lands on the top of the stock. "
                      "Each guide bore passes through the complete bushing at the original drawing radius. The stock "
                      "has only the two through seats. Output three separate solids in drawing coordinates. "
                      "The stock, margins and guide dimensions are shop design inputs. No existing fixture history."),
            "outputs": ["base", "left_guide", "right_guide"], "bindings": params,
            "relations": [{"id": k, "op": "derive", "args": v} for k, v in terms.items()],
            "source_drawing_set_mm": sheets}


def oracle(geom, program, indexes, job):
    s = program.symbols
    left, right, y, h = (s[k] for k in ("left_x", "right_x", "axis_y", "stock_h"))
    bore, seat, shank, head, cap = (s[k] for k in ("bore_r", "seat_r", "shank_r", "head_r", "head_h"))
    flush = EDIT in job.get("edits", [])
    base_v = (s["blank_l"]*s["blank_w"] - 2*math.pi*seat**2)*h
    sleeve_v = math.pi*(shank**2-bore**2)*h
    flange_v = math.pi*(head**2-bore**2)*cap
    volumes = {"base": base_v, "left_guide": sleeve_v+flange_v, "right_guide": sleeve_v+(0 if flush else flange_v)}
    probes = []
    def test(part, x, yy, z, wanted):
        probes.append((part, (x, yy, z), wanted))
    base = "base"
    for k, cx in (("left_guide", left), ("right_guide", right)):
        flange = k == "left_guide" or not flush
        for z in (h*.15, h*.85):
            test(base, cx+seat+s["cut_extra"], y, z, "inside")
            test(base, cx+(shank+seat)*.5, y, z, "outside")
            test(base, cx, y, z, "outside")
            test(k, cx, y, z, "outside")
            test(k, cx+(shank+bore)*.5, y, z, "inside")
            test(k, cx+(shank+seat)*.5, y, z, "outside")
        test(k, cx+(shank+head)*.5, y, h+cap*.5, "inside" if flange else "outside")
        test(k, cx+(shank+bore)*.5, y, h+cap*.5, "inside" if flange else "outside")
        test(k, cx, y, h+cap*.5, "outside")
        test(k, cx+(shank+bore)*.5, y, -cap*.5, "outside")
    for dx in (s["cut_extra"],s["blank_l"]-s["cut_extra"]):
        for dy in (s["cut_extra"],s["blank_w"]-s["cut_extra"]):
            test(base, s["min_x"]+dx, s["min_y"]+dy, h*.5, "inside")
    test(base, (left+right)/2, y, h+s["cut_extra"], "outside")
    stats, answers = geom.inspect(program.commands, probes=[(indexes[k], p) for k,p,_ in probes])
    wrong = [dict(part=k, xyz_m=p, expected=w, got=got) for (k,p,w),got in zip(probes, answers, strict=True) if w != got]
    measures = {k: stats[i] for k,i in indexes.items()}
    errors = {k: row["volume_m3"]-volumes[k] for k,row in measures.items()}
    if wrong or any(abs(v) > measures[k]["area_m2"]*GEOMETRY_M for k,v in errors.items()):
        raise Rejection("FIXTURE_ACCEPTANCE", json.dumps({"volume_error_m3": errors, "misclassified": wrong[:8]}))
    return {"source_axes_mm": [[left*1000,y*1000],[right*1000,y*1000]], "stock_mm": h*1000,
            "right_flush": flush, "material_probes": len(probes), "expected_volumes_m3": volumes,
            "volume_errors_m3": errors, "solids": measures}
