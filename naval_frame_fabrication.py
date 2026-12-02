"""Separate the approved transverse-frame envelope into a cut web and a continuous return."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from naval_acceptance import actual_cylinder
from naval_exchange_audit import covers_circle, read_shape
from naval_hull import Hull
from naval_project import resolve_ops
from naval_structure import frame_parts_from_section, prism, single_face, valid_solid


def section_face(shape, x):
    b = shape.BoundingBox()
    lo_y, hi_y, lo_z, hi_z = b.ymin - 100, b.ymax + 100, b.zmin - 100, b.zmax + 100
    border = cq.Wire.makePolygon(
        [(x, lo_y, lo_z), (x, hi_y, lo_z), (x, hi_y, hi_z), (x, lo_y, hi_z)], close=True
    )
    return single_face(
        shape.intersect(cq.Face.makeFromWires(border)), "Frame mid-plane section"
    )


def cutting_dxf(face, x, path):
    frame = cq.Plane((x, 0, 0), (0, 1, 0), (1, 0, 0))
    cq.exporters.exportDXF(cq.Workplane(frame).newObject([face]), str(path))


def opening_area(face):
    return max(area(cq.Face.makeFromWires(w)) for w in face.innerWires())


def area(shape):
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape.wrapped, props, 1e-9)
    return props.Mass()


def volume(shape):
    props = GProp_GProps()
    # The thin web and returned ribbon span many spline knots. Integrating
    # each knot span avoids cancellation in independently imported STEP trims.
    b = shape.BoundingBox()
    local = shape.translate(
        (-(b.xmin + b.xmax) / 2, -(b.ymin + b.ymax) / 2, -(b.zmin + b.zmax) / 2)
    )
    error = BRepGProp.VolumePropertiesGK_s(local.wrapped, props, 1e-8, True, True)
    if error < 0:
        raise ValueError("Gauss-Kronrod volume integration failed")
    return props.Mass()


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        table = csv.DictWriter(out, fieldnames=list(records[0]))
        table.writeheader()
        table.writerows(records)


def fabrication_inputs(root):
    program = json.loads((root / "program.json").read_bytes())
    drawing = json.loads((root / "local_input.json").read_bytes())
    b = drawing["bindings"]
    return b, resolve_ops(program, b, quantities=drawing.get("quantities"))


def fabricate(root, source):
    import ezdxf

    root, source = Path(root), Path(source)
    b, ir = fabrication_inputs(root)
    with (root / "penetrations.csv").open(encoding="utf-8-sig") as f:
        holes = list(csv.DictReader(f))
    operands = {name: args for _, name, _, args in ir}
    hull = Hull.from_file(source)
    products = root / "production" / "frames"
    products.mkdir(parents=True, exist_ok=True)
    records, welds, checks = [], [], {}
    for _, tag, op, args in ir:
        if op != "FRAME_FROM_SECTION":
            continue
        station = operands[args["section"][1:]]["x"]
        openings = [
            {
                **h,
                "center_m": json.loads(h["center_m"]),
                "hole_diameter_m": float(h["hole_diameter_m"]),
            }
            for h in holes
            if h["host"] == tag
        ]
        details = frame_parts_from_section(
            hull.section_at(station),
            args["width"],
            args["thickness"],
            penetrations=openings,
            block_x=(b["block_aft"], b["block_fore"]),
        )
        x, gauge = details["station_mm"], details["gauge_mm"]
        original, strip = details["web_profile"], details["return_solid"]
        band = details["return_profile"]
        # The full-width returned bar occupies the original web thickness for
        # its entire band. Give that material to the bar in the cutting BOM.
        cut_face = single_face(original.cut(band), "Cut web")
        web = valid_solid(prism(cut_face, (gauge, 0, 0), (-gauge / 2, 0, 0)), "Cut web")
        assembled = read_shape(root / "parts" / tag / "part.step")
        final = section_face(assembled, x)
        path = products / tag
        path.mkdir(parents=True, exist_ok=True)
        for kind, s in (("web-cut", web), ("return-formed", strip)):
            cq.exporters.export(s, str(path / (kind + ".step")))
        cutting_dxf(original, x, path / "web-original.dxf")
        cutting_dxf(cut_face, x, path / "web-cut.dxf")
        cutting_dxf(band, x, path / "return-plan.dxf")
        # Local blank section axes: X is longitudinal and Y is radial outward.
        width, depth = details["return_width_mm"], details["return_thickness_mm"]
        rect = cq.Workplane("XY").center(0, depth / 2).rect(width, depth)
        cq.exporters.exportDXF(rect, str(path / "return-section.dxf"))
        land = details["expanded"].outerWire()
        seams = []
        for side, dx in (("aft", -gauge / 2), ("fore", gauge / 2)):
            trace = land.translate((dx, 0, 0))
            seams.append(trace)
            welds.append(
                {
                    "frame": tag,
                    "side": side,
                    "x_m": (x + dx) / 1000,
                    "trace_length_m": trace.Length() / 1000,
                    "interface": "web face to outside contour of formed return",
                    "trace_step": f"{tag}/weld-locations.step",
                }
            )
        cq.exporters.export(
            cq.Compound.makeCompound(seams), str(path / "weld-locations.step")
        )
        web_re = read_shape(path / "web-cut.step")
        strip_re = read_shape(path / "return-formed.step")
        section_web = section_face(web_re, x)
        original_area, final_area = area(original), area(final)
        area_delta = abs(original_area - final_area)
        aperture_delta = abs(opening_area(original) - opening_area(final))
        planar_xor = area(original.cut(final)) + area(final.cut(original))
        shared_profile = area(original.intersect(band))
        original_overlap = shared_profile * gauge
        fabrication_overlap = web_re.intersect(strip_re).Volume()
        shaped = web_re.fuse(strip_re)
        # Signed material balance alone cannot detect displaced, equal-volume steel.
        # Compare the difference in each direction against the delivered frame.
        missing = assembled.cut(shaped).Volume()
        excess = shaped.cut(assembled).Volume()
        dxf = ezdxf.readfile(path / "web-cut.dxf")
        verified_bores = []
        for h in openings:
            center = np.array(h["center_m"]) * 1000
            radius = h["hole_diameter_m"] * 500
            bore = actual_cylinder(web_re, center, radius)
            verified_bores.append(
                bool(
                    bore
                    and abs(bore[1] - radius) < 0.05
                    and covers_circle(list(dxf.modelspace()), center[1:], radius)
                )
            )
        section_dxf = ezdxf.readfile(path / "return-section.dxf")
        from ezdxf import bbox

        ext = bbox.extents(section_dxf.modelspace())
        pass_section = (
            section_dxf.units == 4
            and abs(ext.size.x - width) < 0.05
            and abs(ext.size.y - depth) < 0.05
        )
        total_volume = volume(assembled)
        volume_delta = abs(volume(web_re) + volume(strip_re) - total_volume)
        data = {
            "source_web_area_m2": original_area / 1e6,
            "finished_midsection_area_m2": final_area / 1e6,
            "planar_symmetric_difference_mm2": planar_xor,
            "material_balance_delta_mm3": volume_delta,
            "source_to_finished_area_delta_mm2": area_delta,
            "access_opening_area_delta_mm2": aperture_delta,
            "original_holes": len(original.innerWires()),
            "finished_holes": len(final.innerWires()),
            "net_cut_web_area_m2": area(cut_face) / 1e6,
            "original_web_return_overlap_m3": original_overlap / 1e9,
            "stock_overlap_mm3": fabrication_overlap,
            "union_missing_mm3": missing,
            "union_excess_mm3": excess,
            "verified_pipe_bores": verified_bores,
            "web_step_valid": web_re.isValid(),
            "return_step_valid": strip_re.isValid(),
            "return_section_dxf": pass_section,
            "web_dxf_mm": dxf.units == 4,
        }
        # Native/STEP round trips can move fitted spline boundaries by micrometres.
        pass_area = max(1.0, original_area * 1e-6)
        pass_volume = max(10.0, total_volume * 1e-6)
        data["passed"] = bool(
            data["web_step_valid"]
            and data["return_step_valid"]
            and pass_section
            and dxf.units == 4
            and len(original.innerWires())
            == len(final.innerWires())
            == len(section_web.innerWires())
            and area_delta < pass_area
            and aperture_delta < pass_area
            and planar_xor < 1.0
            and len(verified_bores) == 2
            and all(verified_bores)
            and isclose(shared_profile, area(band), rel_tol=1e-5, abs_tol=1.0)
            and fabrication_overlap < 1
            and max(excess, missing) < pass_volume
            and volume_delta < pass_volume
        )
        checks[tag] = data
        (path / "inspection.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        for role, piece, profile in (
            ("cut web", web_re, "web-cut.dxf"),
            ("formed return", strip_re, "return-section.dxf"),
        ):
            bb = piece.BoundingBox()
            records.append(
                {
                    "frame": tag,
                    "role": role,
                    "drawing": f"{tag}/{profile}",
                    "step": f"{tag}/{'web-cut' if role == 'cut web' else 'return-formed'}.step",
                    "datum_x_m": station,
                    "actual_x_min_m": bb.xmin / 1000,
                    "actual_x_max_m": bb.xmax / 1000,
                    "axial_width_mm": gauge if role == "cut web" else width,
                    "radial_thickness_mm": depth if role == "formed return" else "",
                    "formed_volume_m3": volume(piece) / 1e9,
                    "steel": "declared ship steel",
                    "same_frame_pieces": 2,
                }
            )
        print(
            tag,
            data["passed"],
            "midplane delta mm2",
            area_delta,
            "union difference mm3",
            missing,
            excess,
            flush=True,
        )
    write_csv(products / "frame-pieces.csv", records)
    write_csv(products / "weld-location-register.csv", welds)
    summary = {
        "passed": len(checks) == 6 and all(v["passed"] for v in checks.values()),
        "frames": checks,
        "units": "DXF and STEP millimetres; CSV position metres",
        "manufacturing_basis": "web-original is the pre-fusion web outline. web-cut assigns the common band to the continuous formed return. return-plan is its actual YZ footprint. return-section is its nominal stock section in axial and normal directions. Weld traces locate both web-face interfaces. Forming splits and weld procedure are unspecified.",
    }
    (products / "fabrication-audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("block", type=Path)
    cli.add_argument("hull", type=Path)
    opt = cli.parse_args()
    raise SystemExit(0 if fabricate(opt.block, opt.hull)["passed"] else 1)
