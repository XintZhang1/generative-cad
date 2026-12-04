"""Render the adopted features in context using original STEP and DXF coordinates."""
import argparse
import json
from math import isfinite, ulp
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq
import ezdxf
from ezdxf.path import make_path
from PIL import Image, ImageDraw

from local_topology import GEOMETRIC_MM
from quality.gunnerus_section import DATUM, MASKED, VISIBLE, circles
from quality.render_cases import BG, body, label, render
from quality.rover_drawing import JOBS
from source_stock import ROOT, catalog, solid_difference

ACCENT = "#d95720"


def curves(entities, skip, chord):
    for e in entities:
        if e.dxf.handle in skip:
            continue
        if e.dxftype() == "INSERT":
            yield from curves(e.virtual_entities(), skip, chord)
        elif e.dxftype() in {"LINE", "LWPOLYLINE", "POLYLINE", "ARC", "CIRCLE", "SPLINE", "ELLIPSE"}:
            yield [(p.x, p.y) for p in make_path(e).flattening(chord, 12)]


def drawing_panel(record, name, size):
    vessel = name == "gunnerus_frame_zero"
    meta = catalog()["gunnerus_transverse" if vessel else name]
    dxf = ezdxf.readfile(ROOT / meta["local"])
    if vessel:
        # Frame zero, drawing coordinates in full-size millimetres.
        shift = (dxf.entitydb[DATUM].dxf.start.x, dxf.entitydb[VISIBLE[0]].dxf.center.y)
        clip = (shift[0]-5400, shift[1]-3000, shift[0]+5400, shift[1]+3650)
        skip = MASKED
    else:
        shift, clip, skip = (0, 0), None, JOBS[name][1]
    geom = list(curves(dxf.modelspace(), skip, 1 if vessel else .025))
    if clip is None:
        xy = [p for line in geom for p in line]
        clip = (min(x for x, y in xy), min(y for x, y in xy), max(x for x, y in xy), max(y for x, y in xy))
    x0, y0, x1, y1 = clip
    w, h = (s*2 for s in size)
    spans = (x1-x0, y1-y0) if vessel else (y1-y0, x1-x0)
    factor = .91 * min(w/spans[0], h/spans[1])
    def screen(x, y):
        dx, dy = x-(x0+x1)/2, y-(y0+y1)/2
        if not vessel:
            dx, dy = dy, -dx
        return (w/2 + dx*factor, h/2 - dy*factor)
    fig = Image.new("RGB", (w, h), "#eef3f3")
    pen = ImageDraw.Draw(fig)
    for line in geom:
        if len(line) < 2 or not any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in line):
            continue
        pen.line([screen(x, y) for x, y in line], fill="#45626c", width=2 if vessel else 3)
    points, _ = circles(body(record).wrapped)
    for x, y, _, r in points:
        px, py = screen(x+shift[0], y+shift[1])
        radius = r*factor
        pen.ellipse((px-radius, py-radius, px+radius, py+radius), outline=ACCENT, width=5)
        halo = max(radius+9, 13)
        pen.ellipse((px-halo, py-halo, px+halo, py+halo), outline="#e9a180", width=2)
    return fig.resize(size, Image.Resampling.LANCZOS)


def machine_panel(case, key, size):
    s = body(case)
    cut = catalog()[key]["suppressed_opening"]
    p = cq.Vector(*cut["centre_mm"])
    rad = cut["diameter_mm"]/2
    base, wall = [], []
    for face in s.Faces():
        is_wall = face.geomType() == "CYLINDER" and any(
            e.geomType() == "CIRCLE" and e.IsClosed() and (e.arcCenter()-p).Length <= GEOMETRIC_MM
            and abs(e.radius()-rad) <= GEOMETRIC_MM for e in face.Edges())
        (wall if is_wall else base).append(face)
    if not wall:
        raise ValueError("Cannot locate the restored wall in the accepted B-rep")
    insert = (cq.Compound.makeCompound(wall), (.94,.35,.10), 1, .012)
    fig = render([(cq.Compound.makeCompound(base), (.35,.55,.62), 1, .025), insert], size, (-2,-1.15,1.12))
    zoom = render([insert], (107,72), (-1.4,-1,1.1))
    x, y = size[0]-115, size[1]-106
    pen = ImageDraw.Draw(fig)
    pen.rectangle((x-1,y-1,x+108,y+98), fill=BG, outline="#bccbcd", width=1)
    fig.paste(zoom, (x,y))
    label(pen, (x+9, y+77), "补全孔壁放大", 14)
    return fig


def history_figure(cases, output):
    from source_history import transition

    canvas = Image.new("RGB", (1500, 820), BG)
    pen = ImageDraw.Draw(canvas)
    label(pen, (38, 26), "绘图机器人   /   设计师的上一特征与模型的下一步", 39, True)
    label(pen, (40, 90), "openBrushograph 的 FreeCAD 文件保留了中间实体。右列是从左列起步，重放已采用的 DeepSeek 操作所得。", 20)
    label(pen, (310, 145), "作者保存的前序实体", 22, True)
    label(pen, (931, 145), "模型补全后的实体", 22, True)
    for i, (key, title) in enumerate([("brush_x_carriage", "X 轴滑座"), ("brush_x_endstop", "X 轴限位座")]):
        old, _, _, _ = transition(key)
        case = cases[key]
        before, after = old, body(case)
        y = 195+i*280
        label(pen, (40,y+100), title, 24, True)
        label(pen, (40,y+140), case["id"][:8], 16)
        for j, part in enumerate((before, after)):
            fig = render([(part, (.46,.61,.66) if j == 0 else (.68,.51,.33), 1, .014)],
                         (585,232), (1.25,-1.85,1.4))
            canvas.paste(fig, (246+606*j,y))
        proof = case["proof"]["history_reference"]
        label(pen, (856,y+239), f"对比作者下一版实体   ·   多料 {proof['excess_mm3']:g} mm³   /   少料 {proof['missing_mm3']:g} mm³", 16)
    label(pen, (40, 774), "原设计 openBrushograph，硬件 CERN-OHL-S-2.0。视图分别缩放，颜色用来标识建模阶段。", 16)
    canvas.save(output, optimize=True)


def same_brep_representation(before, after):
    """OCCT may renormalize a unit vector while reading. Bound every changed scalar by one ULP."""
    if before == after:
        return True
    left, right = before.split(), after.split()
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a == b:
            continue
        if a.lstrip(b"+-").isdigit() and b.lstrip(b"+-").isdigit():
            if int(a) != int(b):
                return False
            continue
        try:
            x, y = float(a), float(b)
        except ValueError:
            return False
        if not (isfinite(x) and isfinite(y)) or abs(x-y) > min(GEOMETRIC_MM, ulp(max(1., abs(x), abs(y)))):
            return False
    return True


def export_parts(cases, folder):
    from quality_oracle import native_bytes

    folder.mkdir(parents=True, exist_ok=True)
    checks = {}
    with TemporaryDirectory(dir=folder) as scratch:
        for key, record in cases.items():
            source = record["source"].get("document", {})
            if not (source.get("step_stock") or source.get("source_transition")):
                continue
            shape = body(record)
            native = Path(scratch) / (key+".brep")
            native.write_bytes(native_bytes(shape.wrapped))
            reread = cq.Shape.importBrep(str(native))
            same = same_brep_representation(native.read_bytes(), native_bytes(reread.wrapped))
            if not same and solid_difference(shape, reread.wrapped)["status"] != "verified":
                raise ValueError(f"Native BREP exchange check failed: {key}")
            native.replace(folder/native.name)
            checks[key] = {"native_brep": "verified"}
            step = Path(scratch) / (key+".step")
            for pcurves in (True, False):
                cq.exporters.export(shape, str(step), opt={"write_pcurves": pcurves})
                imported = cq.importers.importStep(str(step)).val()
                witness = solid_difference(shape, imported.wrapped)
                if witness["status"] == "verified":
                    step.replace(folder/step.name)
                    break
            checks[key]["step_exchange"] = witness
    (folder/"geometry-checks.json").write_text(json.dumps(checks, indent=2)+"\n", "utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, default=ROOT/"examples/verified_cases.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT/"examples/renders/public-engineering.png")
    ap.add_argument("--export-dir", type=Path, help="Re-import BREP and STEP and export the verified restored geometry.")
    a = ap.parse_args()
    cases = {r["certification"]["work_order"]: r for r in map(json.loads, a.cases.read_text("utf8").splitlines())
             if "certification" in r}
    sheet = Image.new("RGB", (1550, 1060), BG)
    pen = ImageDraw.Draw(sheet)
    label(pen, (36, 25), "真实工程件上的序列补全", 44, True)
    label(pen, (38, 91), "蓝灰色来自公开工程文件，橙色来自已采用的模型操作。各视图采用独立比例。", 21)
    items = [("prusa_extruder_body", "Original Prusa MK3S   /   挤出机本体", "恢复局部通孔，整件双向布尔差校核"),
             ("prusa_y_motor_holder", "Original Prusa MK3S   /   Y 轴电机座", "恢复安装孔，原有加强筋与其余孔位保留"),
             ("gunnerus_frame_zero", "R/V Gunnerus   /   0 号横剖面", "右舷补出的两条圆形轮廓，与原图逐项核对"),
             ("rover_side_plate", "NASA/JPL Open Source Rover   /   车体侧板", "激光切割原图与两处补全孔口，含圆弧与长槽")]
    for i, (key, title, caption) in enumerate(items):
        x, y = 36+(i%2)*750, 141+(i//2)*435
        fig = (machine_panel(cases[key], key, (730,310)) if i<2 else
               drawing_panel(cases[key], key, (730,310)))
        sheet.paste(fig, (x,y))
        label(pen, (x, y+324), title, 25, True)
        label(pen, (x, y+369), caption+"   ·   "+cases[key]["id"][:8], 17)
    label(pen, (37, 1021), "Prusa Research  ·  NASA / JPL–Caltech  ·  Gunnerus 原设计 polarkonsult，CAD 由 C-JOB / NTNU 发布（CC BY-NC 4.0）", 16)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, optimize=True)
    if "brush_x_carriage" in cases and "brush_x_endstop" in cases:
        history_figure(cases, a.out.with_name("brushograph-history.png"))
    if a.export_dir:
        export_parts(cases, a.export_dir)


if __name__ == "__main__":
    main()
