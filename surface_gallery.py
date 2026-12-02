"""Create the offline four-industry gallery from already exported local CAD results."""

import argparse
from html import escape
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cadquery as cq
import numpy as np
from PIL import Image, ImageDraw
import vtk

from engineering_views import Mesh, bounds, font, load_mesh, mesh_mappers, native_image
from surface_reference import read_reference

PAPER = "#fafbf7"
INK = "#19383f"
BLUE = "#527f95"
BLUE_GREEN = "#74969b"
AMBER = "#ca8b4b"
ACCENTS = ("#b95a38", "#527c64", "#4d679f")


def read(p):
    return json.loads(p.read_bytes())


def row(name, color, mesh, offset=(0, 0, 0)):
    move = np.array(offset, dtype=float)
    return {
        "id": name,
        "part": name,
        "color": color,
        "rotation": np.eye(3),
        "move": move,
        "bounds": np.stack((mesh.points.min(0), mesh.points.max(0))) + move,
    }


def mask_crop(image):
    """Crop uniform engineering paper away while keeping soft edge antialiasing."""
    image = image.convert("RGB")
    rgb = np.asarray(image)
    # All studio backgrounds are near-neutral and brighter than the actual CAD finishes.
    mask = rgb.min(2) < 214
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("The CAD image contains no visible geometry.")
    pad = max(4, int(max(np.ptp(xs), np.ptp(ys)) * 0.024))
    return image.crop(
        (
            max(0, int(xs.min()) - pad),
            max(0, int(ys.min()) - pad),
            min(image.width, int(xs.max()) + pad + 1),
            min(image.height, int(ys.max()) + pad + 1),
        )
    )


def framed(image, size):
    crop = mask_crop(image)
    crop.thumbnail(size, Image.Resampling.LANCZOS)
    result = Image.new("RGB", size, PAPER)
    result.paste(crop, ((size[0] - crop.width) // 2, (size[1] - crop.height) // 2))
    return result


def body_panel(path, inspection):
    source = read_reference(path)
    if len(source.Faces()) != 1 or source.Solids():
        raise ValueError("Expected one open DrivAerML body surface.")
    geom = {}
    rows = []
    with TemporaryDirectory() as tmp:
        face = source.Faces()[0]
        p = Path(tmp) / "panel.step"
        cq.exporters.export(face, str(p))
        face_mesh = load_mesh(p)
        geom["panel"] = mesh_mappers(face_mesh)
        rows.append(row("panel", "#88a8b3", face_mesh))
    for n, cut in enumerate(inspection["sections"]):
        curves = [
            e
            for e in source.Edges()
            if e.BoundingBox().xlen < 0.01
            and abs(e.Center().x - 1000 * cut["x_m"]) < 0.02
        ]
        if (
            len(curves) != cut["section_edges"]
            or abs(sum(e.Length() for e in curves) - cut["length_mm"]) > 0.01
        ):
            raise ValueError(
                "Exported car section differs from the recorded station or length."
            )
        segments = []
        for e in curves:
            points, _ = e.sample(0.08)
            a = np.asarray([p.toTuple() for p in points], dtype="<f4")
            segments.extend(np.stack((a[:-1], a[1:]), axis=1))
        seg = np.asarray(segments, dtype="<f4")
        dummy = Mesh(
            seg.reshape(-1, 3),
            np.empty((0, 3), dtype="<u4"),
            np.zeros_like(seg.reshape(-1, 3)),
            seg,
        )
        _, lines = mesh_mappers(dummy)
        # Stroke radius is a display width; the centreline is the recorded STEP edge.
        tube = vtk.vtkTubeFilter()
        tube.SetInputData(lines)
        tube.SetNumberOfSides(12)
        tube.SetRadius(face.BoundingBox().DiagonalLength * 0.0028)
        tube.CappingOn()
        tube.Update()
        name = cut["feature"]
        geom[name] = (tube.GetOutput(), vtk.vtkPolyData())
        rows.append(row(name, ACCENTS[n % len(ACCENTS)], dummy))
    if len(rows) != 4:
        raise ValueError("Expected one panel and three recorded station sections.")
    return native_image(geom, rows, bounds(rows), [0.68, -1.0, 1.31], size=(1780, 980))


def gripper(path, report):
    source = read_reference(path)
    solids = source.Solids()
    if len(solids) != 4:
        raise ValueError(
            "The exported gauge needs the jaw, its two probes and the carrier."
        )
    geom = {}
    rows = []
    with TemporaryDirectory() as tmp:
        for j, s in enumerate(solids):
            count = len(s.Faces())
            name = f"component{j}"
            if count == report["input"]["faces"]:
                group, color = "jaw", BLUE
            elif count == 3 and any(f.geomType() == "CYLINDER" for f in s.Faces()):
                group, color = "pin", AMBER
            else:
                group, color = "carrier", "#8e9d88"
            p = Path(tmp) / (name + ".step")
            cq.exporters.export(s, str(p))
            m = load_mesh(p)
            geom[name] = mesh_mappers(m)
            r = row(name, color, m)
            r["group"] = group
            rows.append(r)
    if sorted(r["group"] for r in rows) != ["carrier", "jaw", "pin", "pin"]:
        raise ValueError("Cannot identify the exported gripper gauge components.")
    eye = [0.49, -1, 0.79]
    joined = native_image(geom, rows, bounds(rows), eye, size=(1650, 900))
    dy = (
        max(r["bounds"][1, 1] - r["bounds"][0, 1] for r in rows if r["group"] == "pin")
        * 1.24
    )
    placed = []
    for r in rows:
        shift = np.array([0, -dy if r["group"] != "jaw" else 0, 0])
        placed.append({**r, "move": r["move"] + shift, "bounds": r["bounds"] + shift})
    return joined, native_image(geom, placed, bounds(placed), eye, size=(1650, 900))


def from_sheet(path, top=101, bottom=101):
    with Image.open(path) as img:
        return img.crop((0, top, img.width, img.height - bottom)).convert("RGB")


def pair(main, detail, label):
    image = Image.new("RGB", (1480, 590), PAPER)
    image.paste(framed(main, (965, 500)), (0, 32))
    image.paste(framed(detail, (469, 455)), (994, 65))
    d = ImageDraw.Draw(image)
    d.line((977, 72, 977, 495), fill="#ccd5ce", width=2)
    d.text((1229, 550), label, font=font(24), fill="#53676c", anchor="mm")
    return image


def overview(cards, path):
    output = Image.new("RGB", (2280, 1510), PAPER)
    d = ImageDraw.Draw(output)
    d.rectangle((0, 0, 2280, 158), fill="#193c43")
    d.text((59, 32), "真实曲面 CAD 工程案例", font=font(57), fill="#f5f7f1")
    d.text(
        (2218, 92),
        "船舶　/　航空　/　汽车　/　机器人",
        font=font(28),
        fill="#c6d7d3",
        anchor="rm",
    )
    for i, c in enumerate(cards):
        x = 48 + (i % 2) * 1110
        y = 190 + (i // 2) * 645
        d.rounded_rectangle(
            (x, y, x + 1078, y + 605),
            radius=16,
            fill="white",
            outline="#c8d3cd",
            width=2,
        )
        d.text((x + 25, y + 16), c["name"], font=font(38), fill=INK)
        d.text((x + 25, y + 73), c["source"], font=font(23), fill="#567075")
        shot = Image.open(c["image"]).convert("RGB")
        shot.thumbnail((1043, 385), Image.Resampling.LANCZOS)
        output.paste(
            shot, (x + (1078 - shot.width) // 2, y + 111 + (385 - shot.height) // 2)
        )
        d.line((x + 24, y + 508, x + 1054, y + 508), fill="#d6ded7", width=2)
        d.text((x + 25, y + 526), c["metric"], font=font(25), fill=INK)
    d.text(
        (52, 1473),
        "彩色截线、翼肋、定位销与底板均来自已导出的几何。",
        font=font(21),
        fill="#51676b",
        anchor="lm",
    )
    output.save(path)


def generate(outputs, dest=None):
    root = Path(outputs).resolve()
    dest = Path(dest or root / "surface-engineering").resolve()
    dest.mkdir(parents=True, exist_ok=True)
    boat = root / "ship-engineering/KCS-forward-shoulder"
    wing = root / "nasa-crm-ribs"
    car = root / "drivaer-body-panel"
    robot = root / "movens-gripper-gauge/verified"
    b = read(boat / "build.json")
    w = read(wing / "case_result.json")
    c = read(car / "inspection.json")
    r = read(robot / "gauge.json")
    pair(
        from_sheet(boat / "whole-ship.png", 170, 92),
        from_sheet(boat / "views/section.png"),
        "首肩部横剖",
    ).save(dest / "ship.png")
    pair(
        from_sheet(wing / "wing-planform.png"),
        from_sheet(wing / "rib-detail.png"),
        "实切翼肋与减轻孔",
    ).save(dest / "wing.png")
    framed(body_panel(car / "body-panel-sections.step", c), (1480, 590)).save(
        dest / "car.png"
    )
    joined, apart = gripper(robot / "gripper-gauge.step", r)
    pair(apart, joined, "右图为安装原位；左图沿孔轴展开").save(dest / "gripper.png")
    cards = [
        dict(
            name="船舶 · 首肩部分段",
            source="SIMMAN / SVA　KCS 集装箱船",
            image=dest / "ship.png",
            metric=f"{b['native_piece_count']} 个部件　·　{b['openings']} 处穿孔　·　{b['checked']} 项几何检查",
            scope="从原始船壳截取指定分段，验证板架、甲板及两套管路的装配关系，交付加工图和净板资料。",
            links=[
                (boat / "index.html", "打开船舶交付页"),
                (boat / "views/viewer.html", "三维分组查看"),
                (boat / "geometry-audit.json", "几何验收"),
            ],
        ),
        dict(
            name="航空 · 研究翼与翼肋",
            source="NASA Langley　CRM-HL WING01",
            image=dest / "wing.png",
            metric=f"{w['operations']} 步模型程序　·　{len(w['stations'])} 个展站　·　{sum(len(s['holes']) for s in w['stations'])} 个减轻孔",
            scope="蒙皮来自 NASA 公开研究翼，翼肋为此次概念设计。各展站按实际翼面分别求交，复核翼肋 STEP 回读和 DXF 孔。",
            links=[
                (wing / "views/viewer.html", "打开机翼查看器"),
                (wing / "wing-with-study-ribs.step", "机翼与翼肋 STEP"),
                (wing / "case_result.json", "展站与翼肋实测"),
            ],
        ),
        dict(
            name="汽车 · 车身面件截线",
            source="DrivAerML　Run 1 车身面件",
            image=dest / "car.png",
            metric=f"1 张真实车身面　·　{len(c['sections'])} 道独立截线　·　面件面积 {c['selected_surface_area_m2']:.3f} m²",
            scope="从车身母体选择一张面，在不同纵向站位提取截线。交付范围为单面检查、三条曲线及 DXF。",
            links=[
                (car / "body-panel-sections.step", "面件与截线 STEP"),
                (car / "inspection.json", "站位与曲线测量"),
                *(
                    (car / (s["feature"] + ".dxf"), f"X {s['x_m']:.3f} m 截线")
                    for s in c["sections"]
                ),
            ],
        ),
        dict(
            name="机器人 · 夹爪定位检具",
            source="Movens　真实左夹爪与检具",
            image=dest / "gripper.png",
            metric=f"2 根定位销　·　1 块底板　·　实测径向间隙 {min(item['measured_gap_mm'] for item in r['distance_checks'].values() if item['kind'] == 'pin'):.3f} mm",
            scope="以原始夹爪的两个真实孔轴布置滑动销和底板，并在安装位验证间隙。图中展开视图用于辨认零件。",
            links=[
                (robot / "gripper-gauge.step", "打开检具 STEP"),
                (robot / "gauge.json", "轴线与间隙实测"),
                (robot / "proposal-1.json", "模型提案"),
            ],
        ),
    ]
    overview(cards, dest / "overview.png")

    def href(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        return quote(Path(os.path.relpath(path, dest)).as_posix(), safe="/")

    blocks = []
    for item in cards:
        links = "".join(
            f'<a href="{href(p)}">{escape(label)}</a>' for p, label in item["links"]
        )
        name = escape(item["name"])
        url = href(item["image"])
        blocks.append(
            f'<article><h2>{name}</h2><p class="source">{escape(item["source"])}</p><a href="{url}"><img src="{url}" alt="{name}的真实几何"></a><strong>{escape(item["metric"])}</strong><p>{escape(item["scope"])}</p><div class="links">{links}</div></article>'
        )
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实曲面 CAD 工程案例</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f4f6ef;color:#19383f;font:16px/1.62 system-ui,"Microsoft YaHei",sans-serif}}header{{background:#193c43;color:#f5f7f1}}header div,main,footer{{max-width:1550px;margin:auto;padding:28px 3.7vw}}h1{{font-size:clamp(38px,5.1vw,76px);line-height:1.13;letter-spacing:-.046em;margin:18px 0}}header p{{max-width:73ch;color:#d6e4dc}}header a{{color:#fff}}main{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}article{{background:white;border:1px solid #c9d4cc;border-radius:12px;padding:22px 24px 28px;min-width:0}}h2{{font-size:clamp(23px,2.2vw,38px);margin:0;letter-spacing:-.025em}}p.source{{color:#4a676b;margin:1px 0 8px}}img{{display:block;width:100%;height:auto}}strong{{display:block;border-top:1px solid #d6ded8;padding-top:12px}}.links{{display:flex;gap:6px 18px;flex-wrap:wrap}}a{{color:#225b69;text-underline-offset:3px}}footer{{padding-block:16px 40px;color:#53696b}}@media(max-width:800px){{main{{grid-template-columns:1fr;gap:14px}}article{{padding:16px}}}}</style>
<header><div><h1>真实曲面 CAD 工程案例</h1><p>四个案例使用同一 OCCT 工程链，验证深度各不相同。船舶覆盖分段总装与生产资料；机翼、车身和夹爪分别检验截面造型、曲线测量与定位配合。</p><a href="overview.png">下载四案例总览图</a></div></header><main>{"".join(blocks)}</main><footer>尺寸、工序和适用范围以各案例的原始 STEP、测量记录及验收资料为准。</footer></html>"""
    (dest / "index.html").write_text(html, encoding="utf8")
    return dest / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(generate(args.outputs, args.out))
