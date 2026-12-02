"""Build a portable KCS block delivery from the completed native engineering package."""

import argparse
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import shutil
from urllib.parse import quote

import cadquery as cq
import numpy as np
from PIL import Image, ImageDraw

from engineering_views import bounds, font, load_mesh, mesh_mappers, native_image, sheet
from naval_piping import REFERENCE, REVISION, VALVE
from surface_reference import exact_section, read_reference


INK = "#233a40"
MUTED = "#4d656c"
PAPER = "#fafbf7"
SYSTEM_COLORS = {"ballast": "#ae532e", "service_water": "#20789e"}
SYSTEM_NAMES = {"ballast": "压载管路", "service_water": "服务水管路"}


def read(path):
    return json.loads(path.read_bytes())


class Plot:
    def __init__(self, rect, limits):
        x, y, w, h = rect
        left, right, bottom, top = limits
        self.k = min(w / max(right - left, 1e-9), h / max(top - bottom, 1e-9))
        self.origin = np.array(
            [
                x + w / 2 - (left + right) * self.k / 2,
                y + h / 2 + (bottom + top) * self.k / 2,
            ]
        )

    def xy(self, points):
        pts = self.origin + np.asarray(points) * [self.k, -self.k]
        return [tuple(p) for p in pts.tolist()]

    def line(self, d, points, color, width=2):
        d.line(self.xy(points), fill=color, width=width, joint="curve")


def header(d, title, subtitle):
    d.text((72, 43), title, font=font(53), fill=INK)
    d.text((74, 127), subtitle, font=font(28), fill=MUTED)


def top_side(root, mesh, limits):
    image = Image.new("RGB", (2560, 1470), PAPER)
    d = ImageDraw.Draw(image)
    header(
        d,
        "KCS 集装箱船 · 总布置与分段定位",
        "全船源曲面正投影   /   SVA 坐标系  +X 向艏，+Y 左舷，+Z 向上   /   m",
    )
    pts = mesh.points / 1000
    verts = pts[mesh.faces]
    for top, (view, axes, depth) in zip(
        (222, 815), (("平面图", [0, 1], 2), ("舷侧图", [0, 2], 1))
    ):
        projected = pts[:, axes]
        lo, hi = projected.min(0), projected.max(0)
        plot = Plot((120, top + 53, 2310, 400), (lo[0], hi[0], lo[1], hi[1]))
        d.text((74, top - 5), view, font=font(32), fill=INK)
        pixels = np.asarray(plot.xy(projected))
        for i in np.argsort(verts[:, :, depth].mean(1)):
            d.polygon([tuple(p) for p in pixels[mesh.faces[i]]], fill="#cedeDF")
        for e in mesh.segments:
            plot.line(d, e[:, axes] / 1000, "#53737c", 2)
        left, right = [plot.xy([[v, 0]])[0][0] for v in limits]
        y1, y2 = top + 47, top + 474
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        overlay = ImageDraw.Draw(layer)
        overlay.rectangle((left, y1, right, y2), fill=(216, 136, 47, 55))
        image.paste(layer, (0, 0), layer)
        for x in (left, right):
            d.line((x, y1, x, y2), fill="#a85d26", width=3)
        d.text(
            ((left + right) / 2, y1 - 9),
            f"X {limits[0]:g}–{limits[1]:g} m",
            font=font(27),
            fill="#864118",
            anchor="mb",
        )
        ticks = np.arange(np.ceil(lo[0] / 25) * 25, hi[0], 25)
        d.line((120, y2 + 15, 2430, y2 + 15), fill="#859696", width=2)
        for value in ticks:
            x = plot.xy([[value, 0]])[0][0]
            d.line((x, y2 + 15, x, y2 + 27), fill="#849796", width=2)
            d.text((x, y2 + 33), f"{value:g}", font=font(22), fill=MUTED, anchor="mt")
    image.save(root / "general-arrangement.png")


def mesh_row(name, group, color, mesh):
    return dict(
        id=name,
        part=name,
        group=group,
        color=color,
        rotation=np.eye(3),
        move=np.zeros(3),
        bounds=np.stack((mesh.points.min(0), mesh.points.max(0))),
    )


def whole_ship(root, m, limits):
    import vtk

    full = mesh_mappers(m)
    row = mesh_row("hull", "reference", "#8ca6af", m)
    rows = []
    geometry = {}
    for key, left, right, color in (
        ("aft", None, limits[0], "#8ca6af"),
        ("block", limits[0], limits[1], "#c0824c"),
        ("fore", limits[1], None, "#8ca6af"),
    ):
        pieces = []
        for src in full:
            for sign, at in ((1, left), (-1, right)):
                if at is None:
                    continue
                plane = vtk.vtkPlane()
                plane.SetNormal(sign, 0, 0)
                plane.SetOrigin(at * 1000, 0, 0)
                clip = vtk.vtkClipPolyData()
                clip.SetInputData(src)
                clip.SetClipFunction(plane)
                clip.Update()
                src = clip.GetOutput()
            pieces.append(src)
        geometry[key] = tuple(pieces)
        rows.append(
            {
                **row,
                "id": key,
                "part": key,
                "group": "block" if key == "block" else "reference",
                "color": color,
            }
        )
    box = bounds(rows)
    colors = {"reference": "#8ca6af", "block": "#c0824c"}
    names = {"reference": "公开船体型面", "block": "本次详细设计分段"}
    frame = native_image(geometry, rows, box, [0.55, -1, 0.47], size=(2450, 1020))
    image = Image.new("RGB", (2450, 1160), PAPER)
    image.paste(frame, (0, 105))
    header(
        ImageDraw.Draw(image),
        "KCS · 首肩部分段",
        "SIMMAN / SVA 原船型面   ·   "
        + f"详细设计范围 X = {limits[0]:g}–{limits[1]:g} m",
    )
    d = ImageDraw.Draw(image)
    for i, key in enumerate(names):
        xy = 70 + i * 290
        d.rectangle((xy, 1118, xy + 21, 1139), fill=colors[key])
        d.text((xy + 32, 1128), names[key], font=font(23), fill=INK, anchor="lm")
    image.save(root / "whole-ship.png")


def arc_points(item):
    if item["kind"] != "elbow":
        return np.array([item["a_m"], item["b_m"]])
    edge = cq.Edge.makeThreePointArc(
        *(cq.Vector(*(np.array(item[k]) * 1000)) for k in ("a_m", "mid_m", "b_m"))
    )
    points, _ = edge.sample(0.15)
    return np.asarray([p.toTuple() for p in points]) / 1000


def pipe_plan(root, plans, parts, limits):
    image = Image.new("RGB", (2560, 1650), PAPER)
    d = ImageDraw.Draw(image)
    header(
        d,
        "分段管路平面与横剖位置",
        "管中心线按成品管段端口与弯头圆弧绘制   /   X 纵向、Y 横向，单位 m",
    )
    lines = [(p, i, arc_points(i)) for p in plans for i in p["items"]]
    all_pts = np.concatenate([v for _, _, v in lines])
    ymax = max(abs(all_pts[:, 1])) + 1.1
    plot = Plot((200, 340, 2110, 1030), (limits[0], limits[1], -ymax, ymax))
    stations = sorted(
        (float(p["station_m"]), p["kind"])
        for p in parts
        if p["kind"] in ("frame", "bulkhead")
    )
    for x, kind in stations:
        a, c = plot.xy([[x, -ymax], [x, ymax]])
        d.line((a, c), fill="#8c9b98" if kind == "bulkhead" else "#c7cfca", width=3)
        d.text((a[0], c[1] - 13), f"{x:g}", fill=MUTED, font=font(24), anchor="mb")
        if kind == "bulkhead":
            d.text(
                (a[0], a[1] + 13), "隔舱横壁", fill=MUTED, font=font(24), anchor="mt"
            )
    plot.line(d, [(limits[0], 0), (limits[1], 0)], "#a5b5b2", 2)
    for plan, item, v in lines:
        col = SYSTEM_COLORS.get(plan["system"], "#567f75")
        plot.line(d, v[:, :2], col, 7)
        if item["kind"] == "valve":
            cx, cy = plot.xy([v[:, :2].mean(0)])[0]
            d.ellipse(
                (cx - 10, cy - 10, cx + 10, cy + 10), fill=col, outline="white", width=2
            )
            d.text((cx, cy - 21), "蝶阀", fill=col, anchor="mb", font=font(25))
    for p in plans:
        for o in p["penetrations"]:
            x, y = plot.xy([o["center_m"][:2]])[0]
            d.ellipse(
                (x - 8, y - 8, x + 8, y + 8),
                fill=PAPER,
                outline=SYSTEM_COLORS.get(p["system"], INK),
                width=3,
            )
    for j, p in enumerate(plans):
        pos = 70 + j * 720
        col = SYSTEM_COLORS.get(p["system"], INK)
        d.line((pos, 1490, pos + 90, 1490), fill=col, width=7)
        level = p["items"][0]["a_m"][2]
        d.text(
            (pos + 105, 1490),
            f"{SYSTEM_NAMES.get(p['system'], p['system'])}    Z {level:g} m",
            font=font(30),
            fill=INK,
            anchor="lm",
        )
    d.text(
        (72, 1560),
        "空心圆为框板穿孔；竖线为结构横剖位置。左右舷按源模型 Y 坐标定位。",
        font=font(25),
        fill=MUTED,
    )
    image.save(root / "local-pipe-plan.png")


def frame_section(root, parts, openings):
    frames = [r for r in parts if r["kind"] == "frame"]
    r = sorted(frames, key=lambda v: float(v["station_m"]))[len(frames) // 2]
    station = float(r["station_m"])
    source = read_reference(root / "parts" / r["id"] / "part.step")
    cut = exact_section(source, "X", station)
    polylines = []
    for edge in cut.Edges():
        coords, _ = edge.sample(0.2)
        polylines.append(np.asarray([[p.y / 1000, p.z / 1000] for p in coords]))
    all_pts = np.concatenate(polylines)
    lo, hi = all_pts.min(0), all_pts.max(0)
    image = Image.new("RGB", (2560, 1660), PAPER)
    d = ImageDraw.Draw(image)
    header(
        d,
        f"典型横剖面 · X {station:g} m",
        f"零件 {r['id']}   /   原生成品中面截取   /   横向 Y、高程 Z，单位 m",
    )
    plot = Plot((100, 255, 1840, 1260), (lo[0], hi[0], lo[1], hi[1]))
    for v in polylines:
        plot.line(d, v, "#39676d", 3)
    plot.line(d, [(0, lo[1]), (0, hi[1])], "#a9b7b3", 2)
    selected = [o for o in openings if o["host"] == r["id"]]
    for j, o in enumerate(sorted(selected, key=lambda v: v["system"])):
        center = json.loads(o["center_m"])
        y, z = center[1:]
        px, py = plot.xy([[y, z]])[0]
        ty = 390 + j * 270
        color = SYSTEM_COLORS.get(o["system"], INK)
        d.ellipse((px - 11, py - 11, px + 11, py + 11), outline=color, width=3)
        d.line([(px, py), (px + 70, py - 50), (1930, ty + 13)], fill=color, width=2)
        d.text(
            (1965, ty),
            SYSTEM_NAMES.get(o["system"], o["system"]),
            font=font(35),
            fill=color,
        )
        for k, label in enumerate(
            [
                f"Y {y:+.3f} m",
                f"Z {z:.3f} m",
                f"开孔 Ø {float(o['hole_diameter_m']) * 1000:.1f} mm",
            ]
        ):
            d.text((1965, ty + 68 + k * 48), label, font=font(28), fill=INK)
    d.text(
        (80, 1558),
        "板件生产轮廓及全部孔径见该零件的毫米 DXF；放大引线指向本横剖面的真实穿孔中心。",
        font=font(25),
        fill=MUTED,
    )
    image.save(root / "frame-section.png")


def detailed_fittings(root, plans, parts):
    records = {r["id"]: r for r in parts}
    for what, filename, title in (
        ("valve", "valve-detail.png", "蝶阀、垫片与对接法兰"),
        ("elbow", "elbow-detail.png", "管路转向 · 弯头与相邻管段"),
    ):
        plan = next(p for p in plans if any(i["kind"] == what for i in p["items"]))
        items = plan["items"]
        item = next(i for i in items if i["kind"] == what)
        center = np.mean([item["a_m"], item["b_m"]], axis=0) * 1000
        target = load_mesh(root / "parts" / item["id"] / "part.step")
        span = np.ptp(target.points, axis=0)
        radius = max(max(span) * 1.55, float(item.get("radius_m", 0)) * 2000)
        rows = []
        geometry = {}
        colors = {
            what: "#d3a043",
            "pipe": SYSTEM_COLORS.get(plan["system"], "#567f75"),
            "joint": "#879694",
        }
        names = {
            what: "蝶阀" if what == "valve" else "弯头",
            "pipe": "相邻管段",
            "joint": "接口件",
        }
        for other in items:
            ext = arc_points(other) * 1000
            if np.any(ext.max(0) < center - radius) or np.any(
                ext.min(0) > center + radius
            ):
                continue
            tag = other["id"]
            m = (
                target
                if tag == item["id"]
                else load_mesh(root / "parts" / tag / "part.step")
            )
            group = (
                what
                if tag == item["id"]
                else "pipe"
                if records[tag]["kind"] in ("straight", "elbow")
                else "joint"
            )
            rows.append(mesh_row(tag, group, colors[group], m))
            geometry[tag] = mesh_mappers(m)
        box = bounds(rows)
        box[0, 0] = max(box[0, 0], center[0] - radius)
        box[1, 0] = min(box[1, 0], center[0] + radius)
        clip = (0, box[0, 0], box[1, 0])
        photo = native_image(geometry, rows, box, [1.08, -1, 0.59], clip)
        sheet(
            root / filename,
            f"{title} · {item['id']}  {item['dn']}",
            rows,
            colors,
            names,
            box,
            photo,
        )


def html_page(root, rows, build, source, program, audit):
    def link(file, label):
        relative = Path(file).as_posix()
        if not (root / relative).is_file():
            return ""
        return f'<a href="{escape(quote(relative, safe="/"))}">{escape(str(label))}</a>'

    def picture(file, caption):
        if not (root / file).is_file():
            return ""
        src = escape(quote(file, safe="/"))
        return f'<figure><a href="{src}"><img src="{src}" loading="lazy" alt="{escape(caption)}"></a><figcaption>{escape(caption)}</figcaption></figure>'

    def doclinks(items):
        return (
            '<div class="links">'
            + "".join(link(path, label) for path, label in items)
            + "</div>"
        )

    def cells(*values):
        return "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>"

    rows_html = []
    groups = {
        "hull": "船壳",
        "structure": "结构",
        "deck": "甲板",
        "piping": "管系",
        "outfit": "舾装",
    }
    for row in rows:
        tag = row["id"]
        candidates = [
            (f"parts/{tag}/part.step", "STEP"),
            (f"drawings/{tag}.dxf", "成品中面 DXF"),
            (f"templates/{tag}.dxf", "剖面样板"),
        ]
        if row["kind"] == "frame":
            frame_dir = f"production/frames/{tag}"
            candidates.extend(
                (f"{frame_dir}/{filename}", label)
                for filename, label in (
                    ("web-cut.dxf", "腹板净料"),
                    ("web-original.dxf", "原始腹板轮廓"),
                    ("return-section.dxf", "回边截面"),
                    ("return-plan.dxf", "回边定位图"),
                    ("return-formed.step", "回边成形件"),
                    ("weld-locations.step", "焊缝位置"),
                )
            )
        desc = " / ".join(
            filter(
                None,
                (
                    groups.get(row["group"], row["group"]),
                    row.get("system"),
                    row.get("dn"),
                ),
            )
        )
        rows_html.append(
            "<tr><td>"
            + escape(tag)
            + "</td><td>"
            + escape(desc)
            + "</td><td>"
            + escape(row["kind"])
            + "</td><td>"
            + doclinks(candidates)
            + "</td></tr>"
        )
    checks = audit["checks"]
    passed = sum(bool(v["passed"]) for v in checks.values())
    failed = [k for k, v in checks.items() if not v["passed"]]
    status = "全部通过" if audit["passed"] else "存在未通过项"
    stage_rows = "".join(
        cells(
            s["id"], len(s["ops"]), ", ".join(dict.fromkeys(i["op"] for i in s["ops"]))
        )
        for s in program["stages"]
    )
    two_d = "".join(
        picture(f, c)
        for f, c in [
            (
                "general-arrangement.png",
                "整船俯视与舷侧正投影。阴影与界线标定已建模分段。",
            ),
            ("views/assembly.png", "实际分段总装，可在三维查看器关闭船壳和甲板。"),
            ("local-pipe-plan.png", "双管系中心线平面。框位、阀位与转向来自装配记录。"),
            ("frame-section.png", "代表性框站的原生几何截面及双舷穿孔。"),
            ("views/exploded.png", "按分系统错开显示，安装位置以总装 STEP 为准。"),
            ("views/section.png", "以限界平面截取局部船段内部。"),
            ("views/frames.png", "独立板架近景。"),
            ("views/piping.png", "舱内管段与管件近景。"),
            ("valve-detail.png", "实装蝶阀、接口法兰、垫片与相邻管段。"),
            ("elbow-detail.png", "原生弯头与相连直管，可见管壁及端部截面。"),
        ]
    )
    switches = doclinks(
        [
            ("views/viewer.html", "离线交互三维查看器"),
            ("block-assembly.step", "分段总装 STEP"),
            ("general-arrangement.step", "整船定位 STEP"),
            ("pipe-gallery.step", "整套管系 STEP"),
        ]
    )
    tables = doclinks(
        [
            ("parts.csv", "零件总表"),
            ("plate-register.csv", "板件加工表"),
            ("spools.csv", "管段及切长"),
            ("ports.csv", "端口坐标与朝向"),
            ("penetrations.csv", "穿孔坐标与间隙"),
            ("production/frames/frame-pieces.csv", "横框腹板与回边明细"),
            ("production/frames/weld-location-register.csv", "焊缝位置登记表"),
            ("production/frames/fabrication-audit.json", "横框分件几何复核"),
            ("pipe-networks.json", "管线、接头与支撑记录"),
        ]
    )
    model_files = doclinks(
        [
            ("program.json", "完整建模指令"),
            ("local_input.json", "本地尺寸与源几何输入"),
            ("result.json", "模型生成记录"),
            ("ai-provenance.json", "原始模型回复与交付程序的逐阶段核对"),
            ("build.json", "构建摘要"),
            ("geometry-audit.json", "各项验收与实测值"),
            ("exchange-audit.json", "STEP / DXF 交换文件终验"),
        ]
    )
    local_sources = doclinks(
        [
            ("source.json", "船壳导入及截面记录"),
            ("parts/KCS_parent_surface/part.step", "全船原生型面 STEP"),
            ("sources/" + Path(source["source"]).name, "下载的源船壳档案"),
            ("sources/flamingo/" + VALVE, "原始 DN80 蝶阀 STEP"),
            ("sources/flamingo/SOURCES.json", "管件目录版本与 SHA-256"),
            (
                "sources/NAPA-panel-relations.json",
                "另船 NAPA 中舯的面板、骨材与开孔关系",
            ),
            ("sources/NAPA-OHCM.source.json", "NAPA 中舯交换样本来源与原件摘要"),
            ("sources/flamingo/NOTICE.md", "管件来源说明"),
            ("sources/flamingo/LICENSE", "LGPL 许可证"),
            ("sources/flamingo/COPYING.GPL-3.0.txt", "随附 GPL 条款"),
        ]
    )
    safe_source = source.get("source_page", "")
    source_site = (
        f'<a href="{escape(safe_source)}">SIMMAN / KCS 原始几何</a>'
        if safe_source.startswith("https://")
        else ""
    )
    systems = "、".join(SYSTEM_NAMES.get(s, s) for s in build["systems"])
    failed_list = (
        "<p>未通过项目：" + escape("，".join(failed)) + "</p>" if failed else ""
    )
    part_listing = "".join(rows_html)
    stock_html = ""
    stock_dir = root / "production"
    if (stock_dir / "stock-plates.csv").is_file():
        with (stock_dir / "stock-plates.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            stock_rows = list(csv.DictReader(stream))
        registered = [r for r in stock_rows if (stock_dir / r["dxf"]).is_file()]
        info = (
            read(stock_dir / "stock-audit.json")
            if (stock_dir / "stock-audit.json").is_file()
            else {}
        )
        note = ""
        if "stock_width_m" in info and "stock_length_m" in info:
            note = (
                f"料板幅面上限 {info['stock_width_m']:g} × {info['stock_length_m']:g} m，"
                f"孔边到排缝最小净距 {info['minimum_bore_edge_to_seam_m'] * 1000:g} mm。"
            )
        links = doclinks(
            [
                ("production/stock-plates.csv", "净板排缝与尺寸表"),
                ("production/stock-audit.json", "净板幅面、体积与孔边审计"),
            ]
        )
        body = "".join(
            "<tr><td>"
            + escape(r["mark"])
            + "</td><td>"
            + escape(r["parent"])
            + "</td><td>"
            + f"{float(r['width_m']):.3f} × {float(r['length_m']):.3f}"
            + "</td><td>"
            + link("production/" + r["dxf"], "净板 DXF")
            + "</td></tr>"
            for r in registered
        )
        stock_html = (
            f"<h3>甲板与隔板净板下料</h3><p>已交付 {len(registered)} 张单板 DXF，"
            f"涉及 {len(set(r['parent'] for r in stock_rows))} 个母件。{note}"
            f"轮廓采用安装净尺寸，焊接、切割和成形余量需由制造工艺给定。</p>{links}"
            f"<details><summary>逐张打开净板图（{len(registered)} 张）</summary><div class='scroll'><table>"
            f"<thead><tr><th>净板号</th><th>母件</th><th>外接尺寸 / m</th><th>图纸</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div></details>"
        )
    design_sha = escape(build["program_sha256"])
    model = escape(build["generation_model"])
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KCS 首肩部分段 · 船体与管系工程资料</title><style>
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:#f7f8f2;color:#19393d;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}}
header{{background:#163c41;color:#f1f4ea}}header div,main,footer{{max-width:1370px;margin:auto;padding:0 36px}}
header div{{display:flex;gap:40px;align-items:center;justify-content:space-between;min-height:60px}}header a{{color:#e8efe8;text-decoration:none}}nav{{display:flex;gap:27px}}
h1{{font-size:clamp(38px,6.4vw,83px);line-height:1.15;letter-spacing:-.055em;margin:50px 0 16px}}h2{{font-size:clamp(28px,3vw,43px);letter-spacing:-.035em;line-height:1.2;margin:55px 0 18px}}
h3{{font-size:23px;margin:26px 0 8px}}p{{max-width:78ch}}a{{color:#225f68;text-underline-offset:.18em}}.hero{{width:100%;border:1px solid #d1d8cf;margin:22px 0 8px}}
.links{{display:flex;flex-wrap:wrap;gap:7px 18px}}.stats{{display:flex;flex-wrap:wrap;gap:40px;border-block:1px solid #c6d0c7;padding:16px 0;margin:22px 0}}.stats b{{font-size:27px;margin-right:7px}}
.gallery{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}}figure{{margin:0}}figure img{{width:100%;display:block;background:#eef2ea;border:1px solid #d2dacf}}figcaption{{padding:7px 1px 15px;color:#4e6264;font-size:14px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:8px 11px;border-bottom:1px solid #d5dcd4}}th{{color:#486264}}td{{overflow-wrap:anywhere}}.scroll{{overflow:auto;max-height:620px}}
input{{font:inherit;width:min(360px,100%);padding:8px;border:1px solid #b7c6bc;background:#fdfef9;margin:9px 0}}
code{{font:13px ui-monospace,monospace;overflow-wrap:anywhere}}footer{{padding-block:45px;color:#4b6061}}@media(max-width:760px){{header div,main,footer{{padding-inline:15px}}nav{{gap:10px;font-size:12px}}.gallery{{grid-template-columns:1fr}}.stats{{gap:15px}}}}
</style><header><div><strong>KCS / 船体与舾装</strong><nav><a href="#draw">工程图</a><a href="#fabrication">生产资料</a><a href="#audit">验收</a></nav></div></header>
<main><h1>KCS 首肩部分段</h1><p>在 SIMMAN / SVA 公布的 KCS 型面上，为首肩部建立横向板架、局部甲板、侧纵骨，以及{escape(systems)}。总布置图给出分段在完整母型上的位置。</p>
{switches}<a href="whole-ship.png"><img class="hero" src="whole-ship.png" alt="全船 KCS 型面及详细设计范围"></a>
<div class="stats"><span><b>{build["native_piece_count"]}</b>个原生部件</span><span><b>{build["structural_plates_and_members"]}</b>个结构件</span><span><b>{build["openings"]}</b>处穿孔</span><span><b>{passed}/{len(checks)}</b>项验收通过</span></div>
<section id="draw"><h2>工程图</h2><div class="gallery">{two_d}</div></section>
<section id="fabrication"><h2>生产资料与实装坐标</h2><p>船体世界坐标及管段坐标表使用米，STEP 原生建模与 DXF 轮廓使用毫米。每个板件可按零件号取出。船壳剖面样板用于横截面放样。</p>{tables}{stock_html}
<h3>零件导航</h3><label for="query">按零件号、分系统或类别查找</label><br><input type="search" id="query" placeholder="例如 valve、frame 或 service_water">
<div class="scroll"><table><thead><tr><th>零件号</th><th>分系统</th><th>类别</th><th>文件</th></tr></thead><tbody id="parts">{part_listing}</tbody></table></div></section>
<section id="audit"><h2>建模与几何验收</h2><p>{model} 生成此建模序列。模型选择工序、站位引用与符号关系，本地输入为实际尺寸，原生 CAD 内核构建并检查几何。当前验收结果为<strong>{status}</strong>。</p>{failed_list}
{model_files}<p>检查范围包含原生形体有效性、框架贴合、管端连接、穿孔与间隙，以及支撑几何。此包为概念空间协调与生产资料示范，强度、焊接工艺及液压额定工况仍需专项设计与校核。</p>
<table><thead><tr><th>阶段</th><th>指令数</th><th>实际指令类型</th></tr></thead><tbody>{stage_rows}</tbody></table>
<p>建模指令 SHA-256<br><code>{design_sha}</code></p></section>
<section><h2>基础几何与目录来源</h2><p>船壳继承公开母型。阀体和目录规格来自 Flamingo。模型提出的局部结构与管路属于本次研究设计。</p>{local_sources}<div class="links">{source_site}<a href="https://github.com/oddtopus/flamingo/tree/{REVISION}">Flamingo 固定版本</a></div></section>
</main><footer>图纸和本地文件链接均可离线打开。</footer><script>document.getElementById('query').oninput=e=>{{const q=e.target.value.toLowerCase().trim();for(const r of document.querySelectorAll('#parts tr'))r.hidden=!r.textContent.toLowerCase().includes(q)}}</script></html>"""
    (root / "index.html").write_text(text, encoding="utf8")


def delivery(root, *, index_only=False):
    root = Path(root).resolve()
    with (root / "parts.csv").open(encoding="utf-8-sig", newline="") as src:
        parts = list(csv.DictReader(src))
    with (root / "penetrations.csv").open(encoding="utf-8-sig", newline="") as src:
        openings = list(csv.DictReader(src))
    plans = read(root / "pipe-networks.json")
    inputs = read(root / "local_input.json")
    source = read(root / "source.json")
    program = read(root / "program.json")
    build = read(root / "build.json")
    audit = read(root / "geometry-audit.json")
    limits = (inputs["bindings"]["block_aft"], inputs["bindings"]["block_fore"])
    if (
        sha256((root / "program.json").read_bytes()).hexdigest()
        != build["program_sha256"]
    ):
        raise ValueError("Program bytes do not match this build.")
    if index_only:
        html_page(root, parts, build, source, program, audit)
        return root / "index.html"
    geo = load_mesh(root / "parts/KCS_parent_surface/part.step")
    top_side(root, geo, limits)
    whole_ship(root, geo, limits)
    pipe_plan(root, plans, parts, limits)
    frame_section(root, parts, openings)
    detailed_fittings(root, plans, parts)
    reference = Path(source["source"])
    if (
        reference.is_file()
        and sha256(reference.read_bytes()).hexdigest()
        == source["archive_or_file_sha256"]
    ):
        dest = root / "sources" / reference.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(reference, dest)
    if REFERENCE.is_dir():
        shutil.copytree(REFERENCE, root / "sources/flamingo", dirs_exist_ok=True)
    for reference in (
        root.parent / "NAPA-panel-relations.json",
        REFERENCE.parent / "NAPA-OHCM.source.json",
    ):
        if reference.is_file():
            (root / "sources").mkdir(exist_ok=True)
            shutil.copyfile(reference, root / "sources" / reference.name)
    html_page(root, parts, build, source, program, audit)
    return root / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block_out", type=Path)
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Refresh the local file index after additional audits or drawings.",
    )
    options = parser.parse_args()
    print(delivery(options.block_out, index_only=options.index_only))
