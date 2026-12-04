"""Render archived, accepted OCCT bodies directly, without generated imagery or model calls."""

import argparse
import json
from pathlib import Path

import cadquery as cq
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from cad_environment import CadEnvironment
from naval_build import crossing
from passage_sources import load_fixture


def render(objects, size, direction=(1.3, -1.9, 1.45), *, target=None, scale=None, up=(0, 0, 1)):
    scene = vtk.vtkRenderer()
    scene.SetBackground(.938, .950, .953)
    scene.SetBackground2(.985, .987, .980)
    scene.GradientBackgroundOn()
    scene.AutomaticLightCreationOff()
    for pos, power in [((-.55, .85, 1), .74), ((.9, .35, .65), .45), ((0, -.5, 1), .27)]:
        lamp = vtk.vtkLight()
        lamp.SetLightTypeToCameraLight()
        lamp.SetPosition(*pos)
        lamp.SetFocalPoint(0, 0, 0)
        lamp.SetIntensity(power)
        scene.AddLight(lamp)
    for shape, colour, opacity, tol in objects:
        poly = (shape if isinstance(shape, vtk.vtkPolyData) else
                shape.toVtkPolyData(tolerance=tol, angularTolerance=.07, normals=True))
        surfaces = vtk.vtkTriangleFilter()
        surfaces.SetInputData(poly)
        surfaces.PassLinesOff()
        surfaces.PassVertsOff()
        surfaces.Update()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(surfaces.GetOutput())
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*colour)
        prop.SetOpacity(opacity)
        prop.SetInterpolationToPhong()
        prop.SetAmbient(.21)
        prop.SetDiffuse(.76)
        prop.SetSpecular(.27)
        prop.SetSpecularPower(37)
        scene.AddActor(actor)
    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.SetMultiSamples(0)
    win.SetSize(size[0]*2, size[1]*2)
    win.AddRenderer(scene)
    scene.SetUseFXAA(True)
    cam = scene.GetActiveCamera()
    cam.ParallelProjectionOn()
    cam.SetViewUp(*up)
    cam.SetPosition(*direction)
    cam.SetFocalPoint(0, 0, 0)
    scene.ResetCamera()
    if target is not None:
        dist = cam.GetDistance()
        vec = np.asarray(direction, dtype=float)
        cam.SetFocalPoint(*target)
        cam.SetPosition(*(np.asarray(target) + dist*vec/np.linalg.norm(vec)))
    if scale:
        cam.SetParallelScale(scale)
    else:
        # Fit the projected tessellation bounds, including elongated hulls, to this viewport.
        visible = []
        actors = scene.GetActors()
        actors.InitTraversal()
        for _ in range(actors.GetNumberOfItems()):
            actor = actors.GetNextActor()
            visible.append(vtk_to_numpy(actor.GetMapper().GetInput().GetPoints().GetData()))
        p = np.concatenate(visible)
        eye = np.asarray(direction, dtype=float)
        eye /= np.linalg.norm(eye)
        right = np.cross(up, eye); right /= np.linalg.norm(right)
        vertical = np.cross(eye, right)
        x, y = p @ right, p @ vertical
        focus = right*(x.max()+x.min())/2 + vertical*(y.max()+y.min())/2 + eye*np.mean(p @ eye)
        dist = cam.GetDistance()
        cam.SetFocalPoint(*focus)
        cam.SetPosition(*(focus + eye*dist))
        cam.SetParallelScale(max(np.ptp(y)/2, np.ptp(x)*size[1]/(2*size[0]))*1.17)
    cam.OrthogonalizeViewUp()
    scene.ResetCameraClippingRange()
    win.Render()
    capture = vtk.vtkWindowToImageFilter()
    capture.SetInput(win)
    capture.ReadFrontBufferOff()
    capture.Update()
    data = capture.GetOutput()
    w, h, _ = data.GetDimensions()
    rgb = vtk_to_numpy(data.GetPointData().GetScalars()).reshape(h, w, -1)
    result = Image.fromarray(rgb[::-1].copy()).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    win.Finalize()
    return result


STEEL = (.40, .56, .63)
MACHINED = (.75, .59, .36)
HULL = (.34, .58, .67)
BG = "#f9faf8"
INK = "#122d36"


def fonts(size, bold=False):
    candidates = ([Path("C:/Windows/Fonts/msyhbd.ttc"), Path("C:/Windows/Fonts/msyh.ttc")] if bold
                  else [Path("C:/Windows/Fonts/msyh.ttc")])
    candidates += [Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
    for f in candidates:
        if f.is_file():
            return ImageFont.truetype(str(f), size)
    raise RuntimeError("Rendering the Chinese labels requires Microsoft YaHei or Noto Sans CJK.")


def label(d, pos, text, size, bold=False, fill=INK):
    d.text(pos, text, fill=fill, font=fonts(size, bold), anchor="lt")


def body(record):
    env = CadEnvironment(record["source"]["document"])
    state = env.initial
    for event in record["events"]:
        if event["kind"] == "accepted":
            state = env.apply(state, event["decision"])
        elif event["kind"] == "designer_edit":
            state = env.edit(state, event["changes"])
    env.finish(state)
    return cq.Shape.cast(state.execution.construction_shape)


def gallery(cases, out):
    items = [
        ("pump_seal_gland", "泵密封座", "中央通孔与平底台阶", (1.2, -1.5, 1.95)),
        ("ventilation_transition", "通风变径模芯", "两道圆截面放样形成锥面", (1.35, -2, .98)),
        ("actuator_stepped_spindle", "执行器阶梯轴", "闭合母线绕轴形成回转体", (1.35, -2, 1.04)),
        ("robot_cable_saddle", "机器人线缆鞍座", "带圆弧端部的盲槽保留底板", (1, -2, 2.1)),
        ("index_table_flange", "分度台法兰", "分度圆上的等距通孔", (1.2, -1.6, 2.2)),
        ("inspection_port_gasket", "检修口垫片", "同心椭圆内孔及外缘", (1, -1.5, 2.0)),
    ]
    sheet = Image.new("RGB", (1500, 870), BG)
    d = ImageDraw.Draw(sheet)
    label(d, (38, 25), "已验收的机械零件", 42, True)
    label(d, (39, 88), "按实际建模序列重放后渲染。每件采用独立视图比例，长度单位为 m。", 21)
    for i, (name, title, caption, direction) in enumerate(items):
        record = cases[name]
        shape = body(record)
        x, y = 36 + 481*(i%3), 139 + 355*(i//3)
        sheet.paste(render([(shape, STEEL if i not in (0, 5) else MACHINED, 1, .00015)], (465, 241), direction), (x, y))
        label(d, (x, y+254), title, 27, True)
        label(d, (x, y+293), caption + "  ·  " + record["id"][:8], 18)
    sheet.save(out / "mechanical-cases.png", optimize=True)


def ship(cases, out):
    record = cases["kcs_trim_transfer"]
    scene = load_fixture("kcs").scene
    steps = [r["decision"]["tokens"] for r in record["events"] if r["kind"] == "accepted"]
    solid, complete = scene.construct(steps, scene.station, {})
    if not complete:
        raise ValueError("Missing accepted penetration")
    ref = steps[0][1]
    role, (_, od) = next((k, pair) for k, pair in scene.route_symbols.items() if pair[0] == ref)
    segment, centre = crossing(scene.lines[role], scene.station)
    diameter = scene.dimensions(scene.station, {})[od] + scene.clearance
    station_plate = (solid, (.85, .49, .24), 1, .000002)
    sheet = Image.new("RGB", (1500, 855), BG)
    d = ImageDraw.Draw(sheet)
    label(d, (38, 25), "KCS 集装箱船  /  压载管穿舱", 39, True)
    label(d, (40, 86), "SIMMAN / SVA 公开 IGES 船壳给出截面。橙色为本工单完成的横舱壁。", 22)
    # Show the far-side hull and the real plate together as an open cutaway, with no invented ship structures.
    sheet.paste(render([(scene.hull._half, HULL, 1, .00004), station_plate],
                       (1420, 338), (-.68, -1.65, .96)), (40, 128))
    label(d, (41, 478), "单侧船壳剖示   ·   船体取段位置", 21, True)
    sheet.paste(render([station_plate], (690, 243), (1.4, -.22, .21)), (40, 521))
    sheet.paste(render([station_plate], (690, 243), (1, -.75, .42),
                       target=np.array(centre)*1000, scale=diameter*1000*.98), (768, 521))
    label(d, (41, 778), "横舱壁全貌", 22, True)
    label(d, (769, 778), "实际孔口局部", 22, True)
    label(d, (41, 814), f"工单 {record['id'][:12]}    ·    图中使用实际船体及舱壁比例", 16)
    label(d, (769, 814), f"设计孔径 {diameter:.4f} m    ·    已校验贯通与另一管位保材", 16)
    sheet.save(out / "kcs-passage.png", optimize=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    index = {r["case_id"]: r["work_order"] for r in json.loads(args.index.read_bytes())["runs"]}
    cases = {index[r["id"]]: r for r in map(json.loads, args.cases.read_text(encoding="utf8").splitlines())
             if r["id"] in index}
    args.out.mkdir(parents=True, exist_ok=True)
    gallery(cases, args.out)
    ship(cases, args.out)
