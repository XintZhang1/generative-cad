"""Independent STEP reader and assembly inspection for the exported SGK fixture."""

import json
from math import isclose
from pathlib import Path

import cadquery as cq
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_IN, TopAbs_OUT
from OCP.gp import gp_Pnt
from PIL import Image, ImageDraw

from intranet.compiler import GEOMETRY_M, Program
from quality.render_cases import BG, label, render
from quality.rover_fixture import EDIT, ROOT, oracle, work_order


class StepReader:
    def __init__(self, shapes):
        self.shapes = shapes

    def inspect(self, commands, *, probes=()):
        observations = []
        for shape in self.shapes:
            if not shape.isValid() or len(shape.Solids()) != 1:
                raise ValueError("Invalid or disconnected STEP solid")
            observations.append({"volume_m3": shape.Volume()*1e-9, "area_m2": shape.Area()*1e-6,
                                 "faces": len(shape.Faces()), "edges": len(shape.Edges()), "vertices": len(shape.Vertices())})
        answers = []
        for i, point in probes:
            test = BRepClass3d_SolidClassifier(self.shapes[i].wrapped, gp_Pnt(*(v*1000 for v in point)), GEOMETRY_M*1000)
            answers.append({TopAbs_IN: "inside", TopAbs_OUT: "outside"}.get(test.State(), "boundary"))
        return observations, answers


def check(folder):
    j = work_order()
    j["bindings"]["stock_h"] = .010
    j["edits"] = [EDIT]
    program = Program.start(j["bindings"], j["relations"])
    shapes = {k: cq.importers.importStep(str(folder/(k+".step"))).val() for k in j["outputs"]}
    checks = oracle(StepReader(list(shapes.values())), program, {k: i for i,k in enumerate(shapes)}, j)
    from itertools import combinations
    intersections = {}
    for a,b in combinations(shapes, 2):
        common = shapes[a].intersect(shapes[b])
        if not common.isValid():
            raise ValueError("Invalid assembly intersection")
        volume = sum(abs(s.Volume()) for s in common.Solids())
        if volume > 0:
            raise ValueError(f"STEP assembly interference: {a}, {b}")
        intersections[f"{a}+{b}"] = volume
    checks["pair_interference_mm3"] = intersections
    extent = shapes["base"].BoundingBox()
    dims = [extent.xlen,extent.ylen,extent.zlen]
    expected = [program.symbols[k]*1000 for k in ("blank_l", "blank_w", "stock_h")]
    if not all(isclose(v, e, abs_tol=GEOMETRY_M*1000, rel_tol=0) for v,e in zip(dims,expected,strict=True)):
        raise ValueError("Independent stock extents disagree")
    checks["stock_extents_mm"] = dims
    return shapes, checks


def figure(shapes, path):
    colors = {"base": (.26,.43,.52), "left_guide": (.84,.51,.20), "right_guide": (.87,.67,.34)}
    image = Image.new("RGB", (1360, 640), BG)
    pen = ImageDraw.Draw(image)
    label(pen, (35, 18), "JPL 火星车连接条钻模", 36, True)
    label(pen, (36, 74), "由 SGK 导出的三件 STEP 回读。两导向孔中心距 64 mm，孔径 4.4 mm。", 20)
    for col, (title, offsets) in enumerate((("装配状态", (0,0)), ("分解视图", (18,18)))):
        objs = []
        for k, offset in zip(shapes, (0,*offsets), strict=True):
            part = shapes[k].translate((0,0,offset))
            objs.append((part, colors[k], 1, .008))
        x = 34 + 662*col
        label(pen, (x,128), title, 24, True)
        image.paste(render(objs, (624,370), direction=(.72,-1.9,1.45)), (x,176))
    label(pen, (35,566), "左侧带凸缘，右侧与板面齐平，为压脚让位。", 20)
    label(pen, (697,566), "两件导套沿 Z 轴抬起 18 mm，仅用于显示。", 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


if __name__ == "__main__":
    folder = ROOT/"out/rover-drill-fixture"
    shapes, checks = check(folder)
    (folder/"step-checks.json").write_text(json.dumps(checks,indent=2),encoding="utf8")
    figure(shapes, ROOT/"examples/renders/rover-drill-fixture.png")
