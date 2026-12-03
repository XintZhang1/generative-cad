"""Render named engineering meshes from the pinned C-JOB / NTNU research vessel model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from quality.render_cases import BG, label, render

ROOT = Path(__file__).resolve().parents[1]
CREDIT = "原设计 polarkonsult  ·  CAD 由 C-JOB / NTNU 制作与发布  ·  数据许可 CC BY-NC 4.0  ·  本图按设备分组着色"


def meshes(src, decoder, folder):
    raw = (src / "gunnerus.glb").read_bytes()
    if sha256(raw).hexdigest() != "a1ab9e01b5f0d97df2ccd852adb142b9d025b34ac415d5452ec13cb48a9b6e24":
        raise ValueError("Unexpected vessel mesh revision")
    gltf = json.loads(raw[20:20+struct.unpack_from("<I", raw, 12)[0]])
    subprocess.run(["node", str(ROOT / "quality/decode_gunnerus.cjs"), str(src / "gunnerus.glb"),
                    str(folder), str(decoder)], check=True)
    views = [(folder / f"view-{i}.bin").read_bytes() for i in range(len(gltf["bufferViews"]))]
    def values(index):
        acc = gltf["accessors"][index]
        view = gltf["bufferViews"][acc["bufferView"]]
        dtype = np.dtype({5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]])
        cols = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
        return np.ndarray((acc["count"], cols), dtype=dtype, buffer=views[acc["bufferView"]],
                          offset=acc.get("byteOffset", 0), strides=(view.get("byteStride", cols*dtype.itemsize), dtype.itemsize))
    shapes = {}
    for idx in gltf["scenes"][0]["nodes"]:
        parent = gltf["nodes"][idx]
        child = gltf["nodes"][parent["children"][0]]
        prim = gltf["meshes"][child["mesh"]]["primitives"][0]
        pos = values(prim["attributes"]["POSITION"]) * child["scale"] + child["translation"]
        pts = np.ascontiguousarray(np.column_stack((pos[:, 0], -pos[:, 2], pos[:, 1])))
        tri = np.ascontiguousarray(values(prim["indices"]).reshape(-1), dtype=np.int64)
        offsets = np.arange(0, len(tri)+1, 3, dtype=np.int64)
        vp, vc = vtk.vtkPoints(), vtk.vtkCellArray()
        vp.SetData(numpy_to_vtk(pts, deep=True))
        vc.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(tri, deep=True))
        mesh = vtk.vtkPolyData()
        mesh.SetPoints(vp)
        mesh.SetPolys(vc)
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(mesh)
        normals.SetFeatureAngle(40)
        normals.ConsistencyOff()
        normals.Update()
        shapes[parent["name"]] = normals.GetOutput()
    return shapes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "data/gunnerus/derived/3d")
    p.add_argument("--decoder", type=Path, default=ROOT / ".cad/gltf-tools/node_modules/meshoptimizer")
    p.add_argument("--out", type=Path, default=ROOT / "examples/renders/gunnerus-vessel.png")
    args = p.parse_args()
    shapes = meshes(args.source, args.decoder, ROOT / ".cad/gunnerus-view")
    inventory = json.loads((args.source / "gunnerus-parts.json").read_bytes())
    colours = {"hull": (.295, .50, .57), "super": (.82, .85, .80), "outfit": (.40, .48, .49),
               "g5": (.92, .56, .24), "g7": (.28, .38, .44), "g2": (.39, .42, .40),
               "g1": (.90, .43, .23), "g4": (.42, .61, .54)}
    objects = {r["node"]: (shapes[r["node"]], colours[r["group_key"]], 1, None) for r in inventory}
    parts = [("part02", "船尾液压 A 形架", "设备清单 80   ·   6 t"),
             ("part03", "主甲板折臂起重机", "设备清单 77 / 85"),
             ("part19", "左舷全回转推进器", "C-JOB 模型中的左舷推进单元")]
    sheet = Image.new("RGB", (1500, 1020), BG)
    d = ImageDraw.Draw(sheet)
    label(d, (40, 26), "R/V Gunnerus  /  科考船与甲板设备", 42, True)
    label(d, (41, 90), "NTNU 实船工程模型，按原始设备分组取景。下排为同一装配中的独立部件。", 22)
    bow = -1 if shapes["part02"].GetCenter()[0] > shapes["part00"].GetCenter()[0] else 1
    sheet.paste(render(list(objects.values()), (1410, 435), (.75*bow, -1.7, .75)), (45, 142))
    for i, (key, title, caption) in enumerate(parts):
        x, y = 41+481*i, 604
        sheet.paste(render([objects[key]], (458, 248), (1.25, -1.8, .96)), (x, y))
        label(d, (x, y+260), title, 26, True)
        label(d, (x, y+300), caption, 19)
    label(d, (42, 966), CREDIT, 17)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    sheet.save(args.out, optimize=True)
    print(len(objects), sum(o[0].GetNumberOfPolys() for o in objects.values()), "triangles", flush=True)


if __name__ == "__main__":
    main()
