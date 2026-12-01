"""Render the first preselected, replayable public test case under one common camera."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from diffusion import sample
from kernel import read_step
from prepare import ROOT
from rendering import conditions, fit_camera, studio_rgb, triangles
from run import Engine


def render():
    dest = ROOT / "out" / "fusion_holdout"
    report = json.loads((dest / "comparison.json").read_text(encoding="utf-8"))
    names = ["prefix", "predicted", "authored"]
    meshes = [triangles(read_step(dest / (name + ".step"))) for name in names]
    camera = fit_camera(meshes, -63, 30)
    buffers = [conditions(m, camera, 304) for m in meshes]
    images = [studio_rgb(buffers[0]), sample(Engine().diffusion, buffers[1][None])[0], studio_rgb(buffers[2])]
    chinese = Path("C:/Windows/Fonts/msyh.ttc").exists()
    font = (
        ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 19) if chinese else ImageFont.load_default(size=19)
    )
    small = (
        ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14) if chinese else ImageFont.load_default(size=14)
    )
    titles = (
        ["已有实体", "自动续建 · 扩散预览", "作者的 STEP 成品"]
        if chinese
        else ["Visible solid", "Generated candidate", "Authored STEP"]
    )
    canvas = Image.new("RGB", (968, 394), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, image) in enumerate(zip(titles, images)):
        x = 14 + i * 318
        draw.text((x, 10), title, fill="#1b353f", font=font)
        canvas.paste(Image.fromarray(image), (x, 43))
    caption = (
        f"{report['id']}     D = {report['scoring_only_length_mm']:g} mm     IoU = {report['solid_iou']:.4f}"
    )
    draw.text((14, 357), caption, font=small, fill="#39545d")
    canvas.save(dest / "comparison.png")


if __name__ == "__main__":
    render()
