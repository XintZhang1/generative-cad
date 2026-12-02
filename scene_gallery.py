"""Render paired STEP outputs and package portable, editable trial evidence."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rendering import PAPER, conditions, fit_camera, studio_rgb, triangles


# Both members of a pair share a camera, framing and scale.
PAIRS = (
    (
        "boat",
        ("港口工作艇", "Harbour workboat"),
        (-66, 24),
        (
            ("forward", "前置甲板室", "Forward deckhouse"),
            ("aft", "后置甲板室", "Aft deckhouse"),
        ),
        "deckhouse_center_x_m",
        ("甲板室中心 X", "Deckhouse centre X"),
    ),
    (
        "plane",
        ("民用滑翔机", "Civil glider"),
        (-53, 16),
        (("high", "上单翼", "High wing"), ("low", "下单翼", "Low wing")),
        "left_wing_level_m",
        ("左主翼中面 Z", "Left wing midplane Z"),
    ),
    (
        "car",
        ("民用旅行车", "Touring car"),
        (-65, 22),
        (
            ("forward", "前置行李箱", "Forward roof box"),
            ("aft", "后置行李箱", "Aft roof box"),
        ),
        "roof_cargo_center_x_m",
        ("行李箱中心 X", "Roof box centre X"),
    ),
    (
        "robot",
        ("室内导览机器人", "Indoor guide robot"),
        (12, 14),
        (("left", "左侧托盘", "Left tray"), ("right", "右侧托盘", "Right tray")),
        "tray_level_m",
        ("指定侧托盘中面 Z", "Tray midplane Z on requested side"),
    ),
)
RESULT_FIELDS = (
    "case",
    "brief",
    "dimensions_m",
    "stop",
    "model",
    "mode",
    "geometry",
    "operations",
    "relations",
    "operation_order_sha256",
    "elapsed_s",
    "kind",
    "compiler_provenance",
    "accepted_source_attempt",
    "accepted_proposal_sha256",
    "scale_test",
)
ATTEMPT_FIELDS = (
    "status",
    "index",
    "op",
    "solids",
    "volume_m3",
    "proposal_sha256",
    "unbound",
    "source_attempt",
    "source_status",
    "request_task",
)
PRIVATE_STRING = re.compile(
    r"(?:[a-zA-Z]:[\\/]|\\\\[a-zA-Z0-9_.-]+\\|(?:^|\s)/(?:home|Users|tmp|mnt|var|opt)/"
    r"|\bsk-[a-zA-Z0-9_-]{14,}|\bBearer\s+[a-zA-Z0-9._-]{12,})",
    re.I,
)
PRIVATE_KEY = re.compile(
    r"^(?:api[_-]?key|authorization|access[_-]?token|password|secret)$", re.I
)


def check_public(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if PRIVATE_KEY.fullmatch(key):
                raise ValueError("Private field found in a selected artifact")
            check_public(key)
            check_public(item)
    elif isinstance(value, list):
        for item in value:
            check_public(item)
    elif isinstance(value, str) and PRIVATE_STRING.search(value):
        raise ValueError("Private path or credential found in a selected artifact")


def public_report(row):
    report = {k: row[k] for k in RESULT_FIELDS if k in row}
    report["attempts"] = [
        {k: attempt[k] for k in ATTEMPT_FIELDS if k in attempt}
        for attempt in row.get("attempts", [])
    ]
    check_public(report)
    return report


def read_case(root, case_id):
    base = root / case_id
    path = base / "case_result.json"
    if not path.is_file():
        return None, None
    row = json.loads(path.read_bytes())
    if row["case"] != case_id:
        raise ValueError(f"Case identifier disagrees with folder {case_id}")
    # Trial runs may have been moved to another root or another OS.
    leaf = re.split(r"[\\/]", row["directory"].rstrip("/\\"))[-1]
    if leaf in ("", ".", ".."):
        raise ValueError(f"Invalid generation directory for {case_id}")
    folder = base / leaf
    if not folder.is_dir() or folder.resolve().parent != base.resolve():
        raise ValueError(f"Generation directory missing for {case_id}")
    return public_report(row), folder


def paired_views(folders):
    import cadquery as cq

    meshes = [
        triangles(cq.importers.importStep(str(folder / "predicted.step")).val().wrapped)
        if folder
        else None
        for folder in folders
    ]
    return meshes


def render_pair(meshes, angle, width, height):
    available = [mesh for mesh in meshes if mesh is not None]
    if not available:
        return [None, None]
    camera = fit_camera(available, *angle)
    buffers = [
        conditions(mesh, camera, width) if mesh is not None else None for mesh in meshes
    ]
    union = np.logical_or.reduce(
        [buf[:, :, 0] > 0 for buf in buffers if buf is not None]
    )
    ys, xs = np.where(union)
    if not len(xs):
        raise ValueError("Rendered STEP geometry has an empty silhouette")
    box = (
        max(0, int(xs.min()) - 14),
        max(0, int(ys.min()) - 14),
        min(width, int(xs.max()) + 15),
        min(width, int(ys.max()) + 15),
    )
    size = (box[2] - box[0], box[3] - box[1])
    scale = min(width / size[0], height / size[1])
    target = tuple(max(1, round(n * scale)) for n in size)
    return [
        Image.fromarray(studio_rgb(buf))
        .crop(box)
        .resize(target, Image.Resampling.LANCZOS)
        if buf is not None
        else None
        for buf in buffers
    ]


def fonts():
    for regular, bold in (
        ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
        (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        ),
    ):
        if Path(regular).is_file() and Path(bold).is_file():
            break
    else:
        regular, bold = "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"
        return 1, [
            ImageFont.truetype(face, size)
            for face, size in ((bold, 35), (bold, 21), (regular, 16), (regular, 14))
        ]
    return 0, [
        ImageFont.truetype(face, size)
        for face, size in ((bold, 35), (bold, 21), (regular, 16), (regular, 14))
    ]


def gallery(cases, output):
    language, (title, heading, body, small) = fonts()

    def label(zh, en):
        return (zh, en)[language]

    w, h, gap, margin, row_h = 1168, 199, 14, 26, 317
    paper = tuple(PAPER.tolist())
    ink = "#172f39"
    sheet = Image.new("RGB", (w, 121 + 4 * row_h), "white")
    draw = ImageDraw.Draw(sheet)
    rows = [row for row, _ in cases.values() if row]
    passed = sum(r.get("geometry", {}).get("passed", False) for r in rows)
    assessed = sum("geometry" in r for r in rows)
    draw.text(
        (margin, 15),
        label("生成式 CAD · 配对场景实测", "Generative CAD | Paired scene trials"),
        font=title,
        fill=ink,
    )
    counts = label(
        f"已有记录 {len(rows)}/8   ·   已评测成品 {assessed}   ·   全项通过 {passed}",
        f"Recorded {len(rows)}/8   |   Measured {assessed}   |   Passed all checks {passed}",
    )
    draw.text((margin, 69), counts, font=body, fill=ink)
    cell_w = (w - 2 * margin - gap) // 2
    for i, (kind, name, angle, variants, metric, metric_name) in enumerate(PAIRS):
        y = 110 + i * row_h
        draw.text((margin, y), name[language], font=heading, fill=ink)
        ids = [f"{kind}_{v[0]}" for v in variants]
        native = [
            folder if row and row["stop"] == "executed" else None
            for row, folder in (cases[k] for k in ids)
        ]
        images = render_pair(paired_views(native), angle, cell_w, h)
        for j, (case_id, variant, image) in enumerate(zip(ids, variants, images)):
            x = margin + j * (cell_w + gap)
            row, _ = cases[case_id]
            top = y + 36
            draw.rectangle((x, top, x + cell_w - 1, top + h - 1), fill=paper)
            if image is not None:
                sheet.paste(
                    image,
                    (x + (cell_w - image.width) // 2, top + (h - image.height) // 2),
                )
            else:
                message = (
                    label("本次未生成 STEP 实体", "No STEP shape produced")
                    if row
                    else label("本案例未运行", "Case not run")
                )
                draw.text(
                    (x + cell_w // 2, top + h // 2),
                    message,
                    fill="#5b6b70",
                    font=body,
                    anchor="mm",
                )
            checks = (row or {}).get("geometry", {}).get("checks", {})
            status = (
                label("未评测", "Unmeasured")
                if not checks
                else label("通过", "Pass")
                if row["geometry"]["passed"]
                else label("未通过", "Fail")
            )
            check_count = (
                f"  {sum(c['passed'] for c in checks.values())}/{len(checks)}"
                if checks
                else ""
            )
            draw.text((x, top + h + 6), variant[1 + language], font=heading, fill=ink)
            color = "#247160" if checks and row["geometry"]["passed"] else "#8d4c30"
            draw.text(
                (x + cell_w - 2, top + h + 10),
                status + check_count,
                font=body,
                fill=color,
                anchor="ra",
            )
            value = checks.get(metric, {}).get("observed")
            if isinstance(value, (float, int)):
                caption = f"{metric_name[language]}  {value * 1000:+.1f} mm"
            elif checks:
                caption = label(
                    "目标特征在指定截面未检出",
                    "Target feature absent on tested section",
                )
            else:
                caption = (row or {}).get("stop", "")
            draw.text((x, top + h + 40), caption, font=small, fill="#435b63")
    sheet.save(output)


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def checked_artifact(path):
    if path.is_symlink():
        raise ValueError(f"Linked artifact {path.name}")
    if path.suffix == ".json":
        check_public(json.loads(path.read_bytes()))
    elif path.suffix == ".gcad":
        with ZipFile(path) as inner:
            if set(inner.namelist()) != {"shape.brep", "topology.json", "history.json"}:
                raise ValueError("Unexpected GCAD contents")
            for member in ("history.json", "topology.json"):
                check_public(json.loads(inner.read(member)))
    return path


def build(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    source = json.loads((root / "summary.json").read_bytes())
    cases = {
        f"{kind}_{variant[0]}": read_case(root, f"{kind}_{variant[0]}")
        for kind, _, _, variants, _, _ in PAIRS
        for variant in variants
    }
    rows = [row for row, _ in cases.values() if row]
    if {r["case"] for r in source["results"]} != {r["case"] for r in rows}:
        raise ValueError("Summary and case-result files disagree")
    summary = {
        k: source[k]
        for k in (
            "mode",
            "cases",
            "executed",
            "first_attempt_executed",
            "geometry_passed",
            "kind",
            "scale_consistent",
            "scaled_geometry_passed",
        )
        if k in source
    }
    summary["results"] = rows
    check_public(summary)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        png, archive = (
            Path(stage) / "comparison.png",
            Path(stage) / "editable-scenes.zip",
        )
        gallery(cases, png)
        with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
            bundle.write(png, png.name)
            bundle.writestr("summary.json", json_bytes(summary))
            for case_id, (row, folder) in cases.items():
                if row is None:
                    continue
                bundle.writestr(f"{case_id}/case_result.json", json_bytes(row))
                if row["stop"] == "executed":
                    for name in (
                        "predicted.step",
                        "predicted.gcad",
                        "document.json",
                        "predicted.png",
                    ):
                        if name == "predicted.png" and not (folder / name).exists():
                            continue
                        bundle.write(
                            checked_artifact(folder / name), f"{case_id}/{name}"
                        )
                for p in sorted(folder.glob("attempt-*/proposal.json")):
                    if (
                        re.fullmatch(r"attempt-\d+", p.parent.name)
                        and p.parent.resolve().parent == folder.resolve()
                    ):
                        bundle.write(
                            checked_artifact(p), f"{case_id}/{p.parent.name}/{p.name}"
                        )
        png.replace(out / png.name)
        archive.replace(out / archive.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument(
        "--out", type=Path, help="Output directory (defaults to the trial directory)"
    )
    args = parser.parse_args()
    build(args.trials, args.out or args.trials)


if __name__ == "__main__":
    main()
