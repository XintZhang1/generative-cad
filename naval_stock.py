"""Subdivide delivered planar steel plates within a stock envelope, preserving installed bores."""

import argparse
import csv
import json
import math
from pathlib import Path

import cadquery as cq
import ezdxf

from naval_structure import export_plate_dxf


def seams(lo, hi, stock, exclusion):
    # Find an evenly spaced grid that leaves material on both sides of every bore.
    cells = math.ceil((hi - lo) / stock)
    while True:
        pitch = min(stock, (hi - lo) / (cells - 0.5)) if cells > 1 else stock
        slack = max(cells * pitch - (hi - lo), 0)
        for i in range(1, 20):
            start = lo - slack * i / 20
            interior = [
                start + j * pitch
                for j in range(1, cells)
                if lo < start + j * pitch < hi
            ]
            if all(
                not any(abs(v - center) < radius for center, radius in exclusion)
                for v in interior
            ):
                return [lo, *interior, hi]
        cells += 1
        if cells > math.ceil((hi - lo) / stock) + 8:
            raise ValueError("No stock seam arrangement clears the actual bores.")


def split_plate(shape, plane, holes, width, length, edge_land):
    box = shape.BoundingBox()
    if plane == "XY":
        fixed = [box.zmin - 1, box.zlen + 2]
        ranges = ((box.xmin, box.xmax), (box.ymin, box.ymax))
        axes = (0, 1)
    else:
        fixed = [box.xmin - 1, box.xlen + 2]
        ranges = ((box.zmin, box.zmax), (box.ymin, box.ymax))
        axes = (2, 1)
    clips = [
        seams(*pair, stock, [(p[k], r + edge_land) for p, r in holes])
        for pair, stock, k in zip(ranges, (width, length), axes)
    ]
    for i, (a, b) in enumerate(zip(clips[0], clips[0][1:]), 1):
        for j, (c, d) in enumerate(zip(clips[1], clips[1][1:]), 1):
            if plane == "XY":
                tool = cq.Solid.makeBox(b - a, d - c, fixed[1], (a, c, fixed[0]))
            else:
                tool = cq.Solid.makeBox(fixed[1], d - c, b - a, (fixed[0], c, a))
            cut = shape.intersect(tool)
            for island, solid in enumerate(
                sorted(cut.Solids(), key=lambda s: s.Center().toTuple()), 1
            ):
                if not solid.isValid() or solid.Volume() <= 0:
                    raise ValueError("A stock intersection generated invalid material.")
                yield f"{i:02}_{j:02}_{island}", solid


def pack(block, stock_width_m=2.5, stock_length_m=12.0, edge_land_m=0.05):
    if (
        not 0 < stock_width_m <= stock_length_m
        or not 0 <= edge_land_m < stock_width_m / 2
    ):
        raise ValueError("Invalid stock envelope or seam clearance")
    import ast

    dest = block / "production"
    dest.mkdir(exist_ok=True)
    records = []
    controls = {}
    with (block / "parts.csv").open(encoding="utf-8-sig") as f:
        hosts = [r for r in csv.DictReader(f) if r["kind"] in ("deck", "bulkhead")]
    with (block / "penetrations.csv").open(encoding="utf-8-sig") as f:
        ports = list(csv.DictReader(f))
    for host in hosts:
        name = host["id"]
        solid = cq.importers.importStep(str(block / "parts" / name / "part.step")).val()
        plane = "YZ" if host["kind"] == "bulkhead" else "XY"
        bores = [
            (
                [1000 * v for v in ast.literal_eval(o["center_m"])],
                float(o["hole_diameter_m"]) * 500,
            )
            for o in ports
            if o["host"] == name
        ]
        parent_volume = solid.Volume()
        volumes = []
        for suffix, piece in split_plate(
            solid,
            plane,
            bores,
            stock_width_m * 1000,
            stock_length_m * 1000,
            edge_land_m * 1000,
        ):
            mark = name + "_" + suffix
            path = dest / (mark + ".dxf")
            export_plate_dxf(piece, path, plane)
            drawing = ezdxf.readfile(path)
            if drawing.units != 4 or not list(drawing.modelspace()):
                raise ValueError(f"Invalid millimetre DXF {mark}")
            bounds = piece.BoundingBox()
            width = (bounds.zlen if plane == "YZ" else bounds.xlen) / 1000
            length = bounds.ylen / 1000
            if width > stock_width_m + 1e-6 or length > stock_length_m + 1e-6:
                raise ValueError(f"Stock envelope exceeded by {mark}")
            v = piece.Volume()
            volumes.append(v)
            records.append(
                dict(
                    mark=mark,
                    parent=name,
                    plane=plane,
                    thickness_m=host["thickness_m"],
                    width_m=width,
                    length_m=length,
                    net_volume_m3=v / 1e9,
                    dxf=path.name,
                )
            )
        error = abs(sum(volumes) - parent_volume) / parent_volume
        if error > 1e-5:
            raise ValueError(f"Stock pieces lost material from {name}: {error}")
        controls[name] = dict(
            pieces=len(volumes), relative_volume_error=error, through_bores=len(bores)
        )
    with (dest / "stock-plates.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    report = dict(
        stock_width_m=stock_width_m,
        stock_length_m=stock_length_m,
        minimum_bore_edge_to_seam_m=edge_land_m,
        definition="Installed net outlines in drawing coordinates before welding, forming or cutting allowances.",
        pieces=len(records),
        parents=controls,
    )
    (dest / "stock-audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("block", type=Path)
    cli.add_argument("--stock-width-m", type=float, default=2.5)
    cli.add_argument("--stock-length-m", type=float, default=12.0)
    cli.add_argument("--edge-land-m", type=float, default=0.05)
    a = cli.parse_args()
    print(pack(a.block, a.stock_width_m, a.stock_length_m, a.edge_land_m))
