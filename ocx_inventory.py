"""Extract declared panel membership and symbolic dimensions from a public OCX exchange."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


def extract(archive):
    with ZipFile(archive) as z:
        members = [n for n in z.namelist() if n.lower().endswith((".3docx", ".xml"))]
        if len(members) != 1:
            raise ValueError("Expected a single OCX ship model.")
        root = ElementTree.fromstring(z.read(members[0]))
    units = {}
    for unit in root.findall(".//{*}Unit"):
        label = unit.find("{*}UnitName")
        if label is not None:
            units[unit.get("{http://www.w3.org/XML/1998/namespace}id")] = (
                (label.text or "").strip().lower()
            )
    sizes = {}
    panels = []
    for panel in root.findall(".//{*}Panel"):
        a = {k.rsplit("}", 1)[-1]: v for k, v in panel.attrib.items()}
        row = dict(
            id=a["id"],
            name=a["name"],
            role=a.get("functionType"),
            tightness=a.get("tightness"),
            plates=[],
            stiffeners=[],
            openings=[],
        )
        for plate in panel.findall("./{*}ComposedOf/{*}Plate"):
            mat = plate.find("{*}PlateMaterial")
            t = mat.find("{*}Thickness")
            if units.get(t.get("unit")) not in ("meter", "metre"):
                raise ValueError(f"Unrecognised OCX thickness unit {t.get('unit')}")
            metres = float(t.attrib["numericvalue"])
            sym = sizes.setdefault(metres, f"gauge_{len(sizes) + 1}")
            row["plates"].append(
                dict(
                    id=plate.attrib["id"],
                    name=plate.get("name"),
                    thickness_symbol=sym,
                    material_ref=mat.get("localRef"),
                )
            )
        for stiff in panel.findall("./{*}StiffenedBy/{*}Stiffener"):
            row["stiffeners"].append(
                dict(
                    id=stiff.attrib["id"],
                    name=stiff.get("name"),
                    section_ref=stiff.find("{*}SectionRef").get("localRef"),
                    trace_curves=[
                        e.tag.rsplit("}", 1)[-1]
                        for e in stiff.findall("./{*}TraceLine/*")
                    ],
                )
            )
        row["openings"] = [
            {"id": h.get("id"), "kind": h.tag.rsplit("}", 1)[-1]}
            for h in panel.findall("./{*}CutBy/*")
        ]
        panels.append(row)
    return {
        "source_sha256": sha256(Path(archive).read_bytes()).hexdigest(),
        "source_model": members[0],
        "source_kind": "OCX final-state structural relations",
        "bindings_m": {v: k for k, v in sizes.items()},
        "panels": panels,
        "counts": dict(
            panels=len(panels),
            **{
                k: sum(len(r[k]) for r in panels)
                for k in ("plates", "stiffeners", "openings")
            },
        ),
        "roles": dict(Counter(r["role"] for r in panels)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = extract(args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    print(data["counts"], data["roles"])
