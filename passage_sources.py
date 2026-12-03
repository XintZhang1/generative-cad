"""Verified source geometry and shift instructions for civilian hull work."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

from naval_hull import SVA_SHA256
from passage_sections import KCSSection, NAPAWeb


ROOT = Path(__file__).resolve().parent
KCS_INPUTS = {
    "data/ship-kcs/KCS_hull_SVA.igs": SVA_SHA256,
    "examples/kcs_shoulder_run/local_input.json": "cd0907d64db6c41fe8f41544d5dacbd4159511d1459d77f22deef6d84bae647f",
    "examples/kcs_shoulder_run/program.json": "3fddd256718780c20960bb9240247d6228bc331bc0dff03bc55a4324985c1ebc",
}


WORK_ORDERS = {
    "kcs": (
        (
            "window-1",
            "The trim-transfer pump crew needs its tank-to-tank circuit released before the hotel utilities team enters the block.",
            "ballast",
        ),
        (
            "window-2",
            "The accommodation wash-water distribution must be released for flushing before the tank-transfer crew enters the block.",
            "service_water",
        ),
    ),
    "napa": (
        (
            "window-1",
            "The utility distribution team has the first shift for the general-service wash connections; the trim trial is booked for the second shift.",
            "service_water",
        ),
        (
            "window-2",
            "A draft and trim test is the first commissioning milestone. The general-service wash connections are booked for a later shift.",
            "ballast",
        ),
    ),
}


@dataclass
class Source:
    name: str
    scene: object


def load_fixture(name, root=ROOT):
    if name == "napa":
        return Source(name, NAPAWeb(root))
    if name != "kcs":
        raise ValueError("Unknown source hull.")
    for path, digest in KCS_INPUTS.items():
        with (root / path).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Hull work package hash mismatch: " + path)
    scene = KCSSection(root)
    scene.input_hashes = KCS_INPUTS.copy()
    return Source(name, scene)


def task_for(name, order):
    return next(text for key, text, _ in WORK_ORDERS[name] if key == order)


def fetch_hull(name, root=ROOT):
    from hashlib import sha256
    from io import BytesIO
    import json
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen
    from zipfile import ZipFile
    from naval_hull import SOURCE_URL

    folder = root / "data" / "ship-kcs"
    if name == "kcs":
        target, expected, url = folder / "KCS_hull_SVA.igs", SVA_SHA256, SOURCE_URL
    elif name == "napa":
        meta = json.loads((root / "naval_data" / "NAPA-OHCM.source.json").read_bytes())
        target, expected, url = (
            folder / "NAPA-OHCM_MID-SHIP-V286.zip",
            meta["sha256"],
            meta["download"],
        )
    else:
        raise ValueError("Unknown source hull.")
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == expected:
        return {"file": str(target), "sha256": expected}
    with urlopen(url, timeout=60) as stream:
        data = stream.read()
    if name == "kcs":
        with ZipFile(BytesIO(data)) as archive:
            data = next(
                (
                    archive.read(f)
                    for f in archive.namelist()
                    if Path(f).name.lower() == target.name.lower()
                ),
                b"",
            )
    if sha256(data).hexdigest() != expected:
        raise ValueError("Publisher geometry differs from the pinned source.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(data)
    pending = Path(temp.name)
    try:
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return {"file": str(target), "sha256": expected}
