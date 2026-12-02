from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import cadquery as cq

from deepseek_api import FAMILY, MODEL
from naval_build import compile_block
from naval_program import validate_program
from naval_project import check_drawing, main


ROOT = Path(__file__).resolve().parent
PROGRAM = ROOT / "examples/kcs_shoulder_run/program.json"
DRAWING = ROOT / "examples/kcs_shoulder.json"
ARCHIVE = ROOT / "data/ship-kcs/KCS-Hull.zip"


def scaled_station():
    drawing = json.loads(DRAWING.read_bytes())
    program = json.loads(PROGRAM.read_bytes())
    b = drawing["bindings"]
    b["half_location"] = b["station_alpha"] / 2
    b["scale_factor"] = 2
    drawing["quantities"] = dict.fromkeys(b, "length")
    drawing["quantities"]["scale_factor"] = "scalar"
    program["relations"]["frame_location"] = [
        "product",
        "scale_factor",
        "half_location",
    ]
    program["stages"][0]["ops"][0]["args"]["x"] = "$frame_location"
    return drawing, program


class RectangularHull:
    shape = cq.Solid.makeBox(240000, 30000, 20000, (0, -15000, 0)).Shells()[0]

    def section_at(self, x):
        return cq.Workplane("YZ", origin=(x * 1000, 0, 10000)).rect(30000, 20000).val()

    def waterplane_in_block(self, z, limits):
        a, b = limits
        return (
            cq.Workplane("XY", origin=((a + b) * 500, 0, z * 1000))
            .rect((b - a) * 1000, 30000)
            .val()
        )


class NavalProjectTests(unittest.TestCase):
    def test_scalar_product_reaches_drawing_check_and_native_frame(self):
        drawing, program = scaled_station()
        b, types = drawing["bindings"], drawing["quantities"]
        validate_program(program, b, quantities=types)
        hull = RectangularHull()
        ga = {**program, "stages": program["stages"][:1]}
        checked = check_drawing(ga, b, hull, {}, quantities=types)
        self.assertTrue(checked["passed"])
        first_frame = {
            **program,
            "stages": [
                {**stage, "ops": stage["ops"][:1]} for stage in program["stages"][:2]
            ],
        }
        _, members, _, _, _ = compile_block(hull, first_frame, b, quantities=types)
        self.assertEqual(len(members), 1)
        self.assertEqual(members[0]["station_m"], b["station_alpha"])
        self.assertTrue(members[0]["shape"].isValid())
        self.assertAlmostEqual(
            members[0]["shape"].Center().x / 1000, b["station_alpha"], delta=0.1
        )

    @unittest.skipUnless(
        ARCHIVE.is_file(),
        "Install the public KCS-Hull.zip to replay the original IGES.",
    )
    def test_real_zip_and_native_iges_resume_the_same_program(self):
        drawing, program = scaled_station()
        stages = {s["id"]: s for s in program["stages"]}
        calls = []

        def provider(method, endpoint, **kwargs):
            if endpoint == "/models":
                return {"data": [{"id": MODEL, "name": FAMILY}]}
            payload = json.loads(kwargs["json"]["messages"][1]["content"])
            stage = payload["requested_stage"]
            calls.append(stage)
            content = json.dumps(
                {
                    "relations": program["relations"] if stage == "GA" else {},
                    "stage": stages[stage],
                }
            )
            return {
                "model": MODEL,
                "id": "test-reply-" + stage,
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            }

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(ARCHIVE) as pack:
                (member,) = [
                    n for n in pack.namelist() if n.lower().endswith((".igs", ".iges"))
                ]
                native = root / Path(member).name
                native.write_bytes(pack.read(member))
            design = root / "drawing.json"
            design.write_text(json.dumps(drawing), encoding="utf8")
            zipped, loose = root / "zip-run", root / "native-run"

            def offline(*args, **kwargs):
                self.fail("Unexpected provider call on replay")

            with redirect_stdout(StringIO()):
                self.assertEqual(
                    main(
                        [str(ARCHIVE), "--out", str(zipped)],
                        drawing=design,
                        transport=provider,
                    ),
                    0,
                )
                report = json.loads((zipped / "result.json").read_bytes())
                run = Path(report["directory"])
                self.assertEqual(
                    main(
                        [str(native), "--out", str(loose), "--resume", str(run)],
                        drawing=design,
                        transport=offline,
                    ),
                    0,
                )
            inputs = json.loads((run / "local_input.json").read_bytes())
            second = json.loads((loose / "result.json").read_bytes())
            self.assertEqual(calls, list(stages))
            self.assertEqual(
                inputs["topology"]["sha256"], sha256(native.read_bytes()).hexdigest()
            )
            self.assertEqual(
                inputs["source_archive"],
                {
                    "file": ARCHIVE.name,
                    "member": member,
                    "sha256": sha256(ARCHIVE.read_bytes()).hexdigest(),
                },
            )
            self.assertEqual(report["topology_sha256"], second["topology_sha256"])
            self.assertEqual(
                report["program_content_sha256"], second["program_content_sha256"]
            )


if __name__ == "__main__":
    unittest.main()
