import unittest

from cad_ref_compiler import ReferenceCompiler
from workflow_corpus import penetration_context


def passage(history=(), allowance="S4"):
    return penetration_context(
        routes=[
            dict(role="a", ref="S0", od="S2", crosses=["S5", "S6"]),
            dict(role="b", ref="S1", od="S3", crosses=["S6"]),
        ],
        hosts=[dict(role="plate", ref="S5"), dict(role="web", ref="S6")],
        requested_route="a",
        requested_host="plate",
        history=history,
        allowance=allowance,
    )


def check(compiler, *action):
    return compiler.check({"tokens": list(action), "ended": True})


class ReferenceTests(unittest.TestCase):
    def test_committed_crossing_and_keyword_mask(self):
        compiler = ReferenceCompiler(passage([["OP.locate_crossing", "S1", "S6"]]))
        self.assertEqual(compiler.allowed(["OP.locate_crossing"]), {"S0", "S1"})
        self.assertEqual(compiler.allowed(["OP.inspect_route", "S1"]), {"S5", "S6"})
        self.assertEqual(compiler.allowed(["OP.locate_crossing", "S1"]), {"S6"})
        self.assertEqual(compiler.allowed(["OP.cut_passage"]), {"S6"})
        self.assertEqual(compiler.allowed(["OP.cut_passage", "S6"]), {"S1"})
        self.assertEqual(
            check(compiler, "OP.cut_passage", "S6", "S0")["code"], "COMMITTED_CROSSING"
        )
        self.assertEqual(
            check(compiler, "OP.locate_crossing", "S1", "S5")["code"], "CROSSING"
        )
        self.assertEqual(
            check(compiler, "OP.locate_crossing", "S5", "S1")["code"], "OPERAND_TYPE"
        )
        self.assertEqual(
            check(compiler, "OP.locate_crossing", "S123", "S1")["code"],
            "UNBOUND_SYMBOL",
        )
        self.assertEqual(compiler.allowed(["OP.derive_bore"]), {"REL.sum"})
        finished = ReferenceCompiler(
            passage([["OP.locate_crossing", "S1", "S6"], ["OP.FINISH"]])
        )
        self.assertEqual(finished.allowed(["OP.cut_passage"]), {"S5", "S6"})
        self.assertEqual(
            compiler.allowed(["OP.derive_bore", "REL.sum"]), {"S2", "S3", "S4"}
        )

    def test_conditional_dimension_dependency_and_commutation(self):
        compiler = ReferenceCompiler(
            passage([["OP.locate_crossing", "S1", "S6"]]), bore_rule=True
        )
        for args in (["S3", "S4"], ["S4", "S3"]):
            self.assertEqual(
                check(compiler, "OP.derive_bore", "REL.sum", *args)["status"], "ok"
            )
        self.assertEqual(
            check(compiler, "OP.derive_bore", "REL.sum", "S2", "S4")["code"],
            "BORE_DEPENDENCY",
        )
        self.assertEqual(
            ReferenceCompiler(passage(allowance=None), bore_rule=True).allowed(
                ["OP.derive_bore", "REL.sum"]
            ),
            set(),
        )
        self.assertEqual(
            ReferenceCompiler(passage(), bore_rule=True).allowed(
                ["OP.derive_bore", "REL.sum", "S4"]
            ),
            {"S2", "S3"},
        )

    def test_missing_information_abstains(self):
        for ctx in (
            ["TASK", "passage", "KERNEL", "STATE.UNOBSERVED", "HISTORY"],
            passage()[:-2] + ["HISTORY"],
            ["TASK", "passage", "KERNEL", "ROUTE", "ROLE.a", "S0", "HISTORY"],
        ):
            compiler = ReferenceCompiler(ctx)
            self.assertIsNone(compiler.allowed(["OP.locate_crossing"]))
            self.assertEqual(
                check(compiler, "OP.locate_crossing", "S0", "S18")["status"], "unknown"
            )
        compiler = ReferenceCompiler(passage(), complete=False)
        self.assertIsNone(compiler.allowed(["OP.locate_crossing", "S0"]))
        self.assertEqual(
            check(compiler, "OP.locate_crossing", "REL.sum", "S0")["code"],
            "REFERENCE_SYNTAX",
        )
        self.assertEqual(
            compiler.check({"tokens": ["OP.FINISH"], "ended": False})["code"],
            "UNTERMINATED",
        )
        self.assertEqual(check(compiler, "OP.other", "S0")["status"], "unknown")

    def test_well_typed_policy_alternatives_survive(self):
        bank = "REGION.outlet S0 REGION.inlet S1 REGION.seat S2 REGION.support S3 REGION.fastener S4 REGION.partner S5 REGION.adjacent S6 PAIR.contact S2 S5".split()
        for brief in ("LOAD.inlet", "LOAD.outlet"):
            c = ReferenceCompiler(
                ["TASK", "prepare_analysis_regions", brief, "KERNEL", *bank, "HISTORY"]
            )
            self.assertTrue({"S0", "S1"} <= c.allowed(["OP.name_load_region"]))
            self.assertEqual(
                check(c, "OP.bind_contact", "CONTACT.bonded", "S2", "S2")["code"],
                "DISTINCT_REFERENCES",
            )
        mount = "COMP.shoe S0 COMP.mount S1 DATUM.seat S2 DATUM.key S3 DATUM.travel S4 DATUM.normal S5 DATUM.neighbour_axis S6 FIT.clearance INTERFACE.keyed_linear_guide DOF.FREE".split()
        c = ReferenceCompiler(["TASK", "mount_carriage", "KERNEL", *mount, "HISTORY"])
        self.assertEqual(c.allowed(["OP.align_guide", "S0"]), {"S1"})
        self.assertTrue({"S3", "S4", "S6"} <= c.allowed(["OP.align_guide", "S0", "S1"]))
        self.assertEqual(c.allowed(["OP.mate_plane", "S0"]), {"S2"})
