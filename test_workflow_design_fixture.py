import unittest

from workflow_design_fixture import DesignFixture, load_fixture
from workflow_direct_pool_control import SIGNATURES
from workflow_native_eval import FINISH, ROOT, committed


def packets(actions):
    return [dict(tokens=list(a), ended=True) for a in actions]


class DesignWindowTests(unittest.TestCase):
    def test_neutral_context_and_incomplete_packet_gate(self):
        class Observation:
            station, host, host_role, allowance_symbol = 10, "S5", "frame", "S8"

            def inspect(self, station):
                return [
                    dict(role="service_water", ref="S1", od="S4", crosses=["S5"]),
                    dict(role="ballast", ref="S3", od="S7", crosses=["S5"]),
                ]

        fixture = DesignFixture("napa", Observation())
        neutral = fixture.context()
        for name in fixture.roles.values():
            focus = fixture.context(name)
            self.assertEqual([t for t in focus if t != "ROUTE." + name], neutral)
        self.assertEqual(neutral[-1], "HISTORY")
        for malformed in (None, "OP.FINISH", ["OP.FINISH"], [["OP.FINISH", {}]], []):
            self.assertEqual(
                fixture.replay_complete_program(malformed)["status"], "fail"
            )
        with self.assertRaises(ValueError):
            fixture.context("unknown")
        for steps in (
            [],
            [dict(tokens=FINISH, ended=False)],
            packets([FINISH, FINISH]),
        ):
            self.assertEqual(fixture.verify_sequence(steps)["status"], "fail")
        self.assertEqual(
            fixture.verify(dict(tokens=FINISH, ended=True))["status"], "unverified"
        )

    @unittest.skipUnless(
        (ROOT / "data/ship-kcs/KCS_hull_SVA.igs").is_file(),
        "public KCS fixture required",
    )
    def test_two_single_holes_survive_edits_and_reverse_priority(self):
        fixture = load_fixture("kcs")
        plans = {}
        for role in fixture.roles.values():
            steps = committed(fixture.scene, role, 3)
            plan = packets([*steps, FINISH])
            self.assertEqual(set(SIGNATURES), {p["tokens"][0] for p in plan})
            self.assertTrue(
                all(
                    len(p["tokens"]) - 1 == len(SIGNATURES[p["tokens"][0]]["operands"])
                    for p in plan
                )
            )
            result = fixture.verify_sequence(plan)
            self.assertEqual(
                result, fixture.replay_complete_program([p["tokens"] for p in plan])
            )
            self.assertEqual(result["status"], "pass", result)
            self.assertEqual(len(result["witness"]["replay"]), 5)
            self.assertTrue(
                all(
                    v["other_route_still_solid"]
                    for v in result["witness"]["replay"].values()
                )
            )
            self.assertEqual(fixture.verify(plan[0])["status"], "pass")
            self.assertEqual(fixture.verify_sequence(plan[:-1])["status"], "fail")
            self.assertEqual(
                fixture.verify_sequence([*plan[:-1], dict(tokens=FINISH, ended=False)])[
                    "status"
                ],
                "fail",
            )
            plans[role] = result
        self.assertNotEqual(
            plans["service_water"]["effect_key"], plans["ballast"]["effect_key"]
        )
        chosen = [
            [r for r, result in plans.items() if fixture.preferred(brief["id"], result)]
            for brief in fixture.briefs()
        ]
        self.assertEqual(chosen, [["ballast"], ["service_water"]])
        steps = committed(fixture.scene, "ballast", 3)
        loc, expr, cut = steps
        equivalent = packets([[*expr[:2], expr[3], expr[2]], loc, cut, FINISH])
        self.assertEqual(
            fixture.verify_sequence(equivalent)["effect_key"],
            plans["ballast"]["effect_key"],
        )
        wrong_od = fixture.scene.route_symbols["service_water"][1]
        damaged = packets([loc, [*expr[:2], wrong_od, expr[3]], cut, FINISH])
        self.assertEqual(fixture.verify_sequence(damaged)["status"], "fail")


if __name__ == "__main__":
    unittest.main()
