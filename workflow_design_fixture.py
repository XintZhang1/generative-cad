"""Paired civilian outfitting briefs for one shared, native-geometry proposal pool."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from naval_acceptance import metal_at
from naval_build import crossing
from local_topology import MM_PER_M
from workflow_corpus import penetration_context
from workflow_native_eval import (
    FINISH,
    NAPAWeb,
    ROOT,
    _frozen_public_kcs,
    interventions_for,
)


# Both systems are physically available in the same work package. The work orders
# and their required services are fixed independently of any generated action.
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


def _packet_action(packet):
    if not isinstance(packet, dict) or packet.get("ended") is not True:
        raise ValueError("The decoder did not observe END.")
    tokens = packet.get("tokens")
    if (
        not isinstance(tokens, list)
        or not tokens
        or not all(isinstance(t, str) for t in tokens)
    ):
        raise ValueError("Malformed decoder action.")
    return tuple(tokens)


class DesignFixture:
    def __init__(self, name, scene):
        self.name = name
        self.scene = scene
        self.routes = scene.inspect(scene.station)
        self.roles = {r["ref"]: r["role"] for r in self.routes}
        self._verified = {}

    def context(self, route=None, history=()):
        if route is not None and route not in self.roles.values():
            raise ValueError("Requested focus is not an observed service.")
        context = penetration_context(
            routes=self.routes,
            hosts=[dict(role=self.scene.host_role, ref=self.scene.host)],
            requested_route=route if route is not None else "",
            requested_host=self.scene.host_role,
            history=history,
            allowance=self.scene.allowance_symbol,
        )
        if route is None:
            context.remove("ROUTE.")
        return context

    def briefs(self):
        return [
            dict(
                id=key,
                task={
                    "work_package": "Release one of the two pipe passages at the transverse member first. Both services will eventually be required.",
                    "shift_instruction": text,
                },
            )
            for key, text, _ in WORK_ORDERS[self.name]
        ]

    def preferred(self, brief_id, verification):
        priorities = {key: role for key, _, role in WORK_ORDERS[self.name]}
        role = priorities[brief_id]
        return (
            verification["status"] == "pass"
            and verification["witness"].get("service") == role
        )

    def verify(self, packet):
        """Certify a first crossing-location action. The action has not yet drilled a hole."""
        try:
            action = _packet_action(packet)
        except ValueError as err:
            return self._result("fail", "crossing location", str(err))
        return self._cached("crossing location", (action,))

    def verify_sequence(self, packets):
        """Certify only the supplied complete program, including its own FINISH packet."""
        try:
            steps = tuple(_packet_action(p) for p in packets)
        except ValueError as err:
            return self._result("fail", "complete passage", str(err))
        return self.replay_complete_program(steps)

    def replay_complete_program(self, actions):
        """Geometry replay for a complete program after the caller checks its source's transport."""
        if not isinstance(actions, (list, tuple)) or any(
            not isinstance(action, (list, tuple))
            or not action
            or not all(isinstance(token, str) for token in action)
            for action in actions
        ):
            return self._result(
                "fail", "complete passage", "Malformed symbolic program."
            )
        steps = tuple(tuple(action) for action in actions)
        if not steps or steps[-1] != tuple(FINISH) or tuple(FINISH) in steps[:-1]:
            return self._result(
                "fail", "complete passage", "Expected exactly one final OP.FINISH."
            )
        return self._cached("complete passage", steps[:-1])

    def _result(self, status, scope, reason, role=None, checks=None):
        witness = dict(scope=scope, finding=reason)
        if role is not None:
            witness.update(
                service=role,
                host=self.scene.host,
                service_ref=self.scene.route_symbols[role][0],
            )
        if checks is not None:
            witness["replay"] = checks
        # Within this two-route fixture, validity under independent OD and host edits
        # and the through/untouched-other check define a passage's physical effect.
        effect = f"{self.name}/{scope}/{role}" if status == "pass" else None
        return dict(status=status, effect_key=effect, witness=witness)

    def _cached(self, scope, steps):
        key = scope, steps
        if key not in self._verified:
            self._verified[key] = self._replay(scope, steps)
        return deepcopy(self._verified[key])

    def _replay(self, scope, steps):
        locating = [a for a in steps if a[0] == "OP.locate_crossing"]
        if scope == "crossing location" and not locating:
            return self._result(
                "unverified",
                scope,
                "This checkpoint measures crossing-location proposals.",
            )
        if len(locating) != 1 or len(locating[0]) != 3:
            return self._result(
                "fail", scope, "Expected a single crossing on one member."
            )
        ref, host = locating[0][1:]
        role = self.roles.get(ref)
        if role is None or host != self.scene.host:
            return self._result(
                "fail", scope, "The route or member reference does not bind."
            )
        checks = {}
        try:
            for edit, station, bindings in interventions_for(self.scene, role):
                solid, complete = self.scene.construct(steps, station, bindings)
                if scope == "crossing location":
                    _, point = crossing(self.scene.lines[role], station)
                    checks[edit] = {
                        "metal_at_crossing": bool(
                            metal_at(solid, [x * MM_PER_M for x in point])
                        )
                    }
                else:
                    checks[edit] = {"complete": bool(complete)}
                    if complete:
                        measure = self.scene.measure(solid, role, station, bindings)
                        checks[edit].update(measure["checks"])
        except (ValueError, RuntimeError, IndexError, KeyError) as err:
            return self._result("fail", scope, str(err), role, checks)
        passed = all(all(measurements.values()) for measurements in checks.values())
        return self._result(
            "pass" if passed else "fail",
            scope,
            "OCCT replay on original and edited bindings.",
            role,
            checks,
        )


@lru_cache(maxsize=2)
def load_fixture(name, root=ROOT):
    root = Path(root).resolve()
    if name == "kcs":
        scene, _ = _frozen_public_kcs(root)
    elif name == "napa":
        scene = NAPAWeb(root)
    else:
        raise ValueError(f"Unsupported fixture {name}")
    return DesignFixture(name, scene)
