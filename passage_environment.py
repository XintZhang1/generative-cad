"""Civilian hull outfitting work orders backed by the existing OCCT passage executor."""

from dataclasses import dataclass
from cad_kernel_loop import FINISH, NativePassage, PassageSession
from cad_ref_compiler import SCHEMAS
from design_context import model_context
from history import DesignError
from passage_sources import load_fixture


# Service functions are properties of the work package and independent of shift priority.
SERVICE_FUNCTIONS = {
    "ballast": "Adjust vessel draft and trim by transferring water between tanks.",
    "service_water": "Distribute utility water to accommodation and wash connections.",
}


@dataclass
class PassageState:
    node: object
    task: str


class PassageEnvironment:
    def __init__(self, name, task):
        self.fixture = load_fixture(name)
        self.kernel = NativePassage(self.fixture)
        self.session = PassageSession(self.kernel)
        self.initial = PassageState(self.session.current, task)

    def operations(self):
        return {
            op: {
                "flat_token_signature": [
                    op,
                    *[
                        slot[0] if isinstance(slot, tuple) else "<" + slot + ">"
                        for slot in SCHEMAS["passage"][op]
                    ],
                ],
                "requires": req,
            }
            for op, req in {
                "OP.locate_crossing": "A material crossing between the route and host.",
                "OP.derive_bore": "A located crossing. Slots are REL.sum, selected outer diameter symbol, allowance symbol.",
                "OP.cut_passage": "A crossing and bore equation already present in committed history.",
            }.items()
        }

    def observe(self, state):
        node = state.node
        return {
            "dialect": "passage",
            "task": model_context(state.task),
            "work_package": "Release the first service requested by the work order, then close this stage.",
            "history": [list(s) for s in node.steps],
            "kernel": {
                "tokens": self.kernel.context(node),
                "material_at_route": dict(node.material),
                "faces": node.faces,
                "cylindrical_faces": node.cylinders,
                "passed_interventions": list(node.passed_edits),
            },
            "operations": self.operations(),
            "routes": {
                role: {
                    "ref": ref,
                    "outer_diameter": od,
                    "function": SERVICE_FUNCTIONS.get(role),
                }
                for role, (ref, od) in self.kernel.scene.route_symbols.items()
            },
            "host": self.kernel.scene.host,
            "source_geometry": self.kernel.scene.input_hashes,
            "allowance": self.kernel.scene.allowance_symbol,
            "design_relation": "The requested passage bore is the selected route's outer diameter plus diametral allowance.",
            "sketch_solver": {"status": "not_configured"},
            "cae": {"status": "not_configured"},
        }

    def apply(self, state, action):
        if action.get("kind") != "passage" or set(action) - {
            "kind",
            "tokens",
            "intent",
            "label",
            "reason",
        }:
            raise DesignError("Use a passage action with one tokens array.")
        if action.get("tokens") == list(FINISH):
            raise DesignError("Use the finish decision to request closure.")
        tokens = action.get("tokens")
        if (
            isinstance(tokens, list)
            and sum(isinstance(t, str) and t.startswith("OP.") for t in tokens) > 1
        ):
            raise DesignError(
                "One transaction has exactly one OP token. Submit only the first intended command and await its observation."
            )
        if (
            isinstance(tokens, list)
            and tokens
            and isinstance(tokens[0], str)
            and tokens[0] in self.operations()
        ):
            spec = self.operations()[tokens[0]]["flat_token_signature"]
            if len(tokens) != len(spec) or any(not isinstance(t, str) for t in tokens):
                from cad_kernel_loop import reject

                reject(
                    "TOKEN_SIGNATURE",
                    spec,
                    detail="Send one flat array of individual strings matching this signature.",
                )
        if isinstance(tokens, list) and tokens[:1] == ["OP.locate_crossing"]:
            intent = action.get("intent")
            if (
                not isinstance(intent, dict)
                or len(tokens) < 2
                or intent.get("route") != tokens[1]
                or not isinstance(intent.get("basis"), str)
                or not intent["basis"].strip()
                or intent["basis"] not in state.task
            ):
                raise DesignError(
                    "For a crossing, supply intent with the selected route symbol and a verbatim basis from the urgent part of the current task."
                )
        child = self.session.prepare(
            state.node, {"tokens": action.get("tokens"), "ended": True}
        )
        return PassageState(child, state.task)

    def inspect(self, state, action):
        target = action.get("target")
        scene = self.kernel.scene
        if isinstance(target, str):
            if target in self.operations():
                return self.operations()[target]
            target = target.removeprefix("ROLE.")
            target = next(
                (
                    role
                    for role, (ref, _) in scene.route_symbols.items()
                    if ref == target
                ),
                target,
            )
        if not isinstance(target, str) or target not in scene.route_symbols:
            raise DesignError("Inspect an observed service role.")
        ref, od = scene.route_symbols[target]
        return {
            "role": target,
            "reference": ref,
            "outer_diameter": od,
            "material_at_crossing": dict(state.node.material)[ref],
        }

    def finish(self, state):
        closed = self.session.prepare(
            state.node, {"tokens": list(FINISH), "ended": True}
        )
        return {
            "passed_interventions": list(closed.passed_edits),
            "material_at_route": dict(closed.material),
            "volume_m3": closed.volume_mm3 / 1e9,
        }

    def commit(self, state):
        self.session.choose(state.node)

    def discard(self, state):
        with self.session.lock:
            self.session.nodes = {state.node.steps: state.node}

    def edit(self, state, changes):
        if (
            not isinstance(changes, dict)
            or not changes
            or set(changes) - {"context", "station", "diameters"}
        ):
            raise DesignError("Edit context, station or route diameters.")
        task = changes.get("context", state.task)
        if not isinstance(task, str):
            raise DesignError("Context must be text.")
        dims = {k: v for k, v in changes.items() if k != "context"}
        node = self.session.edit(**dims) if dims else state.node
        return PassageState(node, task)
