"""Transactional next-action execution and speculative branches for the civil passage fixtures."""

from dataclasses import dataclass
from math import isfinite
from threading import RLock
from uuid import uuid4

from cad_ref_compiler import ReferenceCompiler
from native_faults import BackendFault
from local_topology import LIMIT_M, MM_PER_M, bounds_mm
from naval_acceptance import metal_at
from naval_build import crossing
from passage_tokens import penetration_context


FINISH = ("OP.FINISH",)
_NATIVE_LOCK = RLock()


class CompileFailure(ValueError):
    def __init__(self, diagnostic, *, rewind=None):
        super().__init__(diagnostic["code"])
        self.diagnostic = diagnostic
        self.rewind = rewind


def reject(code, feedback=(), *, detail="", rewind=None):
    raise CompileFailure(
        dict(status="reject", code=code, feedback=list(feedback), detail=detail),
        rewind=rewind,
    )


@dataclass(frozen=True)
class View:
    revision: str
    station: float
    diameters: tuple


@dataclass(frozen=True)
class Node:
    view: View
    steps: tuple
    material: tuple
    faces: int
    cylinders: int
    volume_mm3: float
    passed_edits: tuple = ()

    @property
    def finished(self):
        return bool(self.steps and self.steps[-1] == FINISH)


class NativePassage:
    """Only executed prefixes enter a Node. Solids from speculative runs stay local."""

    def __init__(self, fixture):
        self.scene = fixture.scene
        self.name = fixture.name
        # Serialize entry into a shared native fixture, including its lazy plate cache.
        self.native_lock = _NATIVE_LOCK

    def _node(self, view, steps, solid, checks=()):
        if not solid.isValid():
            raise BackendFault("geometry", "invalid_brep", "Passage replay returned an invalid solid.")
        bounds_mm(solid.wrapped)
        material = []
        for role, (ref, _) in self.scene.route_symbols.items():
            _, point = crossing(self.scene.lines[role], view.station)
            material.append((ref, bool(metal_at(solid, [v * MM_PER_M for v in point]))))
        faces = solid.Faces()
        return Node(
            view,
            steps,
            tuple(material),
            len(faces),
            sum(f.geomType() == "CYLINDER" for f in faces),
            solid.Volume(),
            tuple(checks),
        )

    def root(self, view):
        with self.native_lock:
            return self._node(view, (), self.scene.plate(view.station))

    def context(self, node, role=None):
        if role is not None and role not in self.scene.route_symbols:
            raise ValueError("Focus must name a currently bound service")
        material = dict(node.material)
        routes = [
            dict(
                role=k,
                ref=ref,
                od=od,
                crosses=[self.scene.host] if material[ref] else [],
            )
            for k, (ref, od) in self.scene.route_symbols.items()
        ]
        tokens = penetration_context(
            routes=routes,
            hosts=[dict(role=self.scene.host_role, ref=self.scene.host)],
            requested_route=role or "",
            requested_host=self.scene.host_role,
            allowance=self.scene.allowance_symbol,
            history=node.steps,
        )
        if role is None:
            tokens.remove("ROUTE.")
        return tokens

    def _check_edits(self, steps, view, role):
        # Apply independent perturbations relative to the current revision, including user edits.
        scene = self.scene
        base = dict(view.diameters)
        dims = scene.dimensions(view.station, base)
        other = next(r for r in scene.route_symbols if r != role)
        enlarged = {r: dims[scene.route_symbols[r][1]] * 1.1 for r in (role, other)}
        conditions = [
            ("current", view.station, base),
            ("selected_od", view.station, {**base, role: enlarged[role]}),
            ("other_od", view.station, {**base, other: enlarged[other]}),
            ("shift_host", view.station + 0.16, base),
        ]
        passed = []
        for name, at, bindings in conditions:
            solid, cut = scene.construct(steps, at, bindings)
            if not cut:
                reject("KERNEL_UNFINISHED_PASSAGE", ["OP.cut_passage"])
            measurement = scene.measure(solid, role, at, bindings)
            if not measurement["passed"]:
                failed = [k for k, v in measurement["checks"].items() if not v]
                index = next(
                    (i for i, step in enumerate(steps) if step[0] == "OP.derive_bore"),
                    None,
                )
                reject(
                    "KERNEL_EDIT_CHECK_FAILED",
                    [
                        "OP.derive_bore",
                        "REL.sum",
                        scene.route_symbols[role][1],
                        scene.allowance_symbol,
                    ],
                    detail=name + "/" + ",".join(failed),
                    rewind=index,
                )
            passed.append(name)
        return passed

    def step(self, node, packet):
        if node.finished:
            reject("COMPILER_STAGE_CLOSED")
        if not isinstance(packet, dict) or packet.get("ended") is not True:
            reject("COMPILER_MISSING_END")
        tokens = packet.get("tokens")
        if (
            not isinstance(tokens, list)
            or not tokens
            or not all(isinstance(t, str) and t for t in tokens)
        ):
            reject("COMPILER_MALFORMED_ACTION")
        check = ReferenceCompiler(self.context(node)).check(packet)
        if check["status"] == "reject":
            raise CompileFailure(check)
        action = tuple(tokens)
        history = node.steps + (action,)
        if action == FINISH:
            if not node.passed_edits:
                reject("KERNEL_UNFINISHED_PASSAGE", ["STATE.PARTIAL"])
            return Node(
                node.view,
                history,
                node.material,
                node.faces,
                node.cylinders,
                node.volume_mm3,
                node.passed_edits,
            )
        if action[0] not in {"OP.locate_crossing", "OP.derive_bore", "OP.cut_passage"}:
            reject(
                "COMPILER_UNSUPPORTED_EXECUTION", ["STATE.PARTIAL"], detail=action[0]
            )
        with self.native_lock:
            try:
                shape, cut = self.scene.construct(
                    history, node.view.station, dict(node.view.diameters)
                )
                checks = ()
                if cut:
                    selected = next(
                        s[1] for s in history if s[0] == "OP.locate_crossing"
                    )
                    role = next(
                        r
                        for r, (ref, _) in self.scene.route_symbols.items()
                        if ref == selected
                    )
                    checks = self._check_edits(history, node.view, role)
                return self._node(node.view, history, shape, checks)
            except (CompileFailure, BackendFault):
                raise
            except (ValueError, IndexError, KeyError) as err:
                reject(
                    "KERNEL_ACTION_PRECONDITION",
                    ["STATE.PARTIAL", *action],
                    detail=str(err),
                )


class PassageSession:
    """One document. A precomputed edge is usable only at its exact parent and geometric revision."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.lock = RLock()
        self.current = kernel.root(View(uuid4().hex, kernel.scene.station, ()))
        self.nodes = {(): self.current}
        self.cache_hits = 0

    def prepare(self, parent, packet):
        # On cache hits, callers still must have supplied a complete, well-formed model/user action.
        action = packet.get("tokens") if isinstance(packet, dict) else None
        if (
            not isinstance(action, list)
            or not action
            or not all(isinstance(t, str) for t in action)
            or packet.get("ended") is not True
        ):
            reject("COMPILER_MALFORMED_OR_UNFINISHED")
        path = parent.steps + (tuple(action),)
        with self.lock:
            if (
                parent.view != self.current.view
                or self.nodes.get(parent.steps) is not parent
            ):
                reject("CACHE_STALE_PARENT")
            if path in self.nodes:
                self.cache_hits += 1
                return self.nodes[path]
        child = self.kernel.step(parent, packet)
        with self.lock:
            if parent.view != self.current.view:
                reject("CACHE_REVISION_CHANGED_DURING_EXECUTION")
            return self.nodes.setdefault(path, child)

    def choose(self, child):
        with self.lock:
            if (
                child.view != self.current.view
                or child.steps[:-1] != self.current.steps
                or self.nodes.get(child.steps) is not child
                or not child.steps
            ):
                reject("CACHE_SELECTION_STALE")
            self.current = child
            return child

    def apply_user_action(self, tokens):
        """An explicitly submitted CAD command goes through the same native transaction."""
        with self.lock:
            parent = self.current
        child = self.prepare(parent, {"tokens": tokens, "ended": True})
        return self.choose(child)

    def revise_action(self, step_index, tokens):
        """Replace a confirmed command and reopen the document immediately after it."""
        with self.lock:
            old = self.current
        if type(step_index) is not int or not 0 <= step_index < len(old.steps):
            raise ValueError("The revision must identify a committed zero-based step")
        if (
            not isinstance(tokens, list)
            or not tokens
            or not all(isinstance(t, str) and t for t in tokens)
        ):
            reject("COMPILER_MALFORMED_ACTION")
        steps = old.steps[:step_index] + (tuple(tokens),)
        view = View(uuid4().hex, old.view.station, old.view.diameters)
        return self._rebuild(old, view, steps)

    def edit(self, *, station=None, diameters=None):
        """Recompile the selected prefix before atomically publishing the edited document."""
        with self.lock:
            old = self.current
        at = old.view.station if station is None else station
        if type(at) not in (int, float) or not isfinite(at) or abs(at) > LIMIT_M:
            raise ValueError("Station must be finite and within the modelling envelope")
        bindings = dict(old.view.diameters)
        bindings.update(diameters or {})
        if any(
            k not in self.kernel.scene.route_symbols
            or type(v) not in (int, float)
            or not isfinite(v)
            or v <= 0
            for k, v in bindings.items()
        ):
            raise ValueError(
                "Diameter edits must bind positive finite lengths to existing services"
            )
        view = View(uuid4().hex, at, tuple(sorted(bindings.items())))
        return self._rebuild(old, view, old.steps)

    def _rebuild(self, old, view, steps):
        current = self.kernel.root(view)
        rebuilt = {(): current}
        for step in steps:
            current = self.kernel.step(current, {"tokens": list(step), "ended": True})
            rebuilt[current.steps] = current
        with self.lock:
            if self.current is not old:
                reject("CACHE_EDIT_CONFLICT")
            self.nodes, self.current = rebuilt, current
        return current
