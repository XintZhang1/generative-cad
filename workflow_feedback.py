"""Offline symbolic episode ledger, explicit teacher review and replay-gated preference export."""

import argparse
from contextlib import closing, contextmanager
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sqlite3
from tempfile import NamedTemporaryFile
import time

from workflow_corpus import analysis_family, mounting_family, passage_family


ROOT = Path(__file__).resolve().parent
GENERATORS = {
    "penetration": passage_family,
    "assembly": mounting_family,
    "cae_prep": analysis_family,
}
FORMAT = "workflow-feedback/2"
POLICY = "symbolic-synthetic/1"
PROJECT_POLICY = "symbolic-project/1"
PUBLIC_KCS = "public:kcs:forward-shoulder"
SYMBOLS = frozenset(f"S{i}" for i in range(9))
ADDITIONAL = {"REL.sum", "CONTACT.bonded", "CONTACT.sliding", "ROLE.clearance"}
ACTION_LENGTHS = {
    "OP.FINISH": 1,
    "OP.locate_crossing": 3,
    "OP.inspect_route": 3,
    "OP.derive_bore": 4,
    "OP.cut_passage": 3,
    "OP.needs_binding": 2,
    "OP.mate_plane": 4,
    "OP.align_guide": 4,
    "OP.lock_travel": 3,
    "OP.check_travel": 3,
    "OP.review_fit": 3,
    "OP.unlock_travel": 3,
    "OP.name_support_region": 2,
    "OP.name_load_region": 2,
    "OP.bind_contact": 4,
    "OP.inspect_gap": 3,
    "OP.solve_physics": 1,
}


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def identity(value):
    return sha256(canonical(value).encode("utf8")).hexdigest()


def complete_episode(ep):
    """Legacy ledgers did not record termination, even when their replay succeeded."""
    return ep.get("schema") == FORMAT and ep.get("ended") is True


def kernel_version():
    import OCP
    from kernel_tokens import contract_hash

    return {
        "ocp": OCP.__version__,
        "observation_schema_sha256": contract_hash(),
        "verifier_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


@lru_cache(maxsize=128)
def known_family(name):
    match = re.fullmatch(
        r"synthetic:(penetration|assembly|cae_prep):(train|val|test):([0-9]{1,6})", name
    )
    if not match:
        return []
    domain, split, _ = match.groups()
    return list(GENERATORS[domain](split, name, random.Random(name)))


def match_scenario(episode):
    for row in known_family(episode["family"]):
        if all(row[key] == episode[key] for key in ("split", "domain", "context")):
            return row
    return None


def check_action_tokens(action):
    return (
        isinstance(action, list)
        and 0 < len(action) <= 12
        and all(isinstance(t, str) for t in action)
        and action[0] in ACTION_LENGTHS
        and all(t in SYMBOLS | ADDITIONAL for t in action[1:])
    )


PROJECT_GRAMMAR = {
    "penetration": (
        r"passage ROUTE\.(ballast|service_water) HOST\.(divider|frame) INTENT\.(through|inspect)",
        r"(?:ROUTE ROLE\.(?:ballast|service_water) S[0-8] OUTER_DIAMETER S[0-8] (?:CROSSES S[0-8] ){0,2}END_ROUTE ){1,2}"
        r"(?:HOST ROLE\.(?:divider|frame) S[0-8] ){1,2}DIAMETRAL_ALLOWANCE (?:S[0-8]|UNBOUND)",
        {
            "locate_crossing",
            "inspect_route",
            "derive_bore",
            "cut_passage",
            "needs_binding",
            "FINISH",
        },
    ),
    "assembly": (
        r"mount_carriage MOTION\.(?:fixed|slide) AXIS\.travel",
        r"(?:(?:COMP\.(?:mount|shoe)|DATUM\.(?:seat|travel|normal|key|neighbour_axis)) S[0-8] ){7}"
        r"FIT\.(?:interference|clearance) INTERFACE\.keyed_linear_guide DOF\.(?:FREE|PLANAR|AXIAL|FIXED)",
        {
            "mate_plane",
            "align_guide",
            "lock_travel",
            "check_travel",
            "review_fit",
            "unlock_travel",
            "FINISH",
        },
    ),
    "cae_prep": (
        r"prepare_analysis_regions LOAD\.(?:inlet|outlet) CONTACT\.(?:bonded|sliding)",
        r"(?:REGION\.(?:support|seat|inlet|outlet|partner|fastener|adjacent) S[0-8] ){7}"
        r"PAIR\.(?:contact|gap_unresolved) S[0-8] S[0-8]",
        {
            "name_support_region",
            "name_load_region",
            "bind_contact",
            "inspect_gap",
            "solve_physics",
            "FINISH",
        },
    ),
}


def deployment_family(name):
    return (
        isinstance(name, str)
        and re.fullmatch(r"deployment:[A-Za-z0-9_-]{1,96}", name) is not None
    )


def project_action(action, domain):
    if not check_action_tokens(action) or len(action) != ACTION_LENGTHS[action[0]]:
        return False
    op = action[0]
    if op.removeprefix("OP.") not in PROJECT_GRAMMAR[domain][2]:
        return False
    if op == "OP.derive_bore":
        return action[1] == "REL.sum" and set(action[2:]) <= SYMBOLS
    if op == "OP.bind_contact":
        return (
            action[1] in ("CONTACT.bonded", "CONTACT.sliding")
            and set(action[2:]) <= SYMBOLS
        )
    if op == "OP.needs_binding":
        return action[1] == "ROLE.clearance"
    return set(action[1:]) <= SYMBOLS


def project_payload(ep):
    ctx, domain = ep["context"], ep["domain"]
    if (
        domain not in PROJECT_GRAMMAR
        or not isinstance(ctx, list)
        or not 4 <= len(ctx) <= 128
        or not all(
            isinstance(t, str) and len(t) <= 36 and re.fullmatch("[A-Za-z0-9_.]+", t)
            for t in ctx
        )
        or any(ctx.count(marker) != 1 for marker in ("TASK", "KERNEL", "HISTORY"))
        or ctx[0] != "TASK"
    ):
        raise ValueError("Unsupported project symbolic projection")
    k, h = ctx.index("KERNEL"), ctx.index("HISTORY")
    task, kernel, _ = PROJECT_GRAMMAR[domain]
    if not re.fullmatch(task, " ".join(ctx[1:k])) or not re.fullmatch(
        kernel, " ".join(ctx[k + 1 : h])
    ):
        raise ValueError("Unsupported project task or kernel projection")
    i = h + 1
    while i < len(ctx):
        if ctx[i] != "EVENT" or i + 1 >= len(ctx) or ctx[i + 1] not in ACTION_LENGTHS:
            raise ValueError("Unsupported project history event")
        stop = i + 1 + ACTION_LENGTHS[ctx[i + 1]]
        if not project_action(ctx[i + 1 : stop], domain):
            raise ValueError("Unsupported project history action")
        i = stop
    if not project_action(ep["candidate"], domain):
        raise ValueError("Unsupported project candidate")
    return {"visible": list(ctx), "candidate": list(ep["candidate"])}


def equivalent(a, b):
    if a[:2] == b[:2] == ["OP.derive_bore", "REL.sum"] and len(a) == len(b) == 4:
        return sorted(a[2:]) == sorted(b[2:])
    return a == b


def native_passage(row, action):
    """Replay a single passage dependency on an explicit synthetic OCCT calibration plate."""
    import cadquery as cq
    from math import pi

    c = row["context"]
    k = c[c.index("KERNEL") + 1 : c.index("HISTORY")]
    routes = {}
    for i, token in enumerate(k):
        if token == "ROUTE":
            routes[k[i + 1].removeprefix("ROLE.")] = (k[i + 2], k[i + 4])
    role = c[2].removeprefix("ROUTE.")
    host_role = "ROLE." + c[3].removeprefix("HOST.")
    host = next(
        k[i + 2] for i in range(len(k) - 2) if k[i : i + 2] == ["HOST", host_role]
    )
    clearance = k[k.index("DIAMETRAL_ALLOWANCE") + 1]
    centres = {"ballast": -16.0, "service_water": 16.0}
    actual = row["target"][0]
    if actual not in (
        "OP.locate_crossing",
        "OP.derive_bore",
        "OP.cut_passage",
    ) or action[:1] != [actual]:
        return None
    plate = cq.Workplane("XY").box(80, 50, 5).val()
    pipe = routes[role][0]
    if actual in ("OP.locate_crossing", "OP.cut_passage"):
        if len(action) != 3:
            return False
        pipe, chosen_host = (
            action[1:] if actual == "OP.locate_crossing" else action[2:0:-1]
        )
        if chosen_host != host:
            return False
    role_by_pipe = {ref: r for r, (ref, _) in routes.items()}
    if pipe not in role_by_pipe:
        return False
    for changed in (None, *routes):
        dims = {
            od: 8.0 + (2.0 if changed == r else 0.0) for r, (_, od) in routes.items()
        }
        dims[clearance] = 1.0
        req = dims[routes[role][1]] + dims[clearance]
        dia = req
        if actual == "OP.derive_bore":
            if (
                len(action) != 4
                or action[1] != "REL.sum"
                or not all(s in dims for s in action[2:])
            ):
                return False
            dia = sum(dims[s] for s in action[2:])
        center = centres[role_by_pipe[pipe]]
        bore = cq.Solid.makeCylinder(dia / 2, 12, cq.Vector(center, 0, -6))
        result = plate.cut(bore)
        correct_void = not result.isInside(cq.Vector(centres[role], 0, 0))
        other = next(r for r in routes if r != role)
        stock_preserved = result.isInside(cq.Vector(centres[other], 0, 0))
        removed = plate.Volume() - result.Volume()
        if not (
            result.isValid()
            and correct_void
            and stock_preserved
            and abs(removed - pi * req**2 * 5 / 4) < 1e-5
        ):
            return False
    return True


def assess(episode, action):
    row = match_scenario(episode)
    if row is None:
        return {"status": "unverified", "method": "no_project_oracle"}
    native = native_passage(row, action) if row["domain"] == "penetration" else None
    if native is not None:
        return {
            "status": "pass" if native else "fail",
            "method": "OCCT_calibration_plate_three_rebindings",
        }
    expected = row["target"]
    if equivalent(expected, action):
        return {"status": "pass", "method": "procedural_stage_contract"}
    if (
        not check_action_tokens(action)
        or len(action) != ACTION_LENGTHS[action[0]]
        or action == row.get("rejected")
        or action[:1] == expected[:1]
        or action == ["OP.FINISH"]
    ):
        return {"status": "fail", "method": "procedural_stage_contract"}
    return {"status": "unverified", "method": "alternate_action_not_excluded"}


class FeedbackStore:
    def __init__(self, path, *, project_verifiers=None):
        self.path = Path(path)
        # Trusted local application callables keyed by (deployment family, CAD domain).
        # A ledger record can never register or import executable verifier code.
        self.project_verifiers = dict(project_verifiers or {})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
              CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY, body TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, id TEXT NOT NULL REFERENCES episodes(id),
                kind TEXT NOT NULL, body TEXT NOT NULL, created REAL NOT NULL);
              CREATE INDEX IF NOT EXISTS episode_events ON events(id, kind, seq);
              CREATE TABLE IF NOT EXISTS leases (id TEXT PRIMARY KEY, expires REAL NOT NULL);
              CREATE TABLE IF NOT EXISTS train_admissions (family TEXT PRIMARY KEY);
            """)

    def verify(self, ep, action):
        if not complete_episode(ep):
            return {"status": "unverified", "method": "candidate_end_not_confirmed"}
        if ep["family"] == PUBLIC_KCS:
            from workflow_native_eval import verify_public_action

            if not project_action(action, "penetration"):
                return {"status": "unverified", "method": "unsupported_public_action"}
            try:
                return verify_public_action(ep, action)
            except (FileNotFoundError, ValueError):
                return {
                    "status": "unverified",
                    "method": "public_fixture_unavailable_or_changed",
                }
        verifier = self.project_verifiers.get((ep["family"], ep["domain"]))
        if (
            ep["split"] != "deployment"
            or not deployment_family(ep["family"])
            or verifier is None
        ):
            return assess(ep, action)
        try:
            project_payload(ep)
        except ValueError:
            return {"status": "unverified", "method": "unsupported_project_projection"}
        if not project_action(action, ep["domain"]):
            return {"status": "unverified", "method": "unsupported_project_action"}
        result = verifier(ep, action)
        if (
            not isinstance(result, dict)
            or result.get("status") not in ("pass", "fail", "unverified")
            or not isinstance(result.get("method"), str)
            or not result["method"]
            or not re.fullmatch("[0-9a-f]{64}", str(result.get("fixture_sha256", "")))
        ):
            raise ValueError(
                "Verifier must identify its local fixture, method and replay outcome"
            )
        return {
            **result,
            "episode_sha256": identity(ep),
            "action_sha256": identity(action),
        }

    def authorize_project(self, key, family, *, enabled=True):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            ep = self.episode(db, key)
            if ep["family"] != family or not (
                deployment_family(family)
                and ep["split"] == "deployment"
                or family == PUBLIC_KCS
                and ep["split"] == "test"
            ):
                raise ValueError(
                    "Consent must identify the recorded deployment family or public KCS holdout"
                )
            if enabled:
                if not complete_episode(ep):
                    raise ValueError(
                        "Project review requires a confirmed action boundary"
                    )
                project_payload(ep)
                if family == PUBLIC_KCS:
                    from workflow_native_eval import match_public_kcs

                    if match_public_kcs(ep) is None:
                        raise ValueError("Unknown public KCS prefix")
            self.event(
                db, key, "consent", {"policy": PROJECT_POLICY, "enabled": bool(enabled)}
            )

    def admit_training(self, family):
        if not deployment_family(family):
            raise ValueError(
                "Only an explicitly identified deployment family may enter training"
            )
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            splits = {
                r[0]
                for r in db.execute(
                    "SELECT DISTINCT json_extract(body,'$.split') FROM episodes WHERE json_extract(body,'$.family')=?",
                    (family,),
                )
            }
            if splits != {"deployment"}:
                raise ValueError(
                    "Training admission requires a recorded deployment family without frozen episodes"
                )
            db.execute("INSERT OR IGNORE INTO train_admissions VALUES(?)", (family,))

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    def record(
        self,
        row,
        candidate,
        model_version,
        kernel_version,
        *,
        origin="local_model",
        ended=None,
        share=False,
    ):
        """Record an observed END flag; omitted means unknown, including legacy imports.

        A manually composed, deliberately finished action may set origin='manual_action'
        and ended=True. Its origin remains distinct from a decoder observation.
        """
        if ended is not None and type(ended) is not bool:
            raise ValueError("ended must be a JSON boolean or null")
        if (
            row["split"] not in ("train", "val", "test", "deployment")
            or not isinstance(candidate, list)
            or not all(isinstance(t, str) for t in candidate)
        ):
            raise ValueError("Expected an assigned family split and token list")
        ep = {k: row[k] for k in ("split", "domain", "family", "context")}
        ep.update(
            schema=FORMAT,
            candidate=candidate,
            ended=ended,
            model_version=model_version,
            kernel_version=kernel_version,
            origin=origin,
        )
        key = identity(ep)
        trusted = match_scenario(ep)
        if share and (
            trusted is None or (ended is True and not check_action_tokens(candidate))
        ):
            raise ValueError(
                "External review accepts only registered synthetic contexts and allow-listed actions"
            )
        if ep["family"] == PUBLIC_KCS and (ep["domain"], ep["split"]) != (
            "penetration",
            "test",
        ):
            raise ValueError("Public KCS is permanently reserved for testing")
        outcome = self.verify(ep, candidate) if complete_episode(ep) else None
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if deployment_family(ep["family"]):
                if (
                    ep["split"] == "train"
                    or db.execute(
                        "SELECT 1 FROM episodes WHERE json_extract(body,'$.family')=? AND json_extract(body,'$.split')!=? LIMIT 1",
                        (ep["family"], ep["split"]),
                    ).fetchone()
                ):
                    raise ValueError(
                        "A deployment family cannot change split or bypass training admission"
                    )
            inserted = db.execute(
                "INSERT OR IGNORE INTO episodes VALUES(?,?)", (key, canonical(ep))
            ).rowcount
            if inserted and outcome is not None:
                self.event(db, key, "replay", {"action": candidate, **outcome})
            if share and complete_episode(ep) and not self.last(db, key, "consent"):
                self.event(db, key, "consent", {"policy": POLICY})
        return key

    @staticmethod
    def event(db, key, kind, value):
        db.execute(
            "INSERT INTO events(id,kind,body,created) VALUES(?,?,?,?)",
            (key, kind, canonical(value), time.time()),
        )

    @staticmethod
    def last(db, key, kind):
        row = db.execute(
            "SELECT body FROM events WHERE id=? AND kind=? ORDER BY seq DESC LIMIT 1",
            (key, kind),
        ).fetchone()
        return json.loads(row[0]) if row else None

    @staticmethod
    def episode(db, key):
        value = db.execute("SELECT body FROM episodes WHERE id=?", (key,)).fetchone()
        if not value:
            raise KeyError(key)
        return json.loads(value[0])

    def review(self, key, actor, decision, chosen=None, reason=""):
        if actor not in ("human_designer", "codex_design_proxy") or decision not in (
            "accept",
            "edit",
            "reject",
            "undo",
        ):
            raise ValueError("Unknown reviewer attribution or decision")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            ep = self.episode(db, key)
            if decision == "accept":
                if chosen is not None and chosen != ep["candidate"]:
                    raise ValueError("Edited accept must be recorded as an edit")
                chosen = ep["candidate"]
            if decision == "edit" and (not chosen or chosen == ep["candidate"]):
                raise ValueError("A distinct edited action is required")
            if decision in ("reject", "undo") and chosen is not None:
                raise ValueError("A reject/undo has no chosen target")
            review = {
                "actor": actor,
                "decision": decision,
                "chosen": chosen,
                "reason": reason,
                "candidate_ended": ep.get("ended"),
            }
            if self.last(db, key, "review") != review:
                self.event(db, key, "review", review)
                if chosen is not None and complete_episode(ep):
                    self.event(
                        db, key, "replay", {"action": chosen, **self.verify(ep, chosen)}
                    )

    def observe_execution(self, key, action, status, method, evidence_file):
        """Attach a local runtime receipt. Training export still requires a supported replay."""
        if status not in {"pass", "fail", "unverified", "needs_binding"}:
            raise ValueError("Unsupported runtime outcome")
        if (
            not isinstance(action, list)
            or not action
            or not all(isinstance(t, str) for t in action)
        ):
            raise ValueError("Expected an action token list")
        evidence_file = Path(evidence_file).resolve(strict=True)
        with evidence_file.open("rb") as source:
            from hashlib import file_digest

            digest = file_digest(source, "sha256").hexdigest()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            ep = self.episode(db, key)
            if not complete_episode(ep):
                raise ValueError(
                    "A runtime receipt requires a confirmed action boundary"
                )
            event = {
                "action": action,
                "status": status,
                "method": method,
                "evidence_sha256": digest,
                "local_receipt": str(evidence_file),
                "kernel_version": ep["kernel_version"],
            }
            if self.last(db, key, "runtime_outcome") != event:
                self.event(db, key, "runtime_outcome", event)

    def pending(self, *, policies=None, project=None):
        with self.connect() as db:
            keys = [
                r[0]
                for r in db.execute("""
                SELECT id FROM episodes e WHERE EXISTS (SELECT 1 FROM events WHERE id=e.id AND kind='consent')
                 AND NOT EXISTS (SELECT 1 FROM events WHERE id=e.id AND kind='teacher')
                 ORDER BY rowid""")
            ]
            return [key for key in keys if self.permitted(db, key, policies, project)]

    def permitted(self, db, key, policies, project):
        consent = self.last(db, key, "consent") or {}
        policy = consent.get("policy")
        ep = self.episode(db, key)
        return (
            complete_episode(ep)
            and consent.get("enabled", True)
            and policy in (POLICY, PROJECT_POLICY)
            and (policies is None or policy in policies)
            and (
                policy != PROJECT_POLICY or policies is None or ep["family"] == project
            )
        )

    def reconnect(
        self, provider, *, allow_synthetic_teacher=False, allow_project=None, limit=8
    ):
        from deepseek_api import FAMILY

        if not allow_synthetic_teacher and not allow_project:
            raise ValueError(
                "Explicit project opt-in is required for the synthetic teacher queue"
            )
        if limit < 1:
            raise ValueError(
                "The number of pending episodes to process must be positive"
            )
        results = []
        policies = set()
        if allow_synthetic_teacher:
            policies.add(POLICY)
        if allow_project:
            if not (deployment_family(allow_project) or allow_project == PUBLIC_KCS):
                raise ValueError("Identify one allow-listed project family")
            policies.add(PROJECT_POLICY)
        for key in self.pending(policies=policies, project=allow_project)[:limit]:
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                ep = self.episode(db, key)
                if self.last(db, key, "teacher") or not self.permitted(
                    db, key, policies, allow_project
                ):
                    continue
                policy = self.last(db, key, "consent")["policy"]
                now = time.time()
                db.execute("DELETE FROM leases WHERE id=? AND expires<?", (key, now))
                if not db.execute(
                    "INSERT OR IGNORE INTO leases VALUES(?,?)", (key, now + 1800)
                ).rowcount:
                    continue
            try:
                # Re-derive from committed synthetic scenarios; no free text, paths or reviewer IDs leave the machine.
                if policy == POLICY:
                    row = match_scenario(ep)
                    if row is None or not check_action_tokens(ep["candidate"]):
                        raise ValueError(
                            "Episode is outside the approved symbolic vocabulary"
                        )
                    payload = {"visible": row["context"], "candidate": ep["candidate"]}
                else:
                    payload = project_payload(ep)
                answer = provider.generate(
                    "teacher",
                    "Resolve one local symbolic CAD decision. Roles and IDs are listed after KERNEL. "
                    "A crossing action has the form [OP.locate_crossing,routeID,hostID]; use the requested role IDs. "
                    "OP.derive_bore takes REL.sum, route outer-diameter ID, diametral allowance ID. "
                    "For assembly and CAE, preserve the requested motion/contact and named regions. "
                    "Use the visible constraints only. Return one JSON object with exactly proposed (an action token array) "
                    "and diagnosis (valid, reference, order, clearance, motion, region or insufficient). "
                    "If already valid, repeat the candidate. Keep the decision concise.",
                    payload,
                )
                if (
                    not isinstance(answer, dict)
                    or set(answer) != {"proposed", "diagnosis"}
                    or answer["diagnosis"]
                    not in {
                        "valid",
                        "reference",
                        "order",
                        "clearance",
                        "motion",
                        "region",
                        "insufficient",
                    }
                    or not check_action_tokens(answer["proposed"])
                    or (
                        policy == PROJECT_POLICY
                        and not project_action(answer["proposed"], ep["domain"])
                    )
                ):
                    raise ValueError("Teacher output outside symbolic review contract")
                outcome = self.verify(ep, answer["proposed"])
                with self.connect() as db:
                    self.event(
                        db,
                        key,
                        "teacher",
                        {**answer, "model": FAMILY, "effort": "none", "policy": policy},
                    )
                    self.event(
                        db, key, "replay", {"action": answer["proposed"], **outcome}
                    )
                results.append([key, "reviewed", outcome["status"]])
            except Exception as exc:
                with self.connect() as db:
                    self.event(db, key, "teacher_error", {"type": type(exc).__name__})
                results.append([key, "retryable", type(exc).__name__])
            finally:
                with self.connect() as db:
                    db.execute("DELETE FROM leases WHERE id=?", (key,))
        return results

    def export(self, target):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        result = []
        with self.connect() as db:
            for key, body in db.execute("SELECT id,body FROM episodes ORDER BY rowid"):
                ep = json.loads(body)
                if not complete_episode(ep):
                    continue
                deployment = ep["split"] == "deployment" and deployment_family(
                    ep["family"]
                )
                if deployment:
                    if (
                        ep["family"],
                        ep["domain"],
                    ) not in self.project_verifiers or not db.execute(
                        "SELECT 1 FROM train_admissions WHERE family=?", (ep["family"],)
                    ).fetchone():
                        continue
                elif ep["split"] != "train" or match_scenario(ep) is None:
                    continue
                review = self.last(db, key, "review")
                if review:
                    if review["decision"] != "edit":
                        continue
                    chosen, actor = review["chosen"], review["actor"]
                else:
                    teacher = self.last(db, key, "teacher")
                    if not teacher:
                        continue
                    chosen, actor = teacher["proposed"], "deepseek_teacher"
                original = ep["candidate"]
                passed, failed = self.verify(ep, chosen), self.verify(ep, original)
                if passed["status"] != "pass" or failed["status"] != "fail":
                    continue
                if deployment and passed["fixture_sha256"] != failed["fixture_sha256"]:
                    continue
                row = {k: ep[k] for k in ("split", "domain", "family", "context")}
                if deployment:
                    row.update(split="train", original_split="deployment")
                row.update(
                    target=chosen,
                    rejected=original,
                    preference_reason="replay_verified_edit",
                    source=actor,
                    episode_id=key,
                    candidate_ended=ep["ended"],
                    candidate_origin=ep["origin"],
                    model_version=ep["model_version"],
                    kernel_version=ep["kernel_version"],
                    export_verifier=sha256(Path(__file__).read_bytes()).hexdigest(),
                    checks={"chosen": passed, "rejected": failed},
                )
                result.append(row)
        with NamedTemporaryFile(
            "w", encoding="utf8", dir=target.parent, delete=False
        ) as tmp:
            for r in result:
                tmp.write(canonical(r) + "\n")
        Path(tmp.name).replace(target)
        return len(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path, default=ROOT / ".cad/workflow-feedback.sqlite"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("record")
    sample.add_argument(
        "sample",
        type=Path,
        help="JSON with family, split, domain, context, candidate, version IDs and ended. "
        "The default origin is manual_action; set ended=true for a deliberately finished action. "
        "Omit ended to archive an unknown boundary without replay or training.",
    )
    note = commands.add_parser("observe")
    note.add_argument("episode")
    note.add_argument(
        "sample",
        type=Path,
        help="JSON with action, status, method and local evidence_file",
    )
    mark = commands.add_parser("review")
    mark.add_argument("episode")
    mark.add_argument(
        "sample",
        type=Path,
        help="JSON with actor, decision, optional chosen tokens and reason",
    )
    ingest = commands.add_parser("import-reviews")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--share-synthetic", action="store_true")
    online = commands.add_parser("reconnect")
    online.add_argument("--allow-synthetic-teacher", action="store_true")
    online.add_argument(
        "--allow-project",
        metavar="FAMILY",
        help="Send only previously authorized closed symbolic projections from this family.",
    )
    consent = commands.add_parser("authorize-project")
    consent.add_argument("episode")
    consent.add_argument("family")
    consent.add_argument("--revoke", action="store_true")
    admission = commands.add_parser("admit-training")
    admission.add_argument("family")
    online.add_argument("--limit", type=int, default=8)
    export = commands.add_parser("export")
    export.add_argument("path", type=Path)
    commands.add_parser("pending")
    args = parser.parse_args()
    store = FeedbackStore(args.db)
    if args.command == "record":
        row = json.loads(args.sample.read_bytes())
        print(
            store.record(
                row,
                row["candidate"],
                row["model_version"],
                row["kernel_version"],
                origin=row.get("origin", "manual_action"),
                ended=row.get("ended"),
            )
        )
    elif args.command == "observe":
        row = json.loads(args.sample.read_bytes())
        store.observe_execution(
            args.episode,
            row["action"],
            row["status"],
            row["method"],
            row["evidence_file"],
        )
    elif args.command == "review":
        row = json.loads(args.sample.read_bytes())
        store.review(
            args.episode,
            row["actor"],
            row["decision"],
            row.get("chosen"),
            row.get("reason", ""),
        )
    elif args.command == "import-reviews":
        version = kernel_version()
        with args.path.open(encoding="utf8") as reviews:
            for line in reviews:
                row = json.loads(line)
                key = store.record(
                    row,
                    row["candidate"],
                    row["checkpoint_sha256"],
                    version,
                    ended=row.get("ended"),
                    share=args.share_synthetic,
                )
                store.review(
                    key, row["actor"], row["decision"], row["chosen"], row["reason"]
                )
                print(key, row["decision"])
    elif args.command == "pending":
        print(json.dumps(store.pending()))
    elif args.command == "authorize-project":
        store.authorize_project(args.episode, args.family, enabled=not args.revoke)
    elif args.command == "admit-training":
        store.admit_training(args.family)
    elif args.command == "export":
        print("Verified training preference pairs:", store.export(args.path))
    else:
        from deepseek_api import DeepSeek

        results = store.reconnect(
            DeepSeek(completion_budget=16384),
            allow_synthetic_teacher=args.allow_synthetic_teacher,
            allow_project=args.allow_project,
            limit=args.limit,
        )
        print(json.dumps(results))
        return int(any(r[1] == "retryable" for r in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
