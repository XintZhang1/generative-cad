"""Local, versioned design evidence, reviewed-on-stop incidents and process search."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from environment_trace import encode


def build_identity():
    root = Path(__file__).resolve().parent
    source = sha256()
    for path in sorted(root.glob("*.py")):
        if not path.name.startswith("test_"):
            source.update(
                path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n")
            )
    packages = {}
    for package in ("cadquery", "cadquery-ocp", "slvs"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "missing"
    return {"source_sha256": source.hexdigest(), "packages": packages}


def case_identity(case):
    history, proof = case["events"], case["proof"]
    identity = [
        case["source"],
        case["build"],
        [
            [
                e["kind"],
                {
                    k: v
                    for k, v in e.get("decision", {}).items()
                    if k not in {"reason", "label"}
                },
                e.get("changes"),
                e.get("note"),
            ]
            for e in history
            if e["kind"] in {"accepted", "designer_edit", "rejected"}
        ],
        proof,
    ]
    return sha256(encode(identity).encode()).hexdigest()


def words(text):
    result = []
    for word in re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", text.casefold()):
        if "\u3400" <= word[0] <= "\u9fff":
            result.extend(word[i : i + 2] for i in range(max(1, len(word) - 1)))
        else:
            result.extend(word.split("_"))
    return [
        w
        for w in dict.fromkeys(result)
        if w and w not in {"the", "a", "and", "to", "in", "of", "on", "for"}
    ]


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
 id TEXT PRIMARY KEY, build TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
 id INTEGER PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions, revision INTEGER NOT NULL,
 kind TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS faults (
 session TEXT NOT NULL REFERENCES sessions, signature TEXT NOT NULL, component TEXT NOT NULL,
 code TEXT NOT NULL, occurrences INTEGER NOT NULL, witness TEXT NOT NULL, state TEXT NOT NULL,
 PRIMARY KEY(session,signature));
CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, session TEXT NOT NULL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS provider_calls (
 id INTEGER PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions, purpose TEXT NOT NULL,
 receipt TEXT, discarded INTEGER, error TEXT);
CREATE INDEX IF NOT EXISTS provider_calls_session ON provider_calls(session);
CREATE TABLE IF NOT EXISTS knowledge (
 id INTEGER PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases, dialect TEXT NOT NULL,
 summary TEXT NOT NULL, evidence TEXT NOT NULL, UNIQUE(case_id,summary));
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_index USING fts5(terms);
"""


class CaseStore:
    def __init__(self, file):
        self.path = Path(file)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if "consumed" not in {r[1] for r in db.execute("PRAGMA table_info(provider_calls)")}:
                db.execute("ALTER TABLE provider_calls ADD COLUMN consumed INTEGER")

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def open(self, source, build):
        session = uuid4().hex
        with self.connection() as db:
            db.execute(
                "INSERT INTO sessions VALUES(?,?,?,'active')",
                (session, encode(build), encode(source)),
            )
        return session

    def event(self, session, revision, kind, body):
        with self.connection() as db:
            db.execute(
                "INSERT INTO events(session,revision,kind,body) VALUES(?,?,?,?)",
                (session, revision, kind, encode(body)),
            )

    def start_call(self, session, purpose):
        with self.connection() as db:
            return db.execute(
                "INSERT INTO provider_calls(session,purpose,consumed) VALUES(?,?,0)",
                (session, purpose),
            ).lastrowid

    def finish_call(self, call_id, receipt, discarded, error):
        with self.connection() as db:
            db.execute(
                "UPDATE provider_calls SET receipt=?,discarded=?,error=? WHERE id=?",
                (encode(receipt), int(discarded), error, call_id),
            )

    def provider_calls(self, session=None):
        sql = "SELECT session,purpose,receipt,discarded,error,consumed FROM provider_calls"
        with self.connection() as db:
            rows = db.execute(
                sql + (" WHERE session=?" if session else "") + " ORDER BY id",
                (session,) if session else (),
            )
            return [
                {**dict(row), "receipt": json.loads(row["receipt"]) if row["receipt"] is not None else None}
                for row in rows
            ]

    def consume_call(self, call_id):
        with self.connection() as db:
            db.execute("UPDATE provider_calls SET consumed=1 WHERE id=?", (call_id,))

    def fault(self, session, component, code, witness):
        action = witness.get("action", {})
        step = action.get("step") or action.get("tokens") or []
        op = (
            step[2]
            if action.get("kind") == "cad" and len(step) > 2
            else (step or [action.get("kind")])[0]
        )
        signature = encode(
            [
                component,
                code,
                op,
                witness.get("phase"),
                witness.get("required_acceptances", []),
                witness.get("discarded_during_execution", False),
            ]
        )
        with self.connection() as db:
            db.execute(
                """INSERT INTO faults SELECT id,?,?,?,1,?,'recording' FROM sessions
                       WHERE id=? AND status='active' ON CONFLICT(session,signature)
                       DO UPDATE SET occurrences=occurrences+1""",
                (signature, component, code, encode(witness), session),
            )

    def stop(self, session):
        with self.connection() as db:
            db.execute("UPDATE sessions SET status='stopped' WHERE id=?", (session,))
            accepted = {
                row[0]
                for row in db.execute(
                    "SELECT json_extract(body,'$.accepted_ticket_digest') FROM events WHERE session=? AND kind='accepted'",
                    (session,),
                )
            }
            pending = db.execute(
                "SELECT signature,witness FROM faults WHERE session=? AND state='recording'",
                (session,),
            ).fetchall()
            for fault in pending:
                witness = json.loads(fault["witness"])
                ancestors = witness.get("required_acceptances", [])
                state = (
                    "awaiting_astra"
                    if set(ancestors) <= accepted
                    and not witness.get("discarded_during_execution")
                    else "speculative_only"
                )
                db.execute(
                    "UPDATE faults SET state=? WHERE session=? AND signature=?",
                    (state, session, fault["signature"]),
                )
            result = {
                "status": "stopped",
                "session": session,
                "awaiting_astra": {},
                "speculative_only": {},
            }
            for row in db.execute(
                "SELECT state,component,SUM(occurrences) AS n FROM faults WHERE session=? GROUP BY state,component",
                (session,),
            ):
                result[row["state"]][row["component"]] = row["n"]
            return result

    def triage(self):
        with self.connection() as db:
            return [
                dict(
                    session=r["session"],
                    component=r["component"],
                    code=r["code"],
                    occurrences=r["occurrences"],
                    state=r["state"],
                    witness=json.loads(r["witness"]),
                    build=json.loads(r["build"]),
                    source=json.loads(r["source"]),
                )
                for r in db.execute("""SELECT * FROM faults JOIN sessions ON sessions.id=faults.session
                                WHERE faults.state IN ('awaiting_astra','speculative_only') ORDER BY occurrences DESC,session""")
            ]

    def past_faults(self, build, dialect):
        with self.connection() as db:
            rows = db.execute(
                """SELECT f.component,f.code,f.signature,SUM(f.occurrences) AS n
                        FROM faults f JOIN sessions s ON s.id=f.session
                        WHERE s.build=? AND f.state='awaiting_astra'
                        AND COALESCE(json_extract(s.source,'$.document.dialect'),
                            CASE WHEN json_type(s.source,'$.fixture')='text' THEN 'passage' END)=?
                        GROUP BY f.component,f.code,f.signature ORDER BY n DESC LIMIT 20""",
                (encode(build), dialect),
            )
            return [
                dict(
                    component=r["component"],
                    code=r["code"],
                    operation=json.loads(r["signature"])[2],
                    occurrences=r["n"],
                )
                for r in rows
            ]

    def record_finish(self, session, revision, final, proof, decision, *, certificate=None):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM sessions WHERE id=? AND status='active'", (session,)
            ).fetchone()
            if row is None:
                raise ValueError("Closed session.")
            history = [
                dict(kind=e["kind"], revision=e["revision"], **json.loads(e["body"]))
                for e in db.execute(
                    "SELECT * FROM events WHERE session=? ORDER BY id", (session,)
                )
            ]
            edits = surviving_decisions(history, final, proof)
            if not edits:
                return None
            case = dict(
                schema="cad-case/1",
                session=session,
                source=json.loads(row["source"]),
                build=json.loads(row["build"]),
                events=history,
                final=final,
                proof=proof,
                finish=decision,
                revision=revision,
                review="designer_accepted_and_native_checked",
                effective_revisions=[e["revision"] for e in edits],
            )
            if certificate is not None:
                case["certification"] = certificate
            return self._insert_case(db, case, edits)

    def import_case(self, record):
        from case_replay import verify_case

        verify_case(record)
        edits = surviving_decisions(record["events"], record["final"], record["proof"])
        if not edits or [r["revision"] for r in edits] != record["effective_revisions"]:
            raise ValueError("Published decisions do not match the effective native history.")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._insert_case(db, record, edits)

    @staticmethod
    def _insert_case(db, case, edits):
        history, final, proof = case["events"], case["final"], case["proof"]
        key = case_identity(case)
        if "id" in case and case["id"] != key:
            raise ValueError("Case content does not match its published identity.")
        if not db.execute(
            "INSERT OR IGNORE INTO cases VALUES(?,?,?)",
            (key, case["session"], encode({k: v for k, v in case.items() if k != "id"})),
        ).rowcount:
            if "certification" in case:
                stored = db.execute("SELECT json_extract(data,'$.certification') FROM cases WHERE id=?", (key,)).fetchone()[0]
                if stored is not None and json.loads(stored) != case["certification"]:
                    raise ValueError("Conflicting independent certificates for the same case.")
                if stored is None:
                    db.execute("UPDATE cases SET data=json_set(data,'$.certification',json(?)) WHERE id=?",
                               (encode(case["certification"]), key))
            return key
        whole_scope = not any(
            e["kind"] == "designer_edit" for e in history
        ) and len(edits) == sum(e["kind"] == "accepted" for e in history)
        for summary, evidence in process_facts(final, proof, edits, whole_scope):
            cur = db.execute(
                "INSERT INTO knowledge(case_id,dialect,summary,evidence) VALUES(?,?,?,?)",
                (key, final["dialect"], summary, encode(evidence)),
            )
            db.execute(
                "INSERT INTO knowledge_index(rowid,terms) VALUES(?,?)",
                (
                    cur.lastrowid,
                    " ".join(
                        words(
                            summary
                            + " "
                            + encode(evidence["work_order_scope"])
                            + " "
                            + encode(evidence["equations"])
                        )
                    ),
                ),
            )
        return key

    def cases(self):
        with self.connection() as db:
            for row in db.execute("SELECT id,data FROM cases ORDER BY rowid"):
                yield {"id": row["id"], **json.loads(row["data"])}

    def search(self, query, dialect=None, limit=5):
        if (
            not isinstance(query, str)
            or not query.strip()
            or type(limit) is not int
            or not 1 <= limit <= 20
        ):
            raise ValueError("Supply search text and a limit between 1 and 20.")
        terms = words(query)[:64]
        if not terms:
            return []
        expression = " OR ".join('"' + t + '"' for t in terms)
        with self.connection() as db:
            rows = db.execute(
                """SELECT k.*,bm25(knowledge_index) AS rank FROM knowledge_index
                              JOIN knowledge k ON k.id=knowledge_index.rowid
                              WHERE knowledge_index MATCH ? AND (? IS NULL OR k.dialect=?)
                              ORDER BY rank,k.id LIMIT ?""",
                (expression, dialect, dialect, limit),
            )
            return [
                dict(
                    id=r["id"],
                    case_id=r["case_id"],
                    dialect=r["dialect"],
                    observation=r["summary"],
                    evidence=json.loads(r["evidence"]),
                )
                for r in rows
            ]


def surviving_decisions(events, final, proof):
    accepted = [row for row in events if row["kind"] == "accepted"]
    history, kernel = final["history"], final["kernel"]
    if final["dialect"] == "passage":
        if (
            not proof.get("passed_interventions")
            or proof["passed_interventions"] != kernel["passed_interventions"]
            or proof.get("material_at_route") != kernel["material_at_route"]
            or set(kernel["material_at_route"].values()) != {True, False}
            or not proof.get("volume_m3", 0) > 0
        ):
            return []
        return [row for row in accepted if row["decision"].get("tokens") in history]
    witness = proof.get("geometry", {})
    if (
        witness.get("valid") is not True
        or kernel.get("valid") is not True
        or witness.get("active") != final["active"]
        or witness.get("solids") != kernel.get("solids")
    ):
        return []
    from scene_arguments import leaves, object_refs

    features = {f["id"]: f for f in history}
    active, pending = set(), [final["active"]]
    while pending:
        name = pending.pop()
        if name not in features or name in active:
            continue
        active.add(name)
        f = features[name]
        pending.extend(object_refs([f.get("args"), f.get("kwargs")]))
        pending.append(f.get("on"))
    referenced = [
        x.lstrip("-$")
        for x in leaves(
            [
                [features[n] for n in active],
                final.get("through_bore"),
                final.get("mount_inputs"),
            ]
        )
        if isinstance(x, str) and x.startswith(("$", "-$"))
    ]
    referenced.extend((final.get("stage") or {}).get("required_bindings", []))
    symbols = set()
    while referenced:
        name = referenced.pop()
        if name not in symbols:
            symbols.add(name)
            referenced.extend(
                final["symbols"].get(name, {}).get("equation", {}).get("args", [])
            )
    selected = {}
    for row in accepted:
        action, checked = row["decision"], row["environment_checks"]
        kind = action["kind"]
        if kind in {"cad", "revise"}:
            feature = action["step"][0] if kind == "cad" else action["feature"]
            if feature in active and features[feature] in checked["history"]:
                selected["feature", feature] = row
        elif kind == "relate":
            name = action["symbol"]
            if name in symbols and checked["symbols"][name] == final["symbols"].get(
                name
            ):
                selected[kind, name] = row
        elif (
            kind == "mate"
            and proof["assembly"].get("status") == "verified"
            and checked["committed_mates"] == final["committed_mates"]
        ):
            selected[kind] = row
        elif (
            kind == "plan_stage"
            and checked.get("stage") == final.get("stage")
            and (proof.get("stage") or {}).get("complete")
        ):
            selected[kind] = row
    return sorted(selected.values(), key=lambda row: row["revision"])


def process_facts(final, proof, edits, whole_scope):
    from scene_arguments import leaves

    operations, steps = [], []
    for edit in edits:
        a = edit["decision"]
        if a["kind"] == "cad":
            operations.append(a["step"][2])
        elif a["kind"] == "passage":
            operations.append(a["tokens"][0])
        else:
            operations.append(a["kind"])
        steps.append(
            {
                k: v
                for k, v in a.items()
                if k not in {"reason", "label", "relations", "intent"}
            }
        )
    names = [
        x.lstrip("-$")
        for x in leaves(steps)
        if isinstance(x, str) and x.startswith(("$", "-$"))
    ]
    names.extend(a["symbol"] for a in steps if a["kind"] == "relate")
    equations = {}
    while names:
        n = names.pop()
        rule = final.get("symbols", {}).get(n, {}).get("equation")
        if rule and n not in equations:
            equations[n] = rule
            names.extend(rule["args"])
    evidence = {
        "operations": operations,
        "adopted_steps": steps,
        "equations": equations,
        "final_case_checks": proof,
        "revisions": [row["revision"] for row in edits],
        "work_order_scope": {
            "task": final.get("task"),
            "stage": final.get("stage"),
            "declared_process": final.get("process_environment", {}),
        }
        if whole_scope
        else {},
        "scope": "observed in this accepted case",
    }
    witnesses = [
        k
        for k, v in proof.items()
        if isinstance(v, dict) and v.get("status") in {"verified", "within_limit"}
    ]
    if proof.get("passed_interventions"):
        witnesses.extend(proof["passed_interventions"])
    summary = " → ".join(operations)
    if witnesses:
        summary += " | " + ", ".join(witnesses)
    yield summary, evidence
