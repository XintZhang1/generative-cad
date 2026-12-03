from contextlib import closing, contextmanager
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from importlib import metadata

from cad_sequence import context
from isolated_gate import MODEL_FILES


ROOT = Path(__file__).resolve().parent


def git(*args, root=ROOT):
    p = subprocess.run(
        ["git", "-C", str(root), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf8",
        errors="replace",
        timeout=60,
    )
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or "Git failed.")
    return p.stdout.strip()


@lru_cache(maxsize=16)
def ancestry(root, version):
    if version.startswith("working-"):
        return (version, *ancestry(root, version.split("-")[1]))
    return (
        tuple(git("rev-list", "--topo-order", version, root=root).splitlines())
        if version != "unversioned"
        else (version,)
    )


@lru_cache(maxsize=64)
def artifact_hash(path, size, mtime):
    return sha256(path.read_bytes()).hexdigest()


def runtime_config(model_dir, device):
    from local_topology import GEOMETRIC_M, TOPOLOGICAL_M, LIMIT_M
    import OCP
    from OCP.Precision import Precision

    packages = ("slvs", "cadquery") if device == "cad-environment" else ("slvs", "cadquery", "torch")
    versions = {name: metadata.version(name) for name in packages}
    artifacts = {}
    for name in (() if device == "cad-environment" else MODEL_FILES):
        file = Path(model_dir) / name
        if file.is_file():
            stat = file.stat()
            artifacts[file.name] = artifact_hash(file, stat.st_size, stat.st_mtime_ns)
    return {
        "packages": versions,
        "ocp": OCP.__version__,
        "native_confusion_mm": Precision.Confusion_s(),
        "geometry_m": GEOMETRIC_M,
        "topology_m": TOPOLOGICAL_M,
        "range_m": LIMIT_M,
        "platform": sys.platform,
        "device": device,
        "artifacts": artifacts,
    }


class Evidence:
    def __init__(
        self, root=ROOT, state_dir=None, version=None, model_dir=None, device=None
    ):
        self.root = Path(root)
        self.model_dir = Path(
            model_dir or os.environ.get("CAD_MODEL_DIR") or self.root / "models"
        ).resolve()
        self.device = str(
            device
            if device is not None
            else os.environ.get("CAD_EVIDENCE_DEVICE", "auto")
        )
        config = runtime_config(self.model_dir, self.device)
        encoded = json.dumps(config, sort_keys=True)
        self.runtime = sha256(encoded.encode()).hexdigest()
        self.home = Path(
            state_dir or os.environ.get("CAD_STATE_DIR") or self.root / ".cad"
        )
        self.home.mkdir(parents=True, exist_ok=True)
        if version is None:
            try:
                version = git("rev-parse", "HEAD", root=self.root)
                changes = git(
                    "diff", "HEAD", "--", "*.py", "requirements.txt", root=self.root
                )
                records = subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(self.root),
                        "ls-files",
                        "--others",
                        "--exclude-standard",
                        "-z",
                        "--",
                        "*.py",
                    ]
                )
                untracked = (os.fsdecode(name) for name in records.split(b"\0") if name)
                for path in untracked:
                    changes += (
                        "\n"
                        + path
                        + ":"
                        + git("hash-object", "--", path, root=self.root)
                    )
                if changes:
                    version = (
                        "working-"
                        + version
                        + "-"
                        + sha256(
                            changes.encode("utf8", errors="surrogateescape")
                        ).hexdigest()[:16]
                    )
            except (RuntimeError, OSError, subprocess.CalledProcessError):
                version = "unversioned"
        self.version = version
        self.db = self.home / "evidence.sqlite"
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS cases (
                    id TEXT PRIMARY KEY, scope TEXT NOT NULL, kind TEXT NOT NULL, document TEXT NOT NULL,
                    step INTEGER, detail TEXT, created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS cases_scope ON cases(scope);
                CREATE TABLE IF NOT EXISTS observations (
                    id TEXT NOT NULL, revision TEXT NOT NULL, outcome TEXT NOT NULL,
                    repeats INTEGER NOT NULL DEFAULT 1, PRIMARY KEY(id, revision));
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT NOT NULL, base TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
                    head TEXT, detail TEXT, attempts INTEGER DEFAULT 0, updated REAL DEFAULT 0,
                    PRIMARY KEY(id, base));
                CREATE TABLE IF NOT EXISTS lessons (
                    id TEXT, base TEXT, rule TEXT, reason TEXT, PRIMARY KEY(id,base,rule));
                CREATE TABLE IF NOT EXISTS runtimes (id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS case_runtime (id TEXT PRIMARY KEY, runtime TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS rechecks (id TEXT, revision TEXT, outcome TEXT,
                    PRIMARY KEY(id,revision));
            """)
            conn.execute(
                "INSERT OR IGNORE INTO runtimes VALUES(?,?)", (self.runtime, encoded)
            )

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.db, timeout=15)) as conn, conn:
            conn.row_factory = sqlite3.Row
            yield conn

    def record(self, doc, error, raw=None):
        content = (
            raw
            if raw is not None
            else json.dumps(doc, sort_keys=True, ensure_ascii=False)
        )
        idx = getattr(error, "index", max(0, len(doc.get("history", [])) - 1))
        kind = getattr(error, "status", "operation_failed")
        scope = (
            str(doc.get("dialect", "plate"))
            + ":"
            + context(doc.get("history", []), idx)
        )
        key = sha256(
            (self.runtime + "\n" + kind + "\n" + str(idx) + "\n" + content).encode()
        ).hexdigest()
        with self.connection() as c:
            c.execute(
                "INSERT OR IGNORE INTO case_runtime VALUES(?,?)", (key, self.runtime)
            )
            c.execute(
                "INSERT OR IGNORE INTO cases VALUES (?,?,?,?,?,?,?)",
                (key, scope, kind, content, idx, str(error)[:1600], time.time()),
            )
            c.execute(
                """INSERT INTO observations(id,revision,outcome) VALUES(?,?,'failed')
                ON CONFLICT(id,revision) DO UPDATE SET outcome='failed', repeats=repeats+1""",
                (key, self.version),
            )
            stable = (
                not self.version.startswith("working-")
                and self.version != "unversioned"
            )
            c.execute(
                "INSERT OR IGNORE INTO jobs(id,base,status) VALUES (?,?,?)",
                (key, self.version, "queued" if stable else "needs_versioned_source"),
            )
        return key

    def active_observations(self):
        with self.connection() as c:
            rows = c.execute(
                "SELECT cases.id,scope,revision,outcome FROM cases JOIN observations USING(id) JOIN case_runtime USING(id) WHERE runtime=?",
                (self.runtime,),
            ).fetchall()
        if not rows:
            return {}
        distance = {rev: i for i, rev in enumerate(ancestry(self.root, self.version))}
        active = {}
        for row in rows:
            rank = distance.get(row["revision"])
            if rank is not None and (
                row["id"] not in active
                or rank < distance[active[row["id"]]["revision"]]
            ):
                active[row["id"]] = row
        return active

    def factors(self):
        counts = {}
        for row in self.active_observations().values():
            if row["outcome"] == "failed":
                scope = row["scope"]
                counts[scope] = counts.get(scope, 0) + 1
        return {scope: 1 / (1 + count) for scope, count in counts.items()}

    def wake(self):
        if (
            self.version == "unversioned"
            or self.version.startswith("working-")
            or os.environ.get("CAD_BACKGROUND", "1") == "0"
        ):
            return
        with self.connection() as c:
            queued = c.execute(
                """SELECT 1 FROM jobs JOIN case_runtime r USING(id) WHERE r.runtime=?
                   AND status IN ('queued','retry','draft','reviewing','testing','changes_requested')
                   AND attempts<3 LIMIT 1""",
                (self.runtime,),
            ).fetchone()
            recheck = c.execute(
                """SELECT 1 FROM cases c JOIN case_runtime r USING(id) JOIN observations o USING(id)
                WHERE r.runtime=? AND o.revision!=? AND o.outcome='failed' AND json_valid(c.document) AND json_type(c.document,'$.reference')='object'
                AND NOT EXISTS(SELECT 1 FROM rechecks k WHERE k.id=c.id AND k.revision=?) LIMIT 1""",
                (self.runtime, self.version, self.version),
            ).fetchone()
            if not queued and not recheck:
                return
        now = time.monotonic()
        if now - getattr(self, "last_wake", float("-inf")) < 5:
            return
        self.last_wake = now
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with (self.home / "worker.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, str(self.root / "maintenance.py"), "drain"],
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                creationflags=flags,
                env={
                    **os.environ,
                    "CAD_STATE_DIR": str(self.home.resolve()),
                    "CAD_MODEL_DIR": str(self.model_dir),
                    "CAD_EVIDENCE_DEVICE": self.device,
                },
            )
