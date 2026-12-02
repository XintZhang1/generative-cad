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

from cad_sequence import context


ROOT = Path(__file__).resolve().parent


def git(*args, root=ROOT):
    p = subprocess.run(
        ["git", "-C", str(root), *args],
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


class Evidence:
    def __init__(self, root=ROOT, state_dir=None, version=None):
        self.root = Path(root)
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
                if changes:
                    version = (
                        "working-"
                        + version
                        + "-"
                        + sha256(changes.encode()).hexdigest()[:16]
                    )
            except (RuntimeError, OSError):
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
            """)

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
        key = sha256((kind + "\n" + str(idx) + "\n" + content).encode()).hexdigest()
        with self.connection() as c:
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

    def factors(self):
        with self.connection() as c:
            rows = c.execute(
                "SELECT cases.id,scope,revision,outcome FROM cases JOIN observations USING(id)"
            ).fetchall()
        if not rows:
            return {}
        distance = {rev: i for i, rev in enumerate(ancestry(self.root, self.version))}
        active = {}
        for row in rows:
            rank = distance.get(row["revision"])
            if rank is not None and (
                row["id"] not in active or rank < active[row["id"]][0]
            ):
                active[row["id"]] = (rank, row["scope"], row["outcome"])
        counts = {}
        for _, scope, outcome in active.values():
            if outcome == "failed":
                counts[scope] = counts.get(scope, 0) + 1
        return {scope: 1 / (1 + count) for scope, count in counts.items()}

    def wake(self):
        if (
            self.version == "unversioned"
            or os.environ.get("CAD_BACKGROUND", "1") == "0"
        ):
            return
        with self.connection() as c:
            if not c.execute(
                "SELECT 1 FROM jobs WHERE status='queued' OR (status='retry' AND attempts<3) LIMIT 1"
            ).fetchone():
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
            )
