import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cad_sequence import ReplayError
from evidence import Evidence, ROOT
from sequence_runtime import predict


def run(doc, out, mode="local", horizon=None, raw=None, kernel_candidate=False, *, stage=None):
    db = Evidence()
    folder = db.home / "sessions"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        job = Path(temp)
        args = {
            "doc": doc,
            "out": str(Path(out).resolve()),
            "mode": mode,
            "horizon": horizon,
            "raw": raw,
            "kernel_candidate": kernel_candidate,
            "stage": stage,
        }
        (job / "input.json").write_text(json.dumps(args), encoding="utf8")
        try:
            with (job / "log").open("wb") as log:
                result = subprocess.run(
                    [sys.executable, __file__, str(job)],
                    cwd=ROOT,
                    stdout=log,
                    stderr=log,
                    env={**os.environ, "CAD_REPLAY_JOURNAL": temp},
                    timeout=360,
                )
            if (job / "error.json").exists():
                raise ValueError(
                    json.loads((job / "error.json").read_text(encoding="utf8"))
                )
            if result.returncode == 0 and (job / "result.json").exists():
                return json.loads((job / "result.json").read_text(encoding="utf8"))
            failure = "native_crash"
        except subprocess.TimeoutExpired:
            failure = "timeout"

        def read(name, default):
            try:
                return json.loads((job / name).read_text(encoding="utf8"))
            except (OSError, ValueError):
                return default

        current = read("active.json", doc)
        index, op = read("step.json", [0, "initialization"])
        error = ReplayError(failure, index, op, "Isolated CAD worker stopped.")
        db.record(current, error)
        db.wake()
        raise error


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        result = predict(
            **json.loads((folder / "input.json").read_text(encoding="utf8"))
        )
        (folder / "result.json").write_text(json.dumps(result), encoding="utf8")
    except Exception as exc:
        (folder / "error.json").write_text(json.dumps(str(exc)), encoding="utf8")
        sys.exit(1)
