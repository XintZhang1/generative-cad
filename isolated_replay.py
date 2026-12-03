import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

from cad_sequence import ReplayError
from evidence import Evidence, ROOT
from sequence_runtime import predict


def run(doc, out, mode="assist", horizon=None, raw=None, *, stage=None):
    db = Evidence(device="cad-environment")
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
            "stage": stage,
        }
        (job / "input.json").write_text(json.dumps(args), encoding="utf8")
        try:
            with (job / "log").open("wb") as log:
                with subprocess.Popen(
                    [sys.executable, __file__, str(job)],
                    cwd=ROOT,
                    stdout=log,
                    stderr=log,
                    env={**os.environ, "CAD_REPLAY_JOURNAL": temp},
                ) as worker:
                    last_activity = monotonic()
                    previous = None
                    while worker.poll() is None:
                        try:
                            worker.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            markers = tuple(
                                p.stat().st_mtime_ns
                                for p in (job / "activity", job / "step.json")
                                if p.exists()
                            )
                            if markers != previous:
                                previous, last_activity = markers, monotonic()
                            if monotonic() - last_activity > 360:
                                worker.kill()
                                worker.wait()
                                raise TimeoutError(
                                    "No progress from the CAD interaction worker for six minutes."
                                )
                    code = worker.returncode
            if (job / "error.json").exists():
                raise ValueError(
                    json.loads((job / "error.json").read_text(encoding="utf8"))
                )
            if code == 0 and (job / "result.json").exists():
                return json.loads((job / "result.json").read_text(encoding="utf8"))
            failure = "native_crash"
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("CAD interaction exceeded its time budget.") from exc

        def read(name, default):
            try:
                return json.loads((job / name).read_text(encoding="utf8"))
            except (OSError, ValueError):
                return default

        authored = read("authored-replay.json", None)
        index, op = read("step.json", [0, "initialization"])
        error = ReplayError(failure, index, op, "Isolated CAD worker stopped.")
        if mode != "local" and authored is not None:
            db.record(authored, error)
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
