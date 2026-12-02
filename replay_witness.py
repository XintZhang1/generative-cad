import json
from pathlib import Path
import subprocess
import sys
import tempfile
from quality_oracle import matches, native_bytes, native_shape, signed_solid


def evaluate(tree, case_path, artifact):
    sys.path.insert(0, str(tree))
    from cad_sequence import ReplayError, replay
    from symbolic import as_document, simplified

    doc = json.loads(case_path.read_text(encoding="utf8"))
    try:
        result = (
            replay(doc).shape
            if "dialect" in doc
            else simplified(as_document(doc))[1].shape
        )
    except ReplayError as exc:
        return {"status": exc.status, "step": exc.index, "op": exc.op}
    except ValueError:
        return {
            "status": "operation_failed",
            "step": max(0, len(doc["history"]) - 1),
            "op": doc["history"][-1].get("op"),
        }
    if result is None:
        return {"status": "no_shape"}
    artifact.write_bytes(native_bytes(result))
    return {"status": "geometry"}


def witness(tree, case_path, *, reference_only=False):
    from isolated_gate import clean_env

    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    str(tree.resolve()),
                    str(case_path.resolve()),
                    str(result),
                    "child",
                ],
                env={**clean_env(), "CAD_REPLAY_JOURNAL": tmp},
                stdout=subprocess.DEVNULL,
                timeout=120,
            )
            if proc.returncode == 0:
                observed = json.loads(result.read_text(encoding="utf8"))
                if observed["status"] != "geometry":
                    return observed
                blob = result.with_suffix(".brep").read_bytes()
                if reference_only:
                    return signed_solid(blob)
                ref = json.loads(case_path.read_text(encoding="utf8")).get("reference")
                return {
                    "status": "oracle_pass"
                    if matches(native_shape(blob), ref)
                    else "oracle_mismatch"
                }
            if 0 < proc.returncode < 128:
                raise RuntimeError("Reproducer infrastructure failed.")
            kind = "native_crash"
        except subprocess.TimeoutExpired:
            kind = "timeout"
        pos = json.loads((Path(tmp) / "step.json").read_text(encoding="utf8"))
        return {"status": kind, "step": pos[0], "op": pos[1]}


if __name__ == "__main__":
    target, case, out = map(Path, sys.argv[1:4])
    result = (
        evaluate(target, case, out.with_suffix(".brep"))
        if len(sys.argv) > 4
        else witness(target, case)
    )
    out.write_text(json.dumps(result), encoding="utf8")
