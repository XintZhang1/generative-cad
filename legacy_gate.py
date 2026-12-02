import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent


def measure(target, models, out):
    for entry in tuple(sys.path):
        if not entry or Path(entry).resolve() in (ROOT, target.resolve()):
            sys.path.remove(entry)
    sys.path.insert(0, str(target.resolve()))
    from run import Engine, EXAMPLE
    from kernel import write_step

    engine = Engine(model_dir=models)
    doc = json.loads(EXAMPLE.read_text(encoding="utf8"))
    samples = []
    for i in range(13):
        start = perf_counter()
        a = engine.analyze(doc)
        f = engine.forecast(a)
        engine.frames(a, f, size=288)
        if i:
            samples.append((perf_counter() - start) * 1000)
    write_step(f.final_state.shape, out.with_suffix(".step"))
    out.write_text(
        json.dumps({"actions": [s["command"] for s in f.actions], "ms": samples}),
        encoding="utf8",
    )


def compare(base, head, models, folder):
    from isolated_gate import clean_env
    from kernel import read_step, difference

    folder.mkdir(parents=True, exist_ok=True)
    runs = []
    for i, target in enumerate((base, head, head, base)):
        out = folder / f"edit-{i}.json"
        subprocess.run(
            [
                sys.executable,
                __file__,
                "measure",
                "--target",
                str(target),
                "--models",
                str(models),
                "--out",
                str(out),
            ],
            env={**clean_env(), "CAD_STATE_DIR": str(folder / "state")},
            check=True,
            timeout=600,
            stdout=subprocess.DEVNULL,
        )
        runs.append(json.loads(out.read_text(encoding="utf8")))
    shapes = [read_step(folder / f"edit-{i}.step") for i in range(4)]
    valid = all(
        r["actions"] == runs[0]["actions"]
        and difference(shapes[0], shape)["equivalent"]
        for r, shape in zip(runs, shapes)
    )
    result = {"geometry_and_commands_equal": valid}
    passed = valid
    for label, stat in (
        ("p50", median),
        ("p95", lambda xs: sorted(xs)[round((len(xs) - 1) * 0.95)]),
    ):
        a, b, b2, a2 = [stat(r["ms"]) for r in runs]
        ratio = ((b * b2) / (a * a2)) ** 0.5
        control = max(a / a2, a2 / a)
        result[label] = {
            "base_ms": (a + a2) / 2,
            "candidate_ms": (b + b2) / 2,
            "ratio": ratio,
            "base_repeat_ratio": control,
        }
        passed &= ratio <= control
    result["passed"] = passed
    (folder / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("measure", "compare"))
    p.add_argument("--target", type=Path, default=ROOT)
    p.add_argument("--base", type=Path)
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.action == "measure":
        measure(a.target, a.models, a.out)
    else:
        result = compare(a.base, a.target, a.models, a.out)
        print(json.dumps(result))
        sys.exit(not result["passed"])
