"""Warm edit-to-preview timings for the included bracket, excluding UI debounce and file I/O."""

import json
from time import perf_counter
import numpy as np
import torch
from command_lm import MODELS
from prepare import write_json
from run import Engine, EXAMPLE


if __name__ == "__main__":
    engine = Engine()
    doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    rows = []
    for i in range(11):
        start = perf_counter()
        a = engine.analyze(doc)
        f = engine.forecast(a)
        _, times = engine.frames(a, f, size=288)
        if i:
            rows.append(
                {
                    **a.timing,
                    "rollout_ms": f.milliseconds,
                    **times,
                    "end_to_end_ms": (perf_counter() - start) * 1000,
                }
            )
    result = {
        "hardware": torch.cuda.get_device_name() if engine.device.type == "cuda" else "cpu",
        "samples": len(rows),
        "warmups": 1,
        "preview_size": 288,
        "ddim_steps": 8,
        "excludes": ["application and model startup", "UI edit debounce", "file I/O"],
        "p50_ms": {k: round(float(np.median([r[k] for r in rows])), 2) for k in rows[0]},
        "p95_ms": {k: round(float(np.percentile([r[k] for r in rows], 95)), 2) for k in rows[0]},
    }
    write_json(MODELS / "runtime.json", result)
    print(result)
