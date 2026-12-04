"""Machine-readable, offline inspection of a Forma CAD workspace."""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA") or Path.home())
        / "FormaCAD"
        / "Workbench",
    )
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    from workbench.operations import SKILL, SKILL_NAME, SKILL_FILES, install

    root = args.workspace / "skills" / SKILL_NAME
    repaired = install(args.workspace)["updated"] if args.repair else []
    missing = [
        rel
        for rel in SKILL_FILES
        if not (root / rel).is_file()
        or (root / rel).read_bytes() != (SKILL / rel).read_bytes()
    ]
    report = args.workspace / "operations.json"
    status = (
        json.loads(report.read_bytes())
        if report.exists()
        else {"stage": "not_configured"}
    )
    print(
        json.dumps(
            {"deployment": status, "skill_drift": missing, "repaired": repaired},
            ensure_ascii=True,
        )
    )
    if missing or status.get("stage") in ("failed", "blocked", "not_configured"):
        return 1
    if status.get("stage") in ("encoding", "predicting", "probing"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
