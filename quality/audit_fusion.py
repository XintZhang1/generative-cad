"""Audit authored reference lifetimes in the official Fusion 360 Gallery reconstruction archive."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


SOURCE = "https://fusion-360-gallery-dataset.s3-us-west-2.amazonaws.com/reconstruction/r1.0.1/r1.0.1.zip"
SHA256 = "485601de3d23e25a5d63a75588ca780fa7881d7a0bea1ab6c24dbcefa57ad5c9"


def audit(doc):
    entities = doc["entities"]
    timeline = {r["index"]: r["entity"] for r in doc["timeline"]}
    introduced = {k: i for i, k in timeline.items()}
    seq = doc["sequence"]
    findings, operations = Counter(), Counter()
    for i, step in enumerate(seq):
        ref, stage = step["entity"], step["timeline"]
        if step["index"] != i:
            findings["nonconsecutive_index"] += 1
        if ref not in entities or timeline.get(stage) != ref:
            findings["entity_outside_timeline_stage"] += 1
            continue
        entity = entities[ref]
        if step["type"] == "Sketch" and "curve" in step and step["curve"] not in entity["curves"]:
            findings["unknown_sketch_curve"] += 1
        elif step["type"] == "ExtrudeFeature":
            operations[entity["operation"]] += 1
            for profile in entity["profiles"]:
                sketch = profile["sketch"]
                if sketch not in entities or entities[sketch].get("type") != "Sketch":
                    findings["unknown_profile_sketch"] += 1
                elif introduced.get(sketch, stage) >= stage:
                    findings["profile_not_introduced_before_extrude"] += 1
                elif profile["profile"] not in entities[sketch]["profiles"]:
                    findings["unknown_profile_in_sketch"] += 1
    return findings, operations, len(seq)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.archive.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the official r1.0.1 ZIP.")
    findings, operations, per_split = Counter(), Counter(), {}
    first_examples = {}
    design_count = steps = paired_step_files = 0
    with ZipFile(args.archive) as z:
        files = set(z.namelist())
        splits = json.loads(z.read("r1.0.1/train_test.json"))
        for split, ids in splits.items():
            clean = 0
            for key in ids:
                path = PurePosixPath("r1.0.1/reconstruction") / (key + ".json")
                doc = json.loads(z.read(str(path)))
                errors, counts, n = audit(doc)
                findings.update(errors)
                operations.update(counts)
                steps += n
                design_count += 1
                clean += not errors
                paired_step_files += str(path.with_suffix(".step")) in files
                for code in errors:
                    first_examples.setdefault(code, key)
            per_split[split] = {"designs": len(ids), "passed_all_reference_checks": clean}
    result = {"source": SOURCE, "sha256": SHA256, "archive_bytes": args.archive.stat().st_size,
              "designs": design_count, "sequence_rows": steps, "with_paired_final_STEP": paired_step_files,
              "split": per_split, "extrude_operations": dict(operations), "reference_findings": dict(findings),
              "first_example_per_finding": first_examples, "provider_calls": 0,
              "scope": "Static original reference and timeline checks. No OCCT replay or generated completions in these counts."}
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8", newline="\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
