"""Paired, held-out part bootstrap for native author-operation prediction."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from cad_sequence import symbolic_view, vocabulary
from command_lm import CommandGPT, CONTEXT
from sequence_model import STOP, encode
from workflow_corpus import DEFAULT, ROOT, digest, observed
from workflow_evaluate import prefix_id, read_hashed_rows


def align_predictions(folder, rows, corpus_hash, checkpoint_hash):
    report = json.loads((folder / "report.json").read_bytes())
    if report["corpus_sha256"] != corpus_hash or report["quantization"] != "none":
        raise ValueError("Stored predictions use a different corpus or quantization.")
    if report["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("Evaluation report belongs to a different checkpoint.")
    payload = (folder / "predictions.jsonl").read_bytes()
    prediction_hash = sha256(payload).hexdigest()
    if prediction_hash != report.get("predictions_sha256"):
        raise ValueError("Prediction file digest differs from its evaluation report; regenerate predictions.")
    expected = {prefix_id(row): row for row in rows}
    if len(expected) != len(rows):
        raise ValueError("Duplicate corpus prefix identity.")
    values = {}
    for line in BytesIO(payload):
        pred = json.loads(line)
        if pred.get("checkpoint_sha256") != checkpoint_hash:
            raise ValueError("Prediction row belongs to a different checkpoint.")
        if pred["domain"] != "public" or pred["condition"] != "full":
            continue
        key = pred.get("prefix_id")
        if key not in expected or pred.get("corpus_sha256") != corpus_hash:
            raise ValueError("Unknown prefix or corpus identity; regenerate stored predictions.")
        if key in values:
            raise ValueError(f"Duplicate prediction for prefix {key}.")
        row = expected[key]
        if (pred["family"], pred["expected"], pred["source_id"], pred["prefix_length"]) != (
            row["family"], row["target"], row["source_id"], row["prefix_length"]
        ):
            raise ValueError(f"Stored source position, family or target differs for prefix {key}.")
        values[key] = pred["model"][0] if pred["model"] else None
    if expected.keys() != values.keys():
        raise ValueError("Missing public prefix predictions.")
    hits = sum(value == expected[key]["target"][0] for key, value in values.items())
    if (
        hits != report["domains"]["public"]["full"]["operation"]["correct"]
        or hits != report["public_operation_ranking"]["top1"]
    ):
        raise ValueError("Stored raw and reported command hit counts differ.")
    return values, prediction_hash


def paired(a, b, examples, part_ids, resample):
    delta = np.asarray(
        [
            int(e["choices"][a] == e["expected"])
            - int(e["choices"][b] == e["expected"])
            for e in examples
        ]
    )
    blocks = np.bincount(part_ids, weights=delta)
    sizes = np.bincount(part_ids)
    distribution = blocks[resample].sum(axis=1) / sizes[resample].sum(axis=1)
    return dict(
        delta_percentage_points=float(delta.mean() * 100),
        ci95_percentage_points=(
            np.quantile(distribution, [0.025, 0.975]) * 100
        ).tolist(),
        first_only=int((delta == 1).sum()),
        second_only=int((delta == -1).sum()),
    )


@torch.inference_mode()
def evaluate(folder):
    legacy_report = json.loads(
        (ROOT / "quality/recommendation_audit.json").read_bytes()
    )
    raw = ROOT / "data/zero-to-cad/cases.jsonl"
    frozen = ROOT / ".cad/kernel-evidence-v1/prefixes.jsonl"
    weights = ROOT / "models/sequence.pt"
    raw_cases, raw_hash = read_hashed_rows(raw)
    evidence_rows, frozen_hash = read_hashed_rows(frozen)
    legacy_bytes = weights.read_bytes()
    legacy_hash = sha256(legacy_bytes).hexdigest()
    if [raw_hash, frozen_hash, legacy_hash] != [
        legacy_report["corpus_sha256"],
        legacy_report["prefix_file_sha256"],
        legacy_report["weights_sha256"]["sequence.pt"],
    ]:
        raise ValueError("Legacy corpus, frozen prefix evidence or checkpoint changed.")
    corpus = folder / "workflow_rows.jsonl"
    corpus_rows, current_hash = read_hashed_rows(corpus)
    rows = [r for r in corpus_rows if r["split"] == "test" and r["domain"] == "public" and r["audit_public"]]
    del corpus_rows
    variants = {"compact": "compact", "large": "large-pointer"}
    forecasts, checkpoints, receipts = {}, {}, {}
    for name, experiment in variants.items():
        work = "eval-" + experiment
        checkpoints[name] = digest(folder / experiment / "best.pt")
        forecasts[name], prediction_hash = align_predictions(
            folder / work, rows, current_hash, checkpoints[name]
        )
        receipts[name] = {
            "file": f"{work}/predictions.jsonl",
            "sha256": prediction_hash,
            "public_full_prefixes": len(forecasts[name]),
            "identity": "workflow-prefix-v1",
        }
    checkpoints["legacy"] = legacy_hash
    frozen_rows = {
        r["id"]: r for r in evidence_rows if r["split"] == "test" and "state" in r
    }
    source, counts, transitions = {}, Counter(), defaultdict(Counter)
    for item in raw_cases:
        if item["split"] == "test":
            source[item["signature"]] = item
        if item["split"] == "train":
            ops = [e["op"] for e in item["document"]["history"]]
            for previous, nxt in zip(ops, [*ops[1:], STOP]):
                counts[nxt] += 1
                transitions[previous][nxt] += 1
    state = torch.load(BytesIO(legacy_bytes), map_location="cpu", weights_only=True)
    model = CommandGPT(state["vocab"]).eval()
    model.load_state_dict(state["weights"])
    ops = [op for op in [*vocabulary(), STOP] if "OP." + op in model.lookup]
    columns = [model.lookup["OP." + op] for op in ops]
    examples = []
    for row in rows:
        family = row["family"].removeprefix("zero:")
        pos = row["prefix_length"]
        key = f"{family}.{pos}"
        original, evidence = source[family], frozen_rows.pop(key)
        doc = original["document"]
        history = doc["history"]
        prefix = {**doc, "history": history[:pos]}
        if pos < len(history):
            prefix.pop("result", None)
        tokens = encode(symbolic_view(prefix))
        expected = history[pos]["op"] if pos < len(history) else STOP
        if (
            row["source_id"] != original["id"]
            or row["target"] != ["OP." + expected]
            or expected != evidence["label"]
            or tokens != evidence["prefix"]
            or row["context"]
            != observed(["author_continuation"], evidence["state"], tokens)
        ):
            raise ValueError(f"Cannot verify identity of prefix {key}.")
        previous = history[pos - 1]["op"]
        frequency = min(
            ops, key=lambda op: (-transitions[previous][op], -counts[op], op)
        )
        output = model(torch.tensor([model.ids(tokens[-CONTEXT:])]))[0, -1, columns]
        choice = ops[int(output.topk(3).indices[0])]
        record_id = prefix_id(row)
        choices = {k: v[record_id] for k, v in forecasts.items()}
        examples.append(
            dict(
                id=key,
                prefix_id=record_id,
                source_id=row["source_id"],
                part=family,
                expected="OP." + expected,
                choices={
                    **choices,
                    "legacy": "OP." + choice,
                    "frequency": "OP." + frequency,
                },
            )
        )
    if frozen_rows or len(examples) != legacy_report["test_prefixes"]:
        raise ValueError("Paired sample differs from the fixed-prefix benchmark.")
    hits = {
        k: sum(e["choices"][k] == e["expected"] for e in examples)
        for k in examples[0]["choices"]
    }
    if (hits["legacy"], hits["frequency"]) != tuple(
        legacy_report["scores"][k]["top1"] for k in ("history", "previous_op_frequency")
    ):
        raise ValueError("Legacy command hit counts do not reproduce.")
    parts = sorted({e["part"] for e in examples})
    index = {part: i for i, part in enumerate(parts)}
    ids = np.array([index[e["part"]] for e in examples])
    resample = np.random.default_rng(731).integers(len(parts), size=(10000, len(parts)))
    pairs = [
        ("compact", "legacy"),
        ("large", "legacy"),
        ("compact", "frequency"),
        ("large", "frequency"),
        ("compact", "large"),
    ]
    return dict(
        parts=len(parts),
        prefixes=len(examples),
        hits=hits,
        checkpoint_sha256=checkpoints,
        prediction_receipts=receipts,
        workflow_corpus_sha256=current_hash,
        baseline_corpus_sha256=raw_hash,
        frozen_sha256=frozen_hash,
        comparisons={
            a + "_minus_" + b: paired(a, b, examples, ids, resample) for a, b in pairs
        },
        protocol="Raw-first-token hits for compact/large from stored, full-condition CUDA predictions with only reserved output tokens suppressed; "
        "legacy ranks known operation vocabulary, frequency uses training transitions. No CAD replay. "
        "Join by the versioned hash of the observed tokens and source position, verified against the frozen public prefix and corpus hash. "
        "Paired percentile bootstrap draws whole tested parts with "
        "replacement 10000 times, seed 731, weighting by retained prefixes. Not corrected for multiple comparisons. "
        "Source has part signatures; project, original author and generator family were not sampling units.",
        rows=examples,
    )


def unique_inputs(folder, original):
    from workflow_evaluate import selected_tests

    def fingerprint(row):
        return sha256(
            json.dumps(
                row["context"], ensure_ascii=False, separators=(",", ":")
            ).encode()
        ).hexdigest()

    primary_path = folder / "workflow_rows.jsonl"
    supplement_path = folder / "long-rows-extended.jsonl"
    primary, primary_hash = read_hashed_rows(primary_path)
    supplement, supplement_hash = read_hashed_rows(supplement_path)
    if primary_hash != original["workflow_corpus_sha256"]:
        raise ValueError("Sensitivity and paired scores use different primary corpora.")
    training = [r for r in primary + supplement if r["split"] == "train"]
    hashes = {primary_path.name: primary_hash, supplement_path.name: supplement_hash}
    for model in ("large-pointer", "compact"):
        report = json.loads((folder / model / "training.json").read_bytes())
        if (
            report["corpus_sha256"] != hashes[primary_path.name]
            or hashes[supplement_path.name] not in report["extra_sources"].values()
        ):
            raise ValueError("Long or primary source hash changed since training.")
        if report.get("feedback_sha256"):
            feedback = (
                folder / Path(report["config"]["feedback"].replace("\\", "/")).name
            )
            feedback_rows, feedback_hash = read_hashed_rows(feedback)
            if feedback_hash != report["feedback_sha256"]:
                raise ValueError("Additional feedback differs from training manifest.")
            hashes[feedback.name] = report["feedback_sha256"]
            training.extend(feedback_rows)
    if any(r["split"] != "train" for r in training):
        raise ValueError("Unexpected split among training rows.")
    families = {(r["domain"], r["family"]) for r in training}
    contexts = defaultdict(lambda: defaultdict(set))
    for r in training:
        contexts[r["domain"]][fingerprint(r)].add(tuple(r["target"]))

    def overlap(group):
        totals = Counter(rows=0, seen_context=0, seen_context_and_target=0)
        for r in group:
            if (r["domain"], r["family"]) in families:
                raise ValueError("Evaluation family occurred in training.")
            targets = contexts[r["domain"]].get(fingerprint(r), set())
            totals.update(
                rows=1,
                seen_context=int(bool(targets)),
                seen_context_and_target=int(tuple(r["target"]) in targets),
            )
        return dict(totals)

    eval_spec = json.loads((folder / "eval-compact" / "report.json").read_bytes())
    selected = selected_tests(
        primary, eval_spec["held_out_counts"]["fusion"], eval_spec["seed"]
    )
    public = selected["public"]
    groups = {
        "public_fixed": public,
        "primary_fusion_test": [
            r for r in primary if r["domain"] == "fusion" and r["split"] == "test"
        ],
        "primary_fusion_scored": selected["fusion"],
        "long_validation": [r for r in supplement if r["split"] == "val"],
        "long_test": [r for r in supplement if r["split"] == "test"],
    }
    flags = {prefix_id(r): bool(contexts["public"].get(fingerprint(r))) for r in public}
    scored_ids = [e["prefix_id"] for e in original["rows"]]
    if len(flags) != len(public) or len(scored_ids) != len(flags) or set(scored_ids) != set(flags):
        raise ValueError("Frozen prefix identities differ.")
    examples = [e for e in original["rows"] if not flags[e["prefix_id"]]]
    parts = sorted({r["part"] for r in examples})
    idx = {part: i for i, part in enumerate(parts)}
    ids = np.array([idx[e["part"]] for e in examples])
    draws = np.random.default_rng(731).integers(len(parts), size=(10000, len(parts)))
    hits = {
        m: sum(e["choices"][m] == e["expected"] for e in examples)
        for m in examples[0]["choices"]
    }
    pairs = {
        (a, b): paired(a, b, examples, ids, draws)
        for a, b in [
            ("compact", "legacy"),
            ("large", "legacy"),
            ("compact", "frequency"),
            ("large", "frequency"),
            ("compact", "large"),
        ]
    }
    result = dict(
        protocol="Within each source domain, compare exact ordered full TASK/KERNEL/HISTORY token arrays before cropping. "
        "Match against all training rows in the primary corpus, long supplement and the union of recorded feedback for the two evaluated models. "
        "Exclude every fixed public prefix whose input occurs in training regardless of author target. Do not change the original split or train another model. "
        "Score retained prefixes once. Paired 95% percentile intervals in percentage points use 10,000 whole-part bootstrap draws, seed 731.",
        source_sha256=hashes,
        checkpoint_sha256=original["checkpoint_sha256"],
        prediction_receipts=original["prediction_receipts"],
        overlap={name: overlap(group) for name, group in groups.items()},
        unseen_prefixes=len(examples),
        parts=len(parts),
        hits=hits,
        comparisons={a + "_minus_" + b: v for (a, b), v in pairs.items()},
    )
    return result, [
        dict(e, exact_training_input=flags[e["prefix_id"]]) for e in original["rows"]
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=DEFAULT)
    cli.add_argument(
        "--unique-contexts",
        action="store_true",
        help="Run the train/test exact-input overlap sensitivity analysis.",
    )
    cli.add_argument(
        "--summary",
        type=Path,
        help="Optional aggregate output for the sensitivity analysis.",
    )
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(3)
    result = evaluate(args.folder)
    if args.unique_contexts:
        result, flags = unique_inputs(args.folder, result)
        if args.summary:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf8"
            )
        result["rows"] = flags
    if args.out is None:
        args.out = args.folder / (
            "unique-public.json" if args.unique_contexts else "paired-public.json"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k in ("parts", "prefixes", "hits", "comparisons")
            }
        )
    )
