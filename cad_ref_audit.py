"""Classify actual compact-decoder proposals against static facts and separately against task intent."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import torch

from cad_ref_compiler import ReferenceCompiler
from workflow_evaluate import hashed_rows
from workflow_proposal_pool import canonical_action, generate_pool
from workflow_runtime import WorkflowPredictor


REFERENCE_CODES = {
    "CROSSING",
    "COMMITTED_CROSSING",
    "BORE_DEPENDENCY",
    "DISTINCT_REFERENCES",
    "REFERENCE_SYNTAX",
    "UNBOUND_SYMBOL",
    "OPERAND_TYPE",
}


def classify(row, packet, compiler):
    decision = compiler.check(packet)
    tokens = packet["tokens"]
    target = row["target"]
    if decision["status"] == "reject":
        category = (
            "hard_reference"
            if decision["code"] in REFERENCE_CODES
            else "nonreference_syntax_or_end"
        )
    elif decision["status"] == "unknown":
        category = "outside_static_scope"
    elif canonical_action(tokens) == canonical_action(target):
        category = "reference_continuation_matches"
    elif tokens[:1] != target[:1]:
        category = "different_operation"
    elif tokens[0] in ("OP.locate_crossing", "OP.inspect_route"):
        # Both are statically admissible ways of addressing observed objects. The
        # held-out work order picks the service/member; target is consulted only here.
        category = "legal_reference_wrong_requested_service_or_host"
    elif tokens[0] == "OP.name_load_region":
        ctx = row["context"]
        state = ctx[ctx.index("KERNEL") + 1 : ctx.index("HISTORY")]
        ports = {
            state[i + 1]
            for i, tag in enumerate(state[:-1])
            if tag in ("REGION.inlet", "REGION.outlet")
        }
        category = (
            "legal_reference_wrong_requested_port"
            if tokens[1] in ports and target[1] in ports
            else "other_mismatch_requires_evidence"
        )
    else:
        category = "other_mismatch_requires_evidence"
    return category, decision


def run(args):
    sampling = json.loads((args.prior / "sampling.json").read_bytes())
    previous = sampling["models"]["compact"]
    recorded = sha256()
    rows = list(hashed_rows(args.prior / "compact-pools.jsonl", recorded))
    if recorded.hexdigest() != previous["pools_sha256"] or any(
        r["checkpoint_sha256"] != previous["checkpoint_sha256"] for r in rows
    ):
        raise ValueError(
            "Archived compact-model packets differ from the sampling receipt"
        )
    export = json.loads(args.int8_receipt.read_bytes())
    with args.checkpoint.open("rb") as stream:
        checkpoint = file_digest(stream, "sha256").hexdigest()
        if (
            checkpoint != export["standalone_sha256"]
            or export["source_sha256"] != previous["checkpoint_sha256"]
            or export["format"] != "workflow-decoder-dynamic-qint8/1"
        ):
            raise ValueError(
                "CPU weights and archived compact weights must share the verified INT8 export receipt"
            )
        stream.seek(0)
        engine = WorkflowPredictor.load(stream, "cpu")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    results = {}
    for source in ("recorded_compact_gpu", "resampled_compact_cpu_int8"):
        counts, distinct, examples, correct_hard = (
            defaultdict(Counter),
            Counter(),
            {},
            [],
        )
        path = args.out / (source + ".jsonl")
        with path.open("w", encoding="utf8") as out:
            for i, row in enumerate(rows):
                compiler = ReferenceCompiler(
                    row["context"], bore_rule=row["domain"] == "penetration"
                )
                if (
                    row["domain"] in ("penetration", "assembly", "cae_prep")
                    and compiler.check({"tokens": row["target"], "ended": True})[
                        "status"
                    ]
                    != "ok"
                ):
                    correct_hard.append(row["prefix_id"])
                packets = (
                    row["packets"]
                    if source == "recorded_compact_gpu"
                    else generate_pool(
                        engine,
                        row["context"],
                        draws=sampling["draws"],
                        temperatures=sampling["temperatures"],
                        seed=sampling["seed"] + i * sampling["draws"],
                        batch_size=sampling["batch_size"],
                    )["packets"]
                )
                keys = set()
                for p in packets:
                    category, decision = classify(row, p, compiler)
                    counts[row["domain"]][category] += 1
                    key = (p["ended"], canonical_action(p["tokens"]))
                    if key not in keys:
                        distinct[category] += 1
                        keys.add(key)
                    receipt = dict(
                        prefix_id=row["prefix_id"],
                        domain=row["domain"],
                        family=row["family"],
                        packet=p,
                        target=row["target"],
                        category=category,
                        diagnostic=decision,
                    )
                    print(json.dumps(receipt, ensure_ascii=False), file=out)
                    examples.setdefault(category, receipt)
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        results[source] = dict(
            by_domain=counts,
            distinct_within_prefix=distinct,
            examples=examples,
            raw_sha256=digest,
            correct_targets_blocked_or_unknown=correct_hard,
        )
    live_path = args.prior / "native-pilot/semantic-live.json"
    raw = live_path.read_bytes()
    live = json.loads(raw)
    if any(
        r["model"] == "compact"
        and r["checkpoint_sha256"] != previous["checkpoint_sha256"]
        for r in live["results"]
    ):
        raise ValueError("The native paired briefs used different compact weights")
    # Use one compact object-focus pool per geometry with both native-passing
    # effects. Each of its two briefs evaluates the same proposed first choice.
    trials = [
        dict(
            fixture=r["fixture"],
            brief=b["brief"],
            selected_effect=b["local"],
            intent_correct=b["local_correct"],
        )
        for r in live["results"]
        if r["model"] == "compact" and r["mode"] == "object_focus"
        for b in r["briefs"]
        if b["local"] in r["effect_frequencies"] and r["distinct_physical_effects"] >= 2
    ]
    report = dict(
        sources=results,
        archived_pool_sha256=recorded.hexdigest(),
        cpu_checkpoint_sha256=checkpoint,
        native_paired_briefs=trials,
        native_report_sha256=sha256(raw).hexdigest(),
        scope="Raw draws counted including duplicates and incomplete actions. Separate unique counts within each prefix. Public and Fusion cases have no registered static schema. A different operation or a mismatch with the author continuation is not automatically an invalid design; residual cases require kernel or semantic evidence. Native paired briefs describe valid openings chosen against a work-order priority.",
    )
    (args.out / "taxonomy.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    for source, result in results.items():
        totals = Counter()
        for counts in result["by_domain"].values():
            totals.update(counts)
        print(
            source,
            totals,
            result["distinct_within_prefix"],
            "target conflicts",
            len(result["correct_targets_blocked_or_unknown"]),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior", type=Path, default=Path("out/workflow-diversity"))
    cli.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("out/workflow-decoder/compact-cpu-int8.pt"),
    )
    cli.add_argument(
        "--int8-receipt",
        type=Path,
        default=Path("out/workflow-decoder/int8-export.json"),
    )
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
