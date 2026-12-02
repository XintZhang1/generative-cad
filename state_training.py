"""Supervised next-operation training from symbolic snapshots of executed prefixes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from isolated_gate import stop_worker


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / ".cad" / "kernel-learning"


def jobs(corpus, limits):
    rows = sorted(
        (json.loads(line) for line in corpus.open(encoding="utf8")),
        key=lambda r: r["signature"],
    )
    counts = Counter()
    for row in rows:
        split, doc = row["split"], row["document"]
        if counts[split] >= limits[split]:
            continue
        counts[split] += 1
        history = doc["history"]
        rng = random.Random(row["signature"])
        for stop in sorted(
            rng.sample(range(1, len(history) + 1), min(3, len(history)))
        ):
            prefix = {**doc, "history": history[:stop]}
            if stop != len(history):
                prefix.pop("result", None)
            yield {
                "id": row["signature"] + "." + str(stop),
                "split": split,
                "doc": prefix,
                "label": history[stop]["op"] if stop < len(history) else "FINISH",
            }


def worker(queue, folder):
    from cad_sequence import replay, symbolic_view
    from sequence_model import encode
    from kernel_tokens import contract_hash

    contract = contract_hash()
    rows = json.loads(queue.read_text(encoding="utf8"))
    with (folder / "output.jsonl").open("a", encoding="utf8") as output:
        for row in rows:
            (folder / "active").write_text(row["id"], encoding="ascii")
            result = {k: row[k] for k in ("id", "split", "label")}
            result["contract"] = contract
            try:
                execution = replay(row["doc"])
                result.update(
                    state=execution.kernel_tokens,
                    prefix=encode(symbolic_view(execution.document)),
                )
            except (RuntimeError, ValueError, TypeError) as exc:
                result["excluded"] = getattr(exc, "status", type(exc).__name__)
            output.write(json.dumps(result, separators=(",", ":")) + "\n")
            output.flush()


def collect(corpus, out, limits):
    out.mkdir(parents=True, exist_ok=True)
    rows = list(jobs(corpus, limits))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        log = folder / "output.jsonl"
        log.touch()
        while rows:
            queue = folder / "queue.json"
            queue.write_text(json.dumps(rows), encoding="utf8")
            (folder / "active").unlink(missing_ok=True)
            with subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "worker",
                    "--queue",
                    str(queue),
                    "--out",
                    str(folder),
                ],
            ) as process:
                reason = "native_crash"
                seen = None
                start = monotonic()
                while process.poll() is None:
                    sleep(0.25)
                    marker = folder / "active"
                    current = (
                        marker.read_text(encoding="ascii") if marker.exists() else None
                    )
                    if current and current != seen:
                        seen, start = current, monotonic()
                    if monotonic() - start > (30 if seen else 120):
                        reason = "timeout"
                        stop_worker(process)
                        break
                code = -1 if reason == "timeout" else process.returncode
            complete = {
                json.loads(l)["id"] for l in log.read_text(encoding="utf8").splitlines()
            }
            if code:
                active = (folder / "active").read_text(encoding="ascii")
                item = next(
                    (r for r in rows if r["id"] == active and active not in complete),
                    None,
                )
                if item is None or 0 < code < 128:
                    raise RuntimeError(
                        "State collection worker failed outside a native case."
                    )
                with log.open("a", encoding="utf8") as output:
                    output.write(
                        json.dumps(
                            {
                                **{k: item[k] for k in ("id", "split", "label")},
                                "excluded": reason,
                            }
                        )
                        + "\n"
                    )
                complete.add(active)
            remaining = [r for r in rows if r["id"] not in complete]
            if not code and remaining:
                raise RuntimeError("Incomplete prefix collection.")
            rows = remaining
        log.replace(out / "prefixes.jsonl")


def train(folder, destination, corpus=ROOT / "data/zero-to-cad/cases.jsonl"):
    import torch
    from sequence_model import CONTEXT, STOP, SequencePolicy, StateEmbedding, vocabulary
    from kernel_tokens import SCHEMA, contract_hash

    torch.manual_seed(731)
    rng = random.Random(731)
    policy = SequencePolicy(use_kernel=False)
    model = policy.model.requires_grad_(False)
    device = model.word.weight.device
    commands = [op for op in [*vocabulary(), STOP] if "OP." + op in model.lookup]
    ids = [model.lookup["OP." + op] for op in commands]
    rows = [
        json.loads(l)
        for l in (folder / "prefixes.jsonl").read_text(encoding="utf8").splitlines()
    ]
    if any(r.get("contract") != contract_hash() for r in rows if "state" in r):
        raise ValueError(
            "Collect prefixes again for the current kernel observation schema."
        )
    sets = {
        s: [
            (model.ids(r["prefix"][-CONTEXT:]), r["state"], commands.index(r["label"]))
            for r in rows
            if r["split"] == s and "state" in r and r["label"] in commands
        ]
        for s in ("train", "val", "test")
    }
    tokens = sorted(
        {t for _, state, _ in sets["train"] for t in state} | {"STATE.UNSEEN"}
    )
    state = StateEmbedding(tokens, model.word.embedding_dim).to(device)

    def logits(batch, mode, strength=1.0):
        n = max(len(x) for x, _, _ in batch)
        x = torch.tensor([x + [0] * (n - len(x)) for x, _, _ in batch], device=device)
        removed = (
            (mode + ".", "EDGE.")
            if mode in ("CONTACT", "TRACE", "TOL")
            else (mode + ".",)
        )
        states = [
            s
            if mode in ("full", "history")
            else [t for t in s if not t.startswith(removed)]
            for _, s, _ in batch
        ]
        embed = state(states) * strength if mode != "history" else None
        out = model(x, embed)[torch.arange(len(x), device=device), x.ne(0).sum(1) - 1][
            :, ids
        ]
        return out, torch.tensor([y for _, _, y in batch], device=device)

    @torch.inference_mode()
    def evaluate(data, mode, strength=1.0, eligible=None):
        loss, top1, top3, covered = 0.0, 0, 0, 0
        for start in range(0, len(data), 24):
            out, y = logits(data[start : start + 24], mode, strength)
            if eligible is not None:
                mask = torch.zeros_like(out, dtype=torch.bool)
                for i, choices in enumerate(eligible[start : start + len(y)]):
                    mask[i, choices] = True
                available = mask.gather(1, y[:, None]).flatten()
                out = out.masked_fill(~mask, -torch.inf)[available]
                y = y[available]
            covered += len(y)
            if not len(y):
                continue
            top = out.topk(3).indices
            loss += float(torch.nn.functional.cross_entropy(out, y, reduction="sum"))
            top1 += int((top[:, 0] == y).sum())
            top3 += int((top == y[:, None]).any(1).sum())
        result = {
            "n": len(data),
            "top1": top1,
            "top3": top3,
            "nll": loss / covered if covered else None,
        }
        if eligible is not None:
            result.update(
                eligible_labels=covered, unavailable_labels=len(data) - covered
            )
        return result

    opt = torch.optim.AdamW(state.parameters(), lr=0.001)
    baseline = evaluate(sets["val"], "history")
    best_score = baseline["nll"]
    best = state.word.weight.detach().clone()
    best_epoch = 0
    best_strength = 0.0
    calibration = []
    for epoch in range(1, 9):
        rng.shuffle(sets["train"])
        for start in range(0, len(sets["train"]), 24):
            out, y = logits(sets["train"][start : start + 24], "full")
            loss = torch.nn.functional.cross_entropy(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        for strength in (0.125, 0.25, 0.5, 1.0):
            valid = evaluate(sets["val"], "full", strength)
            calibration.append(
                [epoch, strength, valid["nll"], valid["top1"], valid["top3"]]
            )
            if (
                valid["nll"] < best_score
                and valid["top1"] >= baseline["top1"]
                and valid["top3"] >= baseline["top3"]
            ):
                best_score, best_epoch, best_strength = valid["nll"], epoch, strength
                best = state.word.weight.detach().clone() * strength
    with torch.no_grad():
        state.word.weight.copy_(best)
    report = {
        "schema": SCHEMA,
        "eligible_prefixes": {s: len(rs) for s, rs in sets.items()},
        "excluded": dict(Counter(r["excluded"] for r in rows if "excluded" in r)),
        "selected_epoch": best_epoch,
        "selected_strength": best_strength,
        "validation_grid_epoch_strength_nll_top1_top3": calibration,
        "validation": {"history": baseline, "full": evaluate(sets["val"], "full")},
        "held_out": {
            m: evaluate(sets["test"], m)
            for m in ("history", "full", "TRACE", "DIM", "CONTACT", "CONSTRAINT")
        },
        "base_sha256": sha256((ROOT / "models/sequence.pt").read_bytes()).hexdigest(),
        "corpus_sha256": sha256((folder / "prefixes.jsonl").read_bytes()).hexdigest(),
    }
    from cad_sequence import symbolic_view
    from sequence_model import encode

    programs = {
        r["signature"]: r["document"]
        for r in (json.loads(line) for line in corpus.open(encoding="utf8"))
        if r["split"] == "test"
    }
    indices = {op: i for i, op in enumerate(commands)}
    eligible = []
    for r in rows:
        if r["split"] != "test" or "state" not in r or r["label"] not in indices:
            continue
        case, at = r["id"].rsplit(".", 1)
        source = programs[case]
        doc = {**source, "history": source["history"][: int(at)]}
        if int(at) != len(source["history"]):
            doc.pop("result", None)
        if encode(symbolic_view(doc)) != r["prefix"]:
            raise ValueError("Frozen history no longer matches the eligibility corpus.")
        signals = r["state"]
        if "TARGET.Workplane" in signals:
            family = "Workplane"
        elif "TARGET.Sketch" in signals:
            family = "Sketch"
        elif "TARGET.OTHER" in signals:
            family = None
        elif any(
            "TARGET." + s in signals
            for s in (
                "Shape",
                "Compound",
                "CompSolid",
                "Solid",
                "Shell",
                "Face",
                "Wire",
                "Edge",
                "Vertex",
            )
        ):
            family = "Shape"
        else:
            raise ValueError("Receiver family missing from the frozen state.")
        eligible.append([indices[op] for op in policy.choices(doc, family, signals)])
    report["runtime_eligible"] = {
        m: evaluate(sets["test"], m, eligible=eligible) for m in ("history", "full")
    }

    def holds(pair):
        before, after = pair["history"], pair["full"]
        return (
            after["nll"] is not None
            and after["nll"] <= before["nll"]
            and all(after[k] >= before[k] for k in ("top1", "top3"))
        )

    report["meets_ranking_gate"] = bool(
        best_epoch and holds(report["held_out"]) and holds(report["runtime_eligible"])
    )
    destination.mkdir(exist_ok=True, parents=True)
    torch.save(
        {
            "schema": SCHEMA,
            "contract_sha256": contract_hash(),
            "base_sha256": report["base_sha256"],
            "tokens": tokens,
            "trained": best_epoch > 0,
            "meets_ranking_gate": report["meets_ranking_gate"],
            "weights": state.cpu().state_dict(),
        },
        destination / "kernel_state.pt",
    )
    (destination / "kernel_training.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "worker", "train"))
    parser.add_argument(
        "--corpus", type=Path, default=ROOT / "data/zero-to-cad/cases.jsonl"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--queue", type=Path)
    parser.add_argument(
        "--sizes",
        nargs=3,
        type=int,
        default=[180, 80, 120],
        metavar=("TRAIN", "VAL", "TEST"),
    )
    a = parser.parse_args()
    if a.action == "collect":
        collect(a.corpus, a.out, dict(zip(("train", "val", "test"), a.sizes)))
    elif a.action == "worker":
        worker(a.queue, a.out)
    else:
        train(a.out, a.models, a.corpus)
