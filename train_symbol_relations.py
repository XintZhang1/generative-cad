"""Family-disjoint, paired native CAD supervision for symbolic relation pointers."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import torch

from cad_sequence import DIALECT, replay
from command_lm import device_for_run
from relation_runtime import (
    accept_relation,
    branch_for,
    can_apply,
    conditioned_brief,
    interpret_task,
    load_pointer,
    seat,
    sources_for,
)
from sequence_corpus import CORPUS, REVISION
from symbol_pointer import (
    OPS,
    RelationPointer,
    collate,
    expressions,
    inputs,
    prefix_tokens,
)


ROOT = Path(__file__).resolve().parent
ROLES = ("下管座", "检具座")
MEASURES = ("diameter", "radius", "slot_length")
BRIEFS = (
    "自行车转接板的配合尺寸跟随{}的贯通孔。",
    "加工这块板时，以{}的通孔为尺寸基准。",
    "将尺寸关联到{}，对准可以穿过的安装孔。",
)
INDEPENDENT = ("该尺寸独立设计，待用户赋值。", "留作自由尺寸，由设计人员另行确定。")
TRAIN_LINK = BRIEFS + (
    "更换{}后，希望新件的安装尺寸也联动变化。",
    "请复用{}上可以穿透的孔，驱动转接板的开口。",
    "{}是配合件，位置和开口要随它改款。",
    "我在做自行车附件，选{}作为配合基准，让尺寸同步更新。",
)
TRAIN_FREE = INDEPENDENT + (
    "{}在附近，但孔宽由用户独立确定。",
    "不要让尺寸跟随{}，保持独立。",
    "仅参考{}的位置，开口尺寸另行给定。",
    "请勿关联{}，设计师以后会自行定尺寸。",
    "周围放着{}，先不建立尺寸关系。",
)
LANGUAGE_LINK = (
    "更换{}时，让板上的配合开口跟着它的通孔变化。",
    "附件的开口大小取自{}，孔要打穿。",
    "请让零件适配{}的通孔，随后上游改版也要联动。",
    "这个安装尺寸以{}为准，需要同步修改。",
    "新板上要给{}留贯穿的配合位置，设计改款时两者须联动。",
)
LANGUAGE_FREE = (
    "{}只在旁边作位置参照，板上的尺寸单独给定。",
    "即便更换{}也请保留自己的开口尺寸。",
    "要做自行车转接板，配合哪一座尚未确定。",
    "这个尺寸先留空，设计师以后填。",
    "{}只用来展示安装位置，开口大小由零件图另定。",
)


def event(name, op, on=None, *args):
    return {
        "id": name,
        "op": op,
        **({"on": on} if on else {}),
        **({"args": list(args)} if args else {}),
    }


def blank(length, width, height):
    return [
        event("xy", "Workplane", None, "XY"),
        event("outline", "rect", "xy", length, width),
        event("plate", "extrude", "outline", height),
        event("top", "faces", "plate", ">Z"),
        event("layout", "workplane", "top"),
    ]


def family(seed, state):
    rng = random.Random(seed)
    dims = {}

    def dimension(value):
        name = "p" + str(rng.randrange(10**9))
        dims[name] = value
        return "$" + name

    length, width = (
        dimension(rng.uniform(0.065, 0.095)),
        dimension(rng.uniform(0.026, 0.045)),
    )
    wall = rng.uniform(0.005, 0.014)
    thickness = dimension(wall)
    target, slot_width = dimension(None), dimension(None)
    history = blank(length, width, thickness)
    refs = []
    for role in ROLES:
        winner = rng.randrange(2) ^ state
        for index in range(2):
            diameter = rng.uniform(0.0036, 0.008)
            measure = rng.choice(("diameter", "radius"))
            symbol = dimension(diameter if measure == "diameter" else diameter / 2)
            depth = dimension(wall * (1.35 if index == winner else 0.6))
            events = list(history)
            if measure == "radius":
                events += [
                    event("rim", "circle", "layout", symbol),
                    event("cut", "cutBlind", "rim", "-" + depth),
                ]
            else:
                events += [event("cut", "hole", "layout", symbol, depth)]
            refs.append(
                (
                    {"role": role, "history": events, "feature": "cut"},
                    (role, measure, index == winner),
                )
            )
        refs.append(
            (
                {"role": role, "travel": dimension(rng.uniform(0.003, 0.013))},
                (role, "travel", False),
            )
        )
    rng.shuffle(refs)
    doc = dict(
        dialect=DIALECT,
        units="m",
        history=history,
        bindings=dims,
        quantities=dict.fromkeys(dims, "length"),
        relations={},
        symbol_sources=[spec for spec, _ in refs],
    )
    return doc, [meta for _, meta in refs], target, slot_width


def request(measure, target, width):
    if measure == "diameter":
        events = [event("fit_hole", "hole", "layout", target)]
    else:
        op = "circle" if measure == "radius" else "slot2D"
        args = [target] if measure == "radius" else [target, width]
        events = [
            event("fit_outline", op, "layout", *args),
            event("fit_cut", "cutThruAll", "fit_outline"),
        ]
    return {"target": target, "measure": measure, "events": events}


def label_for(metadata, role, measure):
    if role is None:
        return (0, -1, -1)
    first = next(i for i, (r, _, winner) in enumerate(metadata) if r == role and winner)
    source = metadata[first][1]
    if measure == "slot_length":
        second = next(
            i for i, (r, m, _) in enumerate(metadata) if r == role and m == "travel"
        )
        return 4 if source == "diameter" else 5, first, second
    return (1 if source == measure else 2 if measure == "radius" else 3), first, -1


def brief(seed, role, measure, phrases):
    index = seed + MEASURES.index(measure)
    templates = phrases[0] if role else phrases[1]
    return templates[index % len(templates)].format(
        role or ROLES[(index // len(templates)) % 2]
    )


def collect(families, phrases):
    rows = []
    for seed in families:
        for state in (0, 1):
            doc, meta, _, _ = family(seed, state)
            prefix, kernel = prefix_tokens(doc), replay(doc).kernel_tokens
            sources = sources_for(doc)
            for actual, (_, measure, through) in zip(sources, meta):
                if actual["measure"] != measure or (
                    measure != "travel" and (actual["observed"] == "through") != through
                ):
                    raise ValueError(
                        "Native fixture does not realize the independent design label."
                    )
            for role in (*ROLES, None):
                for measure in MEASURES:
                    choices = expressions(sources, measure)
                    gold = label_for(meta, role, measure)
                    rows.append(
                        dict(
                            seed=seed,
                            state=state,
                            role=role,
                            measure=measure,
                            brief=brief(seed, role, measure, phrases),
                            prefix=prefix,
                            kernel=kernel,
                            sources=sources,
                            choices=choices,
                            label=choices.index(gold),
                        )
                    )
    return rows


def tokens(row, kernel=True, task=True):
    return (
        *inputs(
            row["prefix"],
            row["brief"],
            row["measure"],
            row["sources"],
            row["kernel"],
            use_kernel=kernel,
            use_task=task,
        ),
        row["choices"],
    )


def batch(rows, model, device, kernel=True, task=True):
    return collate([tokens(r, kernel, task) for r in rows], model.lookup, device)


@torch.inference_mode()
def probabilities(model, tensors):
    model.eval()
    return torch.cat(
        [
            model(*(v[i : i + 64] for v in tensors)).softmax(1)
            for i in range(0, tensors[0].size(0), 64)
        ]
    )


def predictions(model, tensors):
    return probabilities(model, tensors).argmax(1).tolist()


def native_audit(rows, estimates):
    import cadquery as cq
    import numpy as np
    from assembly_constraints import opening
    from local_topology import GEOMETRIC_MM, MM_PER_M

    counts = Counter()
    confidence, prediction = estimates.max(1)
    for r, p, magnitude in zip(rows, prediction.tolist(), confidence.tolist()):
        sources, measure = r["sources"], r["measure"]
        candidate = r["choices"][p]
        wanted = r["choices"][r["label"]]
        if not candidate[0] or not can_apply(
            sources, measure, r["brief"], candidate, magnitude, r.get("semantic")
        ):
            counts["requested_link_deferred" if wanted[0] else "correctly_free"] += 1
            continue
        counts["links_proposed"] += 1
        counts["exact_symbol_graphs"] += candidate == wanted
        doc, _, target, width = family(r["seed"], r["state"])
        doc["relation_request"] = request(measure, target, width)
        branch = branch_for(doc, sources, candidate)
        native = replay(accept_relation(doc, branch))
        solid = cq.Shape.cast(native.shape)
        aperture = opening(seat(solid).innerWires()[0])
        counts["valid_solids"] += solid.isValid() and len(solid.Solids()) == 1
        if not wanted[0]:
            counts["linked_despite_independent_intent"] += 1
            continue
        src = sources[wanted[1]]
        diameter = (
            doc["bindings"][src["name"]]
            * MM_PER_M
            * (2 if src["measure"] == "radius" else 1)
        )
        travel = (
            doc["bindings"][sources[wanted[2]]["name"]] * MM_PER_M
            if wanted[2] >= 0
            else 0
        )
        if (
            abs(aperture.radius * 2 - diameter) <= GEOMETRIC_MM
            and abs(np.linalg.norm(aperture.spine) - travel) <= GEOMETRIC_MM
        ):
            counts["final_opening_matches_task"] += 1
    return {"cases": len(rows), **counts}


def scores(rows, predicted):
    correct = [x == r["label"] for r, x in zip(rows, predicted)]
    groups = defaultdict(list)
    paired = {}
    for r, ok in zip(rows, correct):
        op = r["choices"][r["label"]][0]
        groups[OPS[op]].append(ok)
        paired[(r["seed"], r["state"], r["role"], r["measure"])] = ok
    geometry, semantics = [], []
    for (seed, state, role, measure), ok in paired.items():
        if role and state == 0:
            geometry.append(ok and paired[seed, 1, role, measure])
        if role == ROLES[0]:
            semantics.append(ok and paired[seed, state, ROLES[1], measure])

    def counts(values):
        return {"correct": sum(values), "total": len(values)}

    return {
        **counts(correct),
        "both_geometry_counterparts_correct": counts(geometry),
        "both_task_counterparts_correct": counts(semantics),
        "by_expression": {k: counts(v) for k, v in sorted(groups.items())},
    }


def public_edges():
    path = CORPUS / "cases.jsonl"
    if not path.is_file():
        return None
    counts = defaultdict(Counter)
    docs = Counter()
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        rel = row["document"]["relations"]
        if rel:
            docs[row["split"]] += 1
            counts[row["split"]].update(v["kind"] for v in rel.values())
    return {
        "source": "ADSKAILab/Zero-To-CAD-1m",
        "revision": REVISION,
        "documents_with_arithmetic": docs,
        "author_arithmetic": counts,
        "used_to_train_this_pointer": False,
    }


def semantic_audit(args):
    from concurrent.futures import ThreadPoolExecutor
    from deepseek_api import DeepSeek, FAMILY, EFFORT

    rows = collect(range(7300, 7316), (LANGUAGE_LINK, LANGUAGE_FREE))
    texts = sorted({r["brief"] for r in rows})

    def ask(text):
        return interpret_task(DeepSeek(), args.semantic_audit, text, ROLES)

    with ThreadPoolExecutor(max_workers=3) as workers:
        decisions = dict(zip(texts, workers.map(ask, texts)))
    for r in rows:
        decision = decisions[r["brief"]]
        r.update(brief=conditioned_brief(r["brief"], decision), semantic=decision)
    model = load_pointer(args.model_dir)
    results = probabilities(model, batch(rows, model, "cpu"))
    report = {
        "model": FAMILY,
        "effort": EFFORT[args.semantic_audit],
        "dataset": "Same 16 withheld design families and ten withheld phrase templates as unseen_phrasings.",
        "distinct_requests": len(decisions),
        "interpretations": decisions,
        "raw": scores(rows, results.argmax(1).tolist()),
        "native": native_audit(rows, results),
    }
    path = args.audit.with_name("symbol_relation_semantics.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(report["native"], flush=True)


def run(args):
    torch.manual_seed(401)
    device = device_for_run()
    splits = {
        "train": range(4000, 4048),
        "validation": range(5100, 5110),
        "test": range(6200, 6216),
    }
    data = {}
    for name, families in splits.items():
        data[name] = collect(
            families,
            (BRIEFS, INDEPENDENT) if name == "test" else (TRAIN_LINK, TRAIN_FREE),
        )
        print(name, len(data[name]), flush=True)
    vocab = set()
    for r in data["train"]:
        seq, bank, _ = tokens(r)
        vocab.update(seq)
        for item in bank:
            vocab.update(item)
    model = RelationPointer(["<pad>", "<unk>", *sorted(vocab)]).to(device)
    train = data["train"]
    modalities = ((True, True), (False, True), (True, False), (False, False))
    views = [batch(train, model, device, *flags) for flags in modalities]
    validation = batch(data["validation"], model, device)
    gold = torch.tensor([r["label"] for r in train], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    rng = random.Random(401)
    best, best_step, checkpoint = -1, 0, None
    for step in range(1, args.steps + 1):
        model.train()
        batch_index = torch.randint(len(train), (48,), device=device)
        subset = views[rng.choices(range(4), weights=(0.76, 0.10, 0.10, 0.04))[0]]
        logits = model(*(v.index_select(0, batch_index) for v in subset))
        loss = torch.nn.functional.cross_entropy(logits, gold[batch_index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == args.steps:
            correct = sum(
                x == r["label"]
                for x, r in zip(predictions(model, validation), data["validation"])
            )
            if correct > best:
                best, best_step = correct, step
                checkpoint = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
    model.load_state_dict(checkpoint)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": checkpoint, "vocab": model.vocab},
        args.model_dir / "symbol_relations.pt",
    )
    test = data["test"]
    results = {
        name: scores(test, predictions(model, batch(test, model, device, *flags)))
        for name, flags in zip(
            ("full", "without_kernel", "without_task", "without_both"), modalities
        )
    }
    extra = collect(range(7300, 7316), (LANGUAGE_LINK, LANGUAGE_FREE))
    estimates = probabilities(model, batch(extra, model, device))
    report = {
        "supervision": "Generated reference plate families. Operator supplies source roles. Native geometry is checked independently of the design labels.",
        "metric": "Raw top-1 expression plus every operand with source order shuffled. Computed before admission or native masks.",
        "families": {k: len(v) for k, v in splits.items()},
        "cases": {k: len(v) for k, v in data.items()},
        "best_validation": {
            "step": best_step,
            "correct": best,
            "total": len(data["validation"]),
        },
        "test": results,
        "unseen_phrasings": {
            "families": 16,
            "distinct_link_phrases": len(LANGUAGE_LINK),
            "distinct_free_phrases": len(LANGUAGE_FREE),
            "raw": scores(extra, estimates.argmax(1).tolist()),
            "native": native_audit(extra, estimates),
        },
        "public_program_audit": public_edges(),
        "training_seed": 401,
        "optimizer_steps": args.steps,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(
        json.dumps({k: (v["correct"], v["total"]) for k, v in results.items()}),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--semantic-audit",
        choices=("assist", "teacher"),
        help="Evaluate the installed pointer with live DeepSeek role interpretations.",
    )
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--audit", type=Path, default=ROOT / "quality" / "symbol_relation_audit.json"
    )
    args = parser.parse_args()
    if args.semantic_audit:
        semantic_audit(args)
    else:
        run(args)
