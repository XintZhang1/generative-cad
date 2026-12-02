from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

import torch
from cad_sequence import (
    CONSTRUCT,
    PLANES,
    SHAPE,
    SKETCH,
    WORKPLANE,
    symbolic_view,
    vocabulary,
    walk,
)
from command_lm import CommandGPT, CONTEXT, MODELS, device_for_run
from sequence_corpus import CORPUS


WEIGHTS = MODELS / "sequence.pt"
TEMPLATES = MODELS / "sequence_templates.json"
STOP = "FINISH"


def flattened(tree):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield str(k)
            yield from flattened(v)
    elif isinstance(tree, list):
        for item in tree:
            yield from flattened(item)
    else:
        yield str(tree)


def encode(view):
    tokens, introduced = ["BEGIN"], set()

    def relation(symbol):
        if symbol in introduced:
            return []
        introduced.add(symbol)
        expr = view["relations"].get(symbol)
        if not expr:
            return ["FREE"]
        out = [expr[0]]
        for arg in expr[1:]:
            out += ["$" + arg, *relation(arg)]
        return out

    for step in view["history"]:
        tokens += ["NEXT", "OP." + step["op"], step.get("on") or "ROOT"]
        for t in flattened([step["args"], step["kwargs"]]):
            tokens.append(t)
            if t.startswith(("$", "-$")):
                tokens.extend(relation(t.split("$")[1]))
    if view.get("result"):
        tokens.extend(["ACTIVE_RESULT", view["result"]])
    return tokens + ["NEXT"]


def argument_paths(tree, path=()):
    if isinstance(tree, (list, dict)):
        for key, v in tree.items() if isinstance(tree, dict) else enumerate(tree):
            yield from argument_paths(v, (*path, key))
    else:
        yield path, tree


def learn_templates(doc, table):
    previous, seen = {}, {}
    for i, op in enumerate(doc["history"]):
        slots, graph = {}, {}

        def symbol(name):
            if name not in slots:
                slot = "S" + str(len(slots))
                slots[name] = slot
                rel = doc["relations"].get(name)
                if name in seen:
                    graph[slot] = {"reuse": seen[name]}
                elif rel:
                    graph[slot] = {
                        "kind": rel["kind"],
                        "args": [symbol(a) for a in rel["args"]],
                    }
                else:
                    graph[slot] = {}
            return slots[name]

        def convert(x):
            if isinstance(x, str) and x.startswith(("$", "-$")):
                return (
                    ("-" if x.startswith("-") else "")
                    + "$"
                    + symbol(x.split("$", 1)[1])
                )
            if isinstance(x, str) and x.startswith("@"):
                return {"prior": previous.get(x[1:])}
            if (
                isinstance(x, str)
                and x not in PLANES
                and x
                not in (
                    "a",
                    "s",
                    "i",
                    "r",
                    "t",
                    "arc",
                    "intersection",
                    "center",
                    "tangent",
                    "frenet",
                    "flat",
                    "intersection",
                    "round",
                    "interpolation",
                    "centerOfMass",
                )
                and not __import__("re").fullmatch(r"[<>|+%-][XYZ]", x)
            ):
                raise ValueError("User text")
            return x

        try:
            template = {
                "args": walk(op.get("args", []), convert),
                "kwargs": walk(op.get("kwargs", {}), convert),
                "symbols": graph,
            }
            parent = previous.get(op.get("on"), "root")
            table[(parent, op["op"])][json.dumps(template, sort_keys=True)] += 1
        except ValueError:
            pass
        for p, x in argument_paths([op.get("args", []), op.get("kwargs", {})]):
            if isinstance(x, str) and x.startswith("$"):
                seen[x[1:]] = [op["op"], p]
        previous[op["id"]] = op["op"]


def train(steps=350):
    rng = random.Random(421)
    torch.manual_seed(421)
    device = device_for_run()
    corpus = [
        json.loads(line) for line in (CORPUS / "cases.jsonl").open(encoding="utf8")
    ]
    table = defaultdict(Counter)
    seqs = defaultdict(list)
    for row in corpus:
        doc = row["document"]
        seqs[row["split"]].append(encode(symbolic_view(doc)) + ["OP." + STOP])
        if row["split"] == "train":
            learn_templates(doc, table)
    vocab = [
        "PAD",
        "UNK",
        *sorted(
            set(t for seq in seqs["train"] for t in seq)
            | {"OP." + k for k in [*vocabulary(), STOP]}
        ),
    ]
    model = CommandGPT(vocab).to(device)
    training = [model.ids(s) for s in seqs["train"]]
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(steps):
        inputs, targets = [], []
        for seq in rng.choices(training, k=24):
            start = rng.randint(0, max(0, len(seq) - CONTEXT - 1))
            chunk = seq[start : start + CONTEXT + 1]
            inputs.append((chunk[:-1] + [0] * CONTEXT)[:CONTEXT])
            targets.append((chunk[1:] + [-100] * CONTEXT)[:CONTEXT])
        x = torch.tensor(inputs, device=device)
        loss = torch.nn.functional.cross_entropy(
            model(x).flatten(0, 1), torch.tensor(targets, device=device).flatten()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    command_ids = [model.lookup["OP." + x] for x in [*vocabulary(), STOP]]

    @torch.inference_mode()
    def accuracy(rows):
        totals = Counter()
        for seq in rows:
            ids = model.ids(seq)
            for start in range(0, len(ids) - 1, CONTEXT):
                chunk = ids[start : start + CONTEXT + 1]
                logits = model(torch.tensor([chunk[:-1]], device=device))[0][
                    :, command_ids
                ]
                for i in range(len(chunk) - 1):
                    if chunk[i] == model.lookup["NEXT"]:
                        totals["predictions"] += 1
                        top = logits[i].topk(3).indices.tolist()
                        truth = chunk[i + 1]
                        totals["top1"] += command_ids[top[0]] == truth
                        totals["top3"] += truth in [command_ids[t] for t in top]
        return dict(totals)

    WEIGHTS.parent.mkdir(exist_ok=True)
    torch.save({"vocab": vocab, "weights": model.cpu().state_dict()}, WEIGHTS)
    model.to(device)
    templates = {
        a + "/" + b: json.loads(c.most_common(1)[0][0]) for (a, b), c in table.items()
    }
    TEMPLATES.write_text(json.dumps(templates, separators=(",", ":")), encoding="utf8")
    report = {
        "steps": steps,
        "programs": {k: len(v) for k, v in seqs.items()},
        "test": accuracy(seqs["test"]),
        "training_command_types": len({b for a, b in table}),
        "templates": len(templates),
    }
    (WEIGHTS.parent / "sequence_training.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(report, flush=True)


class StateEmbedding(torch.nn.Module):
    def __init__(self, tokens, width):
        super().__init__()
        self.lookup = {token: i + 1 for i, token in enumerate(tokens)}
        self.word = torch.nn.Embedding(len(tokens) + 1, width, padding_idx=0)
        torch.nn.init.zeros_(self.word.weight)

    def forward(self, observations):
        unknown = self.lookup["STATE.UNSEEN"]
        rows = [
            list(dict.fromkeys(self.lookup.get(t, unknown) for t in tokens))
            for tokens in observations
        ]
        length = max(1, max(len(row) for row in rows))
        indices = torch.tensor(
            [r + [0] * (length - len(r)) for r in rows], device=self.word.weight.device
        )
        return (
            self.word(indices).sum(1)
            / indices.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
        )


class SequencePolicy:
    def __init__(self, model_dir=None, *, use_kernel=True, kernel_candidate=False):
        from kernel_tokens import SCHEMA, contract_hash

        device = device_for_run()
        folder = Path(model_dir or WEIGHTS.parent)
        weights = folder / WEIGHTS.name
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        self.model = CommandGPT(saved["vocab"]).to(device).eval()
        self.model.load_state_dict(saved["weights"])
        self.templates = json.loads(
            (folder / TEMPLATES.name).read_text(encoding="utf8")
        )
        self.fallback_templates = {}
        for key, template in self.templates.items():
            self.fallback_templates.setdefault(key.rsplit("/", 1)[-1], template)
        self.state = None
        self.use_kernel = use_kernel
        self.state_status = "native_masks" if use_kernel else "history_only"
        state_file = folder / "kernel_state.pt"
        if use_kernel and state_file.is_file():
            data = torch.load(state_file, map_location="cpu", weights_only=True)
            if (
                data["schema"] != SCHEMA
                or data["contract_sha256"] != contract_hash()
                or sha256(weights.read_bytes()).hexdigest() != data["base_sha256"]
            ):
                self.state_status = "native_masks_incompatible_checkpoint"
                return
            if not data.get("trained"):
                self.state_status = "native_masks_untrained_state"
                return
            if not data.get("meets_ranking_gate") and not kernel_candidate:
                self.state_status = "native_masks_candidate_not_promoted"
                return
            self.state = (
                StateEmbedding(data["tokens"], self.model.word.embedding_dim)
                .to(device)
                .eval()
            )
            self.state.load_state_dict(data["weights"])
            self.state_status = (
                "experimental_kernel_embedding"
                if kernel_candidate
                else "kernel_embedding_and_native_masks"
            )

    def choices(self, doc, family, signals):
        receiver = doc.get("result") or (
            doc["history"][-1]["id"] if doc["history"] else None
        )
        allowed = {"Workplane": WORKPLANE, "Sketch": SKETCH, "Shape": SHAPE}.get(
            family, frozenset()
        )
        parent = next((s["op"] for s in doc["history"] if s["id"] == receiver), "root")
        choices = {STOP: None}
        for op in sorted(allowed | CONSTRUCT):
            if "OP." + op not in self.model.lookup:
                continue
            if (
                ("BODY.NO_SOLID" in signals or "BODY.NO_GEOMETRY" in signals)
                and family == "Workplane"
                and op
                in {
                    "fillet",
                    "chamfer",
                    "shell",
                    "cutBlind",
                    "cutThruAll",
                    "hole",
                    "cboreHole",
                    "cskHole",
                }
            ):
                continue
            if "TARGET.EMPTY" in signals and op in {"fillet", "chamfer"}:
                continue
            key = ("root" if op in CONSTRUCT else parent) + "/" + op
            template = self.templates.get(key)
            if template is None:
                template = self.fallback_templates.get(op)
            if template is not None:
                candidate = instantiate(doc, op, receiver, template)
                if candidate is not None:
                    choices[op] = candidate
        return choices

    @torch.inference_mode()
    def options(self, execution):
        import cadquery as cq

        doc = execution.document
        model = self.model
        tokens = encode(symbolic_view(doc))
        ids = torch.tensor(
            [model.ids(tokens[-CONTEXT:])], device=model.word.weight.device
        )
        signals = execution.kernel_tokens if self.use_kernel else []
        family = next(
            (
                kind.__name__
                for kind in (cq.Workplane, cq.Sketch, cq.Shape)
                if isinstance(execution.result, kind)
            ),
            None,
        )
        choices = self.choices(doc, family, signals)
        state = self.state([signals]) if self.state is not None else None
        logits = model(ids, state)[0, -1, [model.lookup["OP." + k] for k in choices]]
        probabilities = logits.softmax(0).cpu().tolist()
        return sorted(
            [(op, p, choices[op]) for op, p in zip(choices, probabilities)],
            key=lambda e: -e[1],
        )


def instantiate(doc, op, receiver, template):
    symbols, relations = {}, {}
    used = set(doc["bindings"]) | set(doc["relations"]) | set(doc.get("quantities", {}))
    features = doc["history"]

    def fresh(seed):
        while seed in used:
            seed += "_"
        used.add(seed)
        return seed

    def symbol(slot):
        if slot in symbols:
            return symbols[slot]
        spec = template["symbols"][slot]
        if "reuse" in spec:
            kind, path = spec["reuse"]
            for f in reversed(features):
                if f["op"] != kind:
                    continue
                try:
                    v = [f.get("args", []), f.get("kwargs", {})]
                    for p in path:
                        v = v[p]
                    if isinstance(v, str) and v.startswith("$"):
                        symbols[slot] = v[1:]
                        return v[1:]
                except (KeyError, IndexError, TypeError):
                    continue
        name = fresh(op.replace(".", "_") + "_" + slot)
        symbols[slot] = name
        if "kind" in spec:
            relations[name] = {
                "kind": spec["kind"],
                "args": [symbol(s) for s in spec["args"]],
            }
        return name

    def decode(v):
        if isinstance(v, dict) and "prior" in v:
            key = next(
                (x["id"] for x in reversed(features) if x["op"] == v["prior"]), None
            )
            if key is None:
                raise ValueError("No compatible reference")
            return "@" + key
        if isinstance(v, dict):
            return {k: decode(x) for k, x in v.items()}
        if isinstance(v, list):
            return [decode(x) for x in v]
        if isinstance(v, str) and v.startswith(("$", "-$")):
            return v.split("$")[0] + "$" + symbol(v.split("$")[1])
        return v

    try:
        name = "next_" + op.replace(".", "_")
        while any(f["id"] == name for f in features):
            name += "_"
        event = {
            "op": op,
            "id": name,
            "args": decode(template["args"]),
            "kwargs": decode(template["kwargs"]),
        }
    except ValueError:
        return None
    if op not in CONSTRUCT:
        event["on"] = receiver
    binds = {
        k: None
        for k in symbols.values()
        if k not in doc["bindings"] and k not in doc["relations"] and k not in relations
    }
    return {"event": event, "relations": relations, "bindings": binds}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Train and evaluate the symbolic next-operation decoder"
    )
    p.add_argument("--steps", type=int, default=350)
    train(p.parse_args().steps)
