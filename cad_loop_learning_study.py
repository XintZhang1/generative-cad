"""On-policy first-branch learning from the complete frozen CPU-decoder trajectory return."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import random

import cadquery as cq
import torch
from torch.nn import functional as F

from cad_loop_learning import BranchAdapter, FORMAT, SERVICES, TASKS, features
from cad_ref_compiler import ReferenceCompiler
from local_topology import MM_PER_M
from workflow_design_fixture import DesignFixture, load_fixture
from workflow_native_eval import FINISH, PassageSection
from workflow_runtime import WorkflowPredictor
from workflow_train import write_json


class CalibrationPlate(PassageSection):
    """Independent physical dimensions, geometry, references and token order for each family."""

    def __init__(self, seed):
        rng = random.Random(seed)
        ids = rng.sample([f"S{i}" for i in range(9)], 6)
        self.route_symbols = dict(
            zip(rng.sample(SERVICES, 2), [(ids[0], ids[1]), (ids[2], ids[3])])
        )
        self.host, self.allowance_symbol = ids[4:]
        self.host_role = rng.choice(["divider", "frame"])
        self.station = rng.uniform(-1, 1)
        self.clearance = rng.uniform(0.005, 0.016)
        self.bindings = {"divider_gauge": rng.uniform(0.010, 0.027)}
        self.span = rng.uniform(0.65, 0.95)
        self.lines = {}
        for idx, role in enumerate(self.route_symbols):
            y = (2 * idx - 1) * rng.uniform(0.14, 0.21)
            z = rng.uniform(-0.075, 0.075)
            self.lines[role] = {
                "system": role,
                "items": [
                    {
                        "kind": "straight",
                        "axis_a": [1, 0, 0],
                        "dn": rng.choice(["DN80", "DN100"]),
                        "a_m": [self.station - 1, y, z],
                        "b_m": [self.station + 1, y, z],
                    }
                ],
            }
        self._plates = {}

    def plate(self, station):
        if station not in self._plates:
            self._plates[station] = (
                cq.Workplane("XY")
                .box(
                    self.bindings["divider_gauge"] * MM_PER_M,
                    self.span * MM_PER_M,
                    0.5 * MM_PER_M,
                )
                .val()
                .translate((station * MM_PER_M, 0, 0))
            )
        return self._plates[station]


class Project:
    def __init__(self, engine, fixture, name, seed):
        self.engine, self.fixture, self.name = engine, fixture, name
        candidates = {}
        for i, role in enumerate(sorted(fixture.roles.values())):
            context = fixture.context(role)
            for temp in (0, 1.9):
                for packet in engine.batch(
                    [context] * (1 if temp == 0 else 3),
                    temperature=temp,
                    seed=seed + 143 * i,
                ):
                    if packet["ended"] and packet["tokens"]:
                        candidates[tuple(packet["tokens"])] = packet
        if not candidates:
            raise ValueError(f"Empty emitted candidate set on {name}")
        self.branches = list(candidates.values())
        random.Random(seed + 916).shuffle(self.branches)
        self.cache = {}
        self.states = {}
        for i, intent in enumerate(TASKS):
            # The unmodified decoder sees its normal route request in two contexts.
            # A separate commissioning tag is new vocabulary for the adapter in the other two.
            context = fixture.context(SERVICES[i % 2])
            if i >= len(SERVICES):
                context[context.index("ROUTE." + SERVICES[i % 2])] = intent
            self.states[intent] = features(
                engine, context, [p["tokens"] for p in self.branches]
            )

    def execute(self, idx):
        if idx in self.cache:
            return self.cache[idx]
        first = self.branches[idx]
        token = first["tokens"]
        role = (
            self.fixture.roles.get(token[1])
            if len(token) > 1 and token[0] == "OP.locate_crossing"
            else None
        )
        # Suffix focus is derived exclusively from the proposed operation, not the desired service.
        packets, diagnostics = [], []
        p = first
        for _ in range(6):
            prior = [step["tokens"] for step in packets]
            context = self.fixture.context(role, prior)
            diagnosis = ReferenceCompiler(context).check(p)
            diagnostics.append(
                {"status": diagnosis["status"], "code": diagnosis["code"]}
            )
            packets.append(p)
            if (
                diagnosis["status"] == "reject"
                or not p["ended"]
                or not p["tokens"]
                or p["tokens"] == FINISH
            ):
                break
            if len(packets) < 6:
                p = self.engine.predict(
                    self.fixture.context(role, [s["tokens"] for s in packets])
                )
        verification = self.fixture.verify_sequence(packets)
        witness = verification["witness"]
        original = witness.get("replay", {}).get("original", {})
        stages = [
            all(d["status"] != "reject" for d in diagnostics),
            packets[-1]["ended"] and packets[-1]["tokens"] == FINISH,
            bool(original) and all(original.values()),
            verification["status"] == "pass",
        ]
        result = {
            "packets": packets,
            "diagnostics": diagnostics,
            "witness": witness,
            "actual_service": witness.get("service"),
            "stages": stages,
        }
        self.cache[idx] = result
        return result


def result_return(outcome, intent):
    physically_good = all(outcome["stages"])
    correct = (
        physically_good
        and outcome["actual_service"] == SERVICES[TASKS.index(intent) % 2]
    )
    return int(correct), (1.0 if correct else (-0.25 if physically_good else -1.0))


def evaluate(arm, projects):
    cases = []
    for project in projects:
        for intent, (x, base) in project.states.items():
            with torch.no_grad():
                logits, auxiliary = arm(x, base)
                idx = logits.argmax().item()
                outcome = project.execute(idx)
                acceptable = [
                    result_return(project.execute(j), intent)[0]
                    for j in range(len(base))
                ]
                all_stages = torch.tensor(
                    [project.execute(j)["stages"] for j in range(len(base))],
                    dtype=torch.float32,
                )
                success, reward = result_return(outcome, intent)
                probs = logits.softmax(0)
                cases.append(
                    dict(
                        project=project.name,
                        intent=intent,
                        choices=len(base),
                        selected=idx,
                        selected_tokens=project.branches[idx]["tokens"],
                        correct=success,
                        return_value=reward,
                        expected_success=float(
                            probs @ torch.tensor(acceptable, dtype=probs.dtype)
                        ),
                        available=max(acceptable),
                        physical=outcome["stages"][-1],
                        pool_stage_brier=(auxiliary.sigmoid() - all_stages)
                        .square()
                        .mean()
                        .item(),
                        stage_brier=(
                            auxiliary[idx].sigmoid()
                            - torch.tensor(outcome["stages"]).float()
                        )
                        .square()
                        .mean()
                        .item(),
                    )
                )
    return cases


def summarize(cases):
    return {
        k: sum(r[k] for r in cases) / len(cases)
        for k in (
            "correct",
            "expected_success",
            "available",
            "physical",
            "stage_brier",
            "pool_stage_brier",
            "return_value",
        )
    }


def stated_service_baseline(projects):
    """Rule with the two study commissioning-to-service meanings supplied explicitly."""
    hits = total = 0
    for project in projects:
        for i, intent in enumerate(TASKS):
            requested = SERVICES[i % len(SERVICES)]
            eligible = [
                j
                for j, p in enumerate(project.branches)
                if len(p["tokens"]) == 3
                and p["tokens"][0] == "OP.locate_crossing"
                and project.fixture.roles.get(p["tokens"][1]) == requested
                and p["tokens"][2] == project.fixture.scene.host
            ]
            if eligible:
                hits += result_return(project.execute(eligible[0]), intent)[0]
            total += 1
    return {"correct": hits, "cases": total}


def train(arm, projects, schedule, seed, auxiliary_weight, log, exploration=0.0):
    optimizer = torch.optim.AdamW(arm.parameters(), lr=0.005)
    generator = torch.Generator().manual_seed(seed)
    baseline = 0.0
    for epoch, block in enumerate(schedule):
        block_log, losses = [], []
        for project_index, intent in block:
            project = projects[project_index]
            x, base = project.states[intent]
            logits, predicted = arm(x, base)
            soft = logits.softmax(0)
            distribution = (1 - exploration) * soft + exploration / len(base)
            idx = torch.multinomial(
                distribution.detach(), 1, generator=generator
            ).item()
            outcome = project.execute(idx)
            success, reward = result_return(outcome, intent)
            stages = torch.tensor(outcome["stages"], dtype=torch.float32)
            logp = distribution.log() if exploration else logits.log_softmax(0)
            # The only branch whose labels enter this update is the on-policy draw.
            pg = -(reward - baseline) * logp[idx]
            loss = pg + 0.015 * (distribution * logp).sum()
            if auxiliary_weight:
                loss = loss + auxiliary_weight * F.binary_cross_entropy_with_logits(
                    predicted[idx], stages
                )
            losses.append(loss)
            block_log.append(
                dict(
                    batch=epoch,
                    family=project.name,
                    intent=intent,
                    idx=idx,
                    probability=distribution[idx].item(),
                    success=success,
                    reward=reward,
                )
            )
        optimizer.zero_grad()
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(arm.parameters(), 2.0)
        optimizer.step()
        baseline = 0.9 * baseline + 0.1 * sum(r["reward"] for r in block_log) / len(
            block
        )
        for row in block_log:
            log.write(json.dumps(row) + "\n")


def paired_interval(a, b, seed):
    # Sample whole projects, keeping the two tasks and two encodings together.
    by_family = {}
    for x, y in zip(a, b, strict=True):
        if (x["project"], x["intent"]) != (y["project"], y["intent"]):
            raise ValueError("Mismatched paired evaluations")
        by_family.setdefault(x["project"], []).append(x["correct"] - y["correct"])
    differences = [sum(values) / len(values) for values in by_family.values()]
    rng = random.Random(seed)
    draws = sorted(
        sum(rng.choices(differences, k=len(differences))) / len(differences)
        for _ in range(3000)
    )
    return [draws[75], draws[2924]]


def main(args):
    if not 0 <= args.exploration < 1:
        raise ValueError("Exploration mixture must lie in [0,1)")
    if (
        min(
            args.train_projects,
            args.val_projects,
            args.test_projects,
            args.updates,
            args.batch,
        )
        < 1
    ):
        raise ValueError("All budgets must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    with args.checkpoint.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
        f.seek(0)
        engine = WorkflowPredictor.load(f, device="cpu")
    if not any(
        isinstance(m, torch.ao.nn.quantized.dynamic.Linear)
        for m in engine.model.modules()
    ):
        raise ValueError("Expected the compact CPU INT8 deployment checkpoint")
    splits = {}
    first_seed = args.seed
    for split, count in (
        ("train", args.train_projects),
        ("val", args.val_projects),
        ("test", args.test_projects),
    ):
        splits[split] = [
            Project(
                engine,
                DesignFixture("calibration", CalibrationPlate(seed)),
                f"calibration-{seed}",
                seed,
            )
            for seed in range(first_seed, first_seed + count)
        ]
        first_seed += count
    if args.public:
        splits["public"] = [
            Project(engine, load_fixture(name), name, seed)
            for seed, name in enumerate(("kcs", "napa"), 199)
        ]
    rng = random.Random(args.seed)
    schedule = [
        [
            (rng.randrange(args.train_projects), rng.choice(TASKS))
            for _ in range(args.batch)
        ]
        for _ in range(args.updates)
    ]
    reports = {}
    arms = [
        ("frozen", None, False),
        ("return_only", 0.0, args.interactions),
        ("return_and_stages", 0.35, args.interactions),
    ]
    if args.interactions:
        arms.append(("no_interaction", 0.35, False))
    for name, weight, interactions in arms:
        torch.manual_seed(args.seed)
        arm = BranchAdapter(engine.model.word.embedding_dim, interactions)
        if weight is not None:
            with (args.out / (name + "-train.jsonl")).open("w", encoding="utf8") as log:
                train(
                    arm,
                    splits["train"],
                    schedule,
                    args.seed,
                    weight,
                    log,
                    args.exploration,
                )
            torch.save(
                dict(
                    format=FORMAT,
                    weights=arm.state_dict(),
                    decoder_sha256=digest,
                    width=arm.width,
                    interactions=interactions,
                ),
                args.out / (name + ".pt"),
            )
        reports[name] = {
            split: evaluate(arm, projects)
            for split, projects in splits.items()
            if split != "train"
        }
        print(
            name, {s: summarize(rows) for s, rows in reports[name].items()}, flush=True
        )
    with (args.out / "transitions.jsonl").open("w", encoding="utf8") as log:
        for split, projects in splits.items():
            for project in projects:
                log.write(
                    json.dumps(
                        dict(
                            split=split,
                            project=project.name,
                            context=project.fixture.context(),
                            pool=project.branches,
                            executed=project.cache,
                        )
                    )
                    + "\n"
                )
    write_json(args.out / "evaluation.json", reports)
    result = dict(
        decoder_sha256=digest,
        device="cpu",
        cpu_threads=args.threads,
        parameters=sum(
            p.numel()
            for p in BranchAdapter(
                engine.model.word.embedding_dim, args.interactions
            ).parameters()
        ),
        interactions=args.interactions,
        exploration=args.exploration,
        seed=args.seed,
        updates=args.updates,
        batch=args.batch,
        projects={s: len(v) for s, v in splits.items()},
        training_rollouts_per_arm=args.updates * args.batch,
        split_families={k: [p.name for p in v] for k, v in splits.items()},
        heldout={
            arm: {s: summarize(cases) for s, cases in split.items()}
            for arm, split in reports.items()
        },
        stated_service_rule={
            s: stated_service_baseline(p) for s, p in splits.items() if s != "train"
        },
        paired_test_accuracy_interval=paired_interval(
            reports["return_and_stages"]["test"], reports["frozen"]["test"], args.seed
        ),
        reward={
            "physical_pass_and_intent": 1.0,
            "physical_pass_wrong_intent": -0.25,
            "native_or_compiler_failure": -1.0,
        },
        scope="On-policy contextual bandit over frozen, model-generated first actions. Frozen CPU decoder supplies remaining actions. Selected outcomes evaluated lazily; deterministic branches memoized by project/action. Auxiliary labels are compiler survival, emitted FINISH, original physical pass, and full edited physical pass. No human labels; synthetic plate distribution and two public fixtures.",
    )
    write_json(args.out / "study.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("out/workflow-decoder/compact-cpu-int8.pt"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--train-projects", type=int, default=24)
    parser.add_argument("--val-projects", type=int, default=6)
    parser.add_argument("--test-projects", type=int, default=16)
    parser.add_argument("--updates", type=int, default=130)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--interactions", action="store_true")
    parser.add_argument("--exploration", default=0.0, type=float)
    main(parser.parse_args())
