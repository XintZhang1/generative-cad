"""Two sequential residual policies trained on the terminal return of a CPU-generated passage."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random

import torch

from cad_cpu_loop import compact_runtime
from cad_kernel_loop import CompileFailure, NativePassage, PassageSession
from cad_loop_learning import SERVICES
from cad_loop_learning_study import CalibrationPlate
from cad_ref_compiler import ReferenceCompiler
from workflow_design_fixture import DesignFixture
from workflow_train import write_json


PRIORITIES = ("PRIORITY.trim_transfer", "PRIORITY.wash_release")


def action_key(action):
    if action[:2] == ["OP.derive_bore", "REL.sum"] and len(action) == 4:
        return (*action[:2], *sorted(action[2:]))
    return tuple(action)


def collect(engine, kernel, node, kind, seed, samples):
    """Every candidate must be emitted under this exact committed prefix."""
    unique, record = {}, []
    compiler = ReferenceCompiler(kernel.context(node))
    for i, role in enumerate(SERVICES):
        context = kernel.context(node, role)
        for temperature, n in ((0.0, 1), (2.2, samples)):
            packets = engine.batch(
                [context] * n, temperature=temperature, seed=seed + 11 * i
            )
            for packet in packets:
                action = packet["tokens"]
                admissible = (
                    action[:1] == [kind] and compiler.check(packet)["status"] == "ok"
                )
                record.append(
                    dict(
                        focus=role,
                        temperature=temperature,
                        packet=packet,
                        admissible=admissible,
                    )
                )
                if admissible:
                    unique.setdefault(action_key(action), action)
    return list(unique.values()), record


@dataclass
class Decision:
    actions: list
    base: torch.Tensor
    features: torch.Tensor


def view(engine, kernel, node, intent, actions):
    ctx = kernel.context(node)
    ctx.insert(2, PRIORITIES[intent])
    scene = kernel.scene
    roles = {}
    for i, role in enumerate(SERVICES):
        ref, od = scene.route_symbols[role]
        roles[ref] = (i, od)
    feature_rows = []
    for action in actions:
        if not node.steps:
            # Use raw categorical combinations, with no assigned desirability.
            feature_rows.append(
                [float(i == 2 * intent + roles[action[1]][0]) for i in range(4)]
            )
        else:
            selected = node.steps[0][1]
            other = next(k for k in roles if k != selected)
            counts = [
                action[2:].count(symbol)
                for symbol in (
                    roles[selected][1],
                    roles[other][1],
                    scene.allowance_symbol,
                )
            ]
            feature_rows.append([float(n == k) for n in counts for k in range(3)])
    return Decision(
        actions,
        torch.tensor(engine.score_actions(ctx, actions)),
        torch.tensor(feature_rows),
    )


class PlateEpisode:
    def __init__(self, engine, seed, samples):
        self.seed = seed
        fixture = DesignFixture("calibration", CalibrationPlate(seed))
        kernel = NativePassage(fixture)
        session = PassageSession(kernel)
        root = session.current
        routes, route_draws = collect(
            engine, kernel, root, "OP.locate_crossing", seed, samples
        )
        self.first = [view(engine, kernel, root, i, routes) for i in range(2)]
        self.second = [[], []]
        self.outcomes = []
        self.receipt = dict(
            project=seed, start=kernel.context(root), route_draws=route_draws, routes=[]
        )
        for j, route in enumerate(routes):
            located = session.prepare(root, {"tokens": route, "ended": True})
            bores, bore_draws = collect(
                engine, kernel, located, "OP.derive_bore", seed + 167 * (j + 1), samples
            )
            for i in range(2):
                self.second[i].append(view(engine, kernel, located, i, bores))
            role = fixture.roles[route[1]]
            outcomes = []
            for bore in bores:
                node = session.prepare(located, {"tokens": bore, "ended": True})
                suffix = []
                rejection = None
                for _ in range(2):
                    proposal = engine.predict(kernel.context(node, role))
                    suffix.append(proposal)
                    try:
                        node = session.prepare(node, proposal)
                    except CompileFailure as exc:
                        rejection = exc.diagnostic
                        break
                    if node.finished:
                        break
                outcomes.append(
                    dict(
                        bore=bore,
                        suffix=suffix,
                        finished=node.finished,
                        edits=list(node.passed_edits),
                        service=role,
                        rejection=rejection,
                    )
                )
            self.outcomes.append(outcomes)
            self.receipt["routes"].append(
                dict(
                    action=route,
                    observed=kernel.context(located),
                    bore_draws=bore_draws,
                    outcomes=outcomes,
                )
            )


def terminal(outcome, intent):
    if outcome is None or not outcome["finished"]:
        return -1.0
    return 1.0 if outcome["service"] == SERVICES[intent] else -0.25


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.route = torch.nn.Parameter(torch.zeros(4))
        self.bore = torch.nn.Parameter(torch.zeros(9))

    def distribution(self, state, step, explore=0.0):
        if not state.actions:
            raise ValueError("Cannot sample an empty model pool")
        scores = state.base + state.features @ (self.route if step == 1 else self.bore)
        return (1 - explore) * scores.softmax(0) + explore / len(scores)


def trajectory(policy, project, intent, generator, two_steps, exploration):
    state = project.first[intent]
    if not state.actions:
        return None, -1.0, [None, None], [None, None]
    first = policy.distribution(state, 1, exploration)
    i = int(torch.multinomial(first.detach(), 1, generator=generator))
    logp = first[i].log()
    route_probability = first[i].detach().item()
    state = project.second[intent][i]
    if not state.actions:
        return logp, -1.0, [i, None], [route_probability, None]
    second = policy.distribution(state, 2, exploration)
    j = int(torch.multinomial(second.detach(), 1, generator=generator))
    if two_steps:
        logp = logp + second[j].log()
    return (
        logp,
        terminal(project.outcomes[i][j], intent),
        [i, j],
        [route_probability, second[j].detach().item()],
    )


def train(policy, projects, args, two_steps, log):
    optimizer = torch.optim.Adam(
        [policy.route, policy.bore] if two_steps else [policy.route], lr=0.09
    )
    rng = random.Random(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    baseline = 0
    for update in range(args.updates):
        losses, returns = [], []
        for _ in range(args.batch):
            project, intent = rng.choice(projects), rng.randrange(2)
            logp, reward, choices, probabilities = trajectory(
                policy, project, intent, generator, two_steps, args.exploration
            )
            if logp is not None:
                losses.append(-(reward - baseline) * logp)
            returns.append(reward)
            print(
                json.dumps(
                    dict(
                        update=update,
                        project=project.seed,
                        intent=intent,
                        choices=choices,
                        conditional_probabilities=probabilities,
                        baseline_before_update=baseline,
                        gradient_log_probability=logp.detach().item()
                        if logp is not None
                        else None,
                        reward=reward,
                    )
                ),
                file=log,
            )
        if losses:
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            optimizer.step()
        baseline = 0.9 * baseline + 0.1 * sum(returns) / len(returns)


@torch.no_grad()
def evaluate(policy, projects):
    rows = []
    for project in projects:
        for intent, state in enumerate(project.first):
            row = dict(
                project=project.seed,
                intent=PRIORITIES[intent],
                available=False,
                success=False,
                complete=False,
                expected_success=0.0,
                greedy_reward=-1.0,
            )
            if state.actions:
                first = policy.distribution(state, 1)
                selected_route = int(first.argmax())
                for i, bstate in enumerate(project.second[intent]):
                    if not bstate.actions:
                        continue
                    second = policy.distribution(bstate, 2)
                    scores = [terminal(o, intent) for o in project.outcomes[i]]
                    correct = torch.tensor(
                        [reward == 1 for reward in scores], dtype=torch.float32
                    )
                    row["available"] |= bool(correct.any())
                    row["expected_success"] += float(first[i] * (second @ correct))
                    if i == selected_route:
                        j = int(second.argmax())
                        row.update(
                            chosen=[i, j],
                            success=scores[j] == 1.0,
                            complete=project.outcomes[i][j]["finished"],
                            greedy_reward=scores[j],
                        )
            rows.append(row)
    fields = ("available", "success", "complete", "expected_success", "greedy_reward")
    return {k: sum(r[k] for r in rows) / len(rows) for k in fields}, rows


def coverage(projects):
    first = Counter(len(p.outcomes) for p in projects)
    second = Counter(len(outcomes) for p in projects for outcomes in p.outcomes)
    physical = Counter()
    for project in projects:
        for branch in project.outcomes:
            for result in branch:
                if result["finished"]:
                    physical["passed_all_edits"] += 1
                elif failure := result.get("rejection"):
                    physical[
                        failure["code"]
                        + "/"
                        + failure.get("detail", "").partition("/")[0]
                    ] += 1
                else:
                    physical["suffix_budget_without_finish"] += 1
    return dict(
        distinct_trajectories_by_outcome=physical,
        first_histogram=first,
        second_histogram=second,
        first_nontrivial=sum(n for k, n in first.items() if k > 1),
        first_states=sum(first.values()),
        second_nontrivial=sum(n for k, n in second.items() if k > 1),
        second_states=sum(second.values()),
        second_mixed_terminal=sum(
            any(o["finished"] for o in b) and any(not o["finished"] for o in b)
            for p in projects
            for b in p.outcomes
        ),
    )


def main(args):
    if (
        min(
            args.train_projects,
            args.test_projects,
            args.samples,
            args.batch,
            args.updates,
            args.threads,
        )
        < 1
        or not 0 <= args.exploration < 1
    ):
        raise ValueError("Positive budgets and exploration in [0,1) required")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    engine, digest = compact_runtime(args.checkpoint)
    train_set, test_set = [], []
    with (args.out / "generated.jsonl").open("w", encoding="utf8") as log:
        for i in range(args.train_projects + args.test_projects):
            project = PlateEpisode(engine, args.seed + i, args.samples)
            train_split = i < args.train_projects
            (train_set if train_split else test_set).append(project)
            print(
                json.dumps(
                    dict(split="train" if train_split else "test", **project.receipt)
                ),
                file=log,
                flush=True,
            )
            print(
                "project", project.seed, [len(b) for b in project.outcomes], flush=True
            )
    report = dict(
        checkpoint_sha256=digest,
        settings={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        coverage={"train": coverage(train_set), "test": coverage(test_set)},
        test={},
        generated_service_foci=list(SERVICES),
        training_receipts="conditional_probabilities records the selected locate probability and the selected bore probability conditional on that locate, both under the sampling distribution including exploration. A missing draw is null. gradient_log_probability includes only draws assigned credit in that arm. The per-trajectory loss is minus the advantage (reward minus baseline_before_update) times this log probability.",
        conditions=[
            "nominal dimensions",
            "selected pipe OD enlarged 10%",
            "other pipe OD enlarged 10%",
            "host station shifted 0.16 m",
        ],
        reward={
            "complete_and_requested_service": 1.0,
            "complete_other_service": -0.25,
            "incomplete": -1.0,
        },
        features="First step: task tag / observed service category. Second: operand multiplicities for selected OD, other OD, and allowance. Zero-initialized 4- and 9-weight residuals on the frozen decoder scores.",
        scope="Restricted to two observed services, locate then sum, followed by up to two greedy compact actions. No rerolls for cut/FINISH. Empty pools count as task failures. Commuted operands share one candidate. Both non-frozen arms sample with the same epsilon mixture; test uses its unperturbed policy. Rewards are native and service-based, with no human labels.",
    )
    for arm in ("frozen", "first_only", "both_steps"):
        policy = Policy()
        if arm != "frozen":
            with (args.out / (arm + "_train.jsonl")).open("w", encoding="utf8") as log:
                train(policy, train_set, args, arm == "both_steps", log)
        summary, rows = evaluate(policy, test_set)
        write_json(args.out / (arm + "_test.json"), rows)
        report["test"][arm] = dict(
            metrics=summary,
            route_weights=policy.route.detach().tolist(),
            bore_weights=policy.bore.detach().tolist(),
        )
        print(arm, summary, flush=True)
    write_json(args.out / "study.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("out/workflow-decoder/compact-cpu-int8.pt"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-projects", type=int, default=12)
    parser.add_argument("--test-projects", type=int, default=8)
    parser.add_argument(
        "--samples",
        type=int,
        default=8,
        help="Stochastic proposals per observed service focus per state, in addition to one greedy proposal",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=23017)
    parser.add_argument("--exploration", type=float, default=0.2)
    main(parser.parse_args())
