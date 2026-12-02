"""Paired context-length evaluation on authentic, project-held-out Fusion continuations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from workflow_corpus import DEFAULT, digest, lines
from workflow_runtime import END, PAD, START, UNKNOWN, WorkflowPredictor, precision, project_context


@torch.inference_mode()
def score(engine, row, cap):
    budget = min(cap, engine.context) - engine.output_limit
    retained = project_context(row['context'], budget)
    unknown = engine.lookup[UNKNOWN]
    ids = [engine.lookup.get(t, unknown) for t in retained] + [engine.lookup[START]]
    answer = [engine.lookup[t] for t in [*row['target'], END]]
    if len(answer) > engine.output_limit:
        raise ValueError('Target exceeds checkpoint output limit.')
    prefix = torch.tensor([ids], device=engine.device)
    target = torch.tensor(answer, device=engine.device)
    with precision(engine.device):
        if engine.device.type == 'cpu':
            # No KV history retained across layers. Causal attention hides later target tokens.
            inputs = torch.cat((prefix, target[None, :-1]), dim=1)
            logits = engine.model(inputs)[0, len(ids) - 1:].float().clone()
        else:
            logits, cache = engine.model.prefill(prefix)
            predictions = [logits[0].float()]
            for token in target[:-1]:
                logits, cache = engine.model.decode_step(token.view(1, 1), cache)
                predictions.append(logits[0].float())
            logits = torch.stack(predictions)
    nll = F.cross_entropy(logits, target, reduction='sum').item()
    # Identical reserved-token policy to greedy interactive generation. CE above is unrestricted.
    logits[:, [engine.lookup[t] for t in (PAD, UNKNOWN, START)]] = -torch.inf
    matches = (logits.argmax(-1) == target).tolist()
    return {'retained_context_tokens': len(retained), 'all_context_retained': len(retained) == len(row['context']),
            'unrecognized_input_tokens': ids.count(unknown), 'target_tokens': len(answer),
            'target_nll_sum': nll, 'token_hits': sum(matches), 'operation_hit': matches[0],
            'whole_action_exact': all(matches)}


def summary(rows):
    count = len(rows)
    tokens = sum(r['target_tokens'] for r in rows)
    return dict(rows=count, target_tokens=tokens,
                token_ce=sum(r['target_nll_sum'] for r in rows) / tokens,
                token_top1=sum(r['token_hits'] for r in rows) / tokens,
                exact_actions=sum(r['whole_action_exact'] for r in rows),
                operation_hits=sum(r['operation_hit'] for r in rows),
                whole_action_accuracy=sum(r['whole_action_exact'] for r in rows) / count,
                total_retained_context_tokens=sum(r['retained_context_tokens'] for r in rows),
                entire_source_context_retained=sum(r['all_context_retained'] for r in rows))


def evaluate(engine, rows):
    results = []
    for row in rows:
        if row['split'] not in ('val', 'test'):
            continue
        scores = {}
        memo = {}
        for label, cap in [('256', 256), ('1024', 1024), ('4096', 4096), ('full', engine.context)]:
            budget = min(cap, engine.context) - engine.output_limit
            length = min(len(row['context']), budget)
            if length not in memo:
                memo[length] = score(engine, row, cap)
            scores[label] = memo[length]
        results.append(dict(split=row['split'], project=row['family'], source_id=row['source_id'],
                            timeline_position=row['timeline_position'], raw_symbolic_length=row['prefix_length'],
                            encoded_context_length=len(row['context']), target=row['target'], scores=scores))
    splits = {}
    for split in ('val', 'test'):
        group = [r for r in results if r['split'] == split]
        if not group:
            raise ValueError(f'No {split} rows for paired evaluation.')
        projects = sorted({r['project'] for r in group})
        variants = {}
        for label in ('256', '1024', '4096', 'full'):
            micro = summary([r['scores'][label] for r in group])
            per_project = {p: summary([r['scores'][label] for r in group if r['project'] == p]) for p in projects}
            variants[label] = dict(micro=micro, per_project=per_project,
                                   macro_project_token_ce=sum(v['token_ce'] for v in per_project.values()) / len(projects))
        splits[split] = dict(project_count=len(projects), rows_per_project=dict(Counter(r['project'] for r in group)), variants=variants)
    return dict(splits=splits, rows=results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--rows', type=Path, default=DEFAULT / 'long-rows-extended.jsonl')
    cli.add_argument('--manifest', type=Path, default=DEFAULT / 'long-history-manifest-extended.json')
    cli.add_argument('--device', default='cpu')
    cli.add_argument('--threads', type=int, default=4)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    row_hash = digest(args.rows)
    if row_hash != json.loads(args.manifest.read_bytes())['rows_sha256']:
        raise ValueError('Long source differs from its extraction manifest.')
    engine = WorkflowPredictor.load(args.checkpoint, device=args.device)
    data = evaluate(engine, lines(args.rows))
    data.update(checkpoint_sha256=digest(args.checkpoint), rows_sha256=row_hash, device=args.device,
                model_context=engine.context, reserved_answer_positions=engine.output_limit,
                protocol='Same source/target under every crop. Cut only oldest history; keep TASK and KERNEL. '
                         'Causal teacher-forced CE over the full vocabulary, including end of action. '
                         'Exact greedy action including END iff every ground-truth-prefix argmax matches. '
                         'Full means checkpoint capacity, not an unlimited source prefix. No training rows scored.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding='utf8')
    print(json.dumps({s: {k: v['micro'] for k, v in t['variants'].items()} for s, t in data['splits'].items()}))
