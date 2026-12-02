"""Paired, held-out part bootstrap for native author-operation prediction."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from cad_sequence import symbolic_view, vocabulary
from command_lm import CommandGPT, CONTEXT
from sequence_model import STOP, encode
from workflow_corpus import DEFAULT, ROOT, digest, lines, observed


def align_predictions(folder, rows, corpus_hash):
    report = json.loads((folder / 'report.json').read_bytes())
    if report['corpus_sha256'] != corpus_hash or report['quantization'] != 'none':
        raise ValueError('Stored predictions use a different corpus or quantization.')
    predictions = [p for p in lines(folder / 'predictions.jsonl') if p['domain'] == 'public' and p['condition'] == 'full']
    values = []
    for row, pred in zip(rows, predictions, strict=True):
        if pred['family'] != row['family'] or pred['expected'] != row['target']:
            raise ValueError('Stored prediction order differs from stable evaluation order.')
        values.append(pred['model'][0] if pred['model'] else None)
    hits = sum(value == row['target'][0] for value, row in zip(values, rows))
    if hits != report['domains']['public']['full']['operation']['correct'] or hits != report['public_operation_ranking']['top1']:
        raise ValueError('Stored raw and reported command hit counts differ.')
    return values, report['checkpoint_sha256']


def paired(a, b, examples, part_ids, resample):
    delta = np.asarray([int(e['choices'][a] == e['expected']) - int(e['choices'][b] == e['expected']) for e in examples])
    blocks = np.bincount(part_ids, weights=delta)
    sizes = np.bincount(part_ids)
    distribution = blocks[resample].sum(axis=1) / sizes[resample].sum(axis=1)
    return dict(delta_percentage_points=float(delta.mean() * 100),
                ci95_percentage_points=(np.quantile(distribution, [0.025, 0.975]) * 100).tolist(),
                first_only=int((delta == 1).sum()), second_only=int((delta == -1).sum()))


@torch.inference_mode()
def evaluate(folder):
    legacy_report = json.loads((ROOT / 'quality/recommendation_audit.json').read_bytes())
    raw = ROOT / 'data/zero-to-cad/cases.jsonl'
    frozen = ROOT / '.cad/kernel-evidence-v1/prefixes.jsonl'
    weights = ROOT / 'models/sequence.pt'
    if [digest(raw), digest(frozen), digest(weights)] != [legacy_report['corpus_sha256'], legacy_report['prefix_file_sha256'], legacy_report['weights_sha256']['sequence.pt']]:
        raise ValueError('Legacy corpus, frozen prefix evidence or checkpoint changed.')
    corpus = folder / 'workflow_rows.jsonl'
    rows = [r for r in lines(corpus) if r['split'] == 'test' and r['domain'] == 'public' and r['audit_public']]
    # This matches workflow_evaluate.batches: stable sort by length of the original context.
    rows.sort(key=lambda r: len(r['context']))
    current_hash = digest(corpus)
    variants = {'compact': 'eval-compact', 'large': 'eval-large-pointer'}
    forecasts, checkpoints = {}, {}
    for name, work in variants.items():
        forecasts[name], checkpoints[name] = align_predictions(folder / work, rows, current_hash)
    checkpoints['legacy'] = digest(weights)
    frozen_rows = {r['id']: r for r in lines(frozen) if r['split'] == 'test' and 'state' in r}
    source, counts, transitions = {}, Counter(), defaultdict(Counter)
    for item in lines(raw):
        if item['split'] == 'test':
            source[item['signature']] = item
        if item['split'] == 'train':
            ops = [e['op'] for e in item['document']['history']]
            for previous, nxt in zip(ops, [*ops[1:], STOP]):
                counts[nxt] += 1
                transitions[previous][nxt] += 1
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model = CommandGPT(state['vocab']).eval()
    model.load_state_dict(state['weights'])
    ops = [op for op in [*vocabulary(), STOP] if 'OP.' + op in model.lookup]
    columns = [model.lookup['OP.' + op] for op in ops]
    examples = []
    for i, row in enumerate(rows):
        family = row['family'].removeprefix('zero:')
        pos = row['prefix_length']
        key = f'{family}.{pos}'
        original, evidence = source[family], frozen_rows.pop(key)
        doc = original['document']
        history = doc['history']
        prefix = {**doc, 'history': history[:pos]}
        if pos < len(history):
            prefix.pop('result', None)
        tokens = encode(symbolic_view(prefix))
        expected = history[pos]['op'] if pos < len(history) else STOP
        if (row['source_id'] != original['id'] or row['target'] != ['OP.' + expected] or expected != evidence['label']
                or tokens != evidence['prefix'] or row['context'] != observed(['author_continuation'], evidence['state'], tokens)):
            raise ValueError(f'Cannot verify identity of prefix {key}.')
        previous = history[pos - 1]['op']
        frequency = min(ops, key=lambda op: (-transitions[previous][op], -counts[op], op))
        output = model(torch.tensor([model.ids(tokens[-CONTEXT:])]))[0, -1, columns]
        choice = ops[int(output.topk(3).indices[0])]
        choices = {k: v[i] for k, v in forecasts.items()}
        examples.append(dict(id=key, part=family, expected='OP.' + expected,
                             choices={**choices, 'legacy': 'OP.' + choice, 'frequency': 'OP.' + frequency}))
    if frozen_rows or len(examples) != legacy_report['test_prefixes']:
        raise ValueError('Paired sample differs from the fixed-prefix benchmark.')
    hits = {k: sum(e['choices'][k] == e['expected'] for e in examples) for k in examples[0]['choices']}
    if (hits['legacy'], hits['frequency']) != tuple(legacy_report['scores'][k]['top1'] for k in ('history', 'previous_op_frequency')):
        raise ValueError('Legacy command hit counts do not reproduce.')
    parts = sorted({e['part'] for e in examples})
    index = {part: i for i, part in enumerate(parts)}
    ids = np.array([index[e['part']] for e in examples])
    resample = np.random.default_rng(731).integers(len(parts), size=(10000, len(parts)))
    pairs = [('compact','legacy'), ('large','legacy'), ('compact','frequency'), ('large','frequency'), ('compact','large')]
    return dict(parts=len(parts), prefixes=len(examples), hits=hits, checkpoint_sha256=checkpoints,
                workflow_corpus_sha256=current_hash, baseline_corpus_sha256=digest(raw), frozen_sha256=digest(frozen),
                comparisons={a+'_minus_'+b: paired(a,b,examples,ids,resample) for a,b in pairs},
                protocol='Raw-first-token hits for compact/large from stored, full-condition CUDA predictions with only reserved output tokens suppressed; '
                         'legacy ranks known operation vocabulary, frequency uses training transitions. No CAD replay. '
                         'Recreate stable context-length order from the same corpus before joining by signature and cut position; '
                         'stored predictions alone contain no cut ID. Paired percentile bootstrap draws whole tested parts with '
                         'replacement 10000 times, seed 731, weighting by retained prefixes. Not corrected for multiple comparisons. '
                         'Source has part signatures; project, original author and generator family were not sampling units.', rows=examples)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=DEFAULT)
    cli.add_argument('--out', type=Path, default=DEFAULT / 'paired-public.json')
    args = cli.parse_args()
    torch.set_num_threads(3)
    result = evaluate(args.folder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps({k: v for k,v in result.items() if k in ('parts','prefixes','hits','comparisons')}))
