"""Measure offline proposal throughput on a queue of different held-out CAD tasks."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from workflow_runtime import WorkflowPredictor, decode_queue
from workflow_train import read_rows, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--float-checkpoint', type=Path, required=True)
    parser.add_argument('--int8-checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-domain', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--length-window', type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = read_rows(args.data)
    rng = random.Random(2109)
    families_by_domain = []
    for domain in ('penetration', 'assembly', 'cae_prep'):
        eligible = [r for r in rows if r['split']=='test' and r['domain']==domain]
        rng.shuffle(eligible)
        families = {}
        for row in eligible:
            families.setdefault(row['family'],row)
        chosen = list(families.values())[:args.per_domain]
        if len(chosen) != args.per_domain:
            raise ValueError(f'Insufficient held-out families for {domain}')
        families_by_domain.append(chosen)
    selected = [row for trio in zip(*families_by_domain) for row in trio]
    if not selected or args.repeats < 1 or args.length_window < 16:
        raise ValueError('Use a nonempty queue, positive repeats and a window of at least 16')
    queue = [(i,0,row) for i,row in enumerate(selected)]
    models = {tag: WorkflowPredictor.load(path,'cpu') for tag,path in [('float',args.float_checkpoint),('int8',args.int8_checkpoint)]}
    for engine in models.values():
        engine.batch([selected[0]['context']])
        engine.batch([r['context'] for r in selected[:16]])
    groups=defaultdict(list)
    options=[(tag, size, window) for tag in models for size,window in ((1,0),(16,0),(16,args.length_window))]
    predictions = {}
    for trial in range(args.repeats):
        rng.shuffle(options)
        for tag,size,window in options:
            start=perf_counter()
            records = list(decode_queue(models[tag], queue, size, length_window=window))
            elapsed=perf_counter()-start
            if [item[0][0] for item in records] != list(range(len(selected))):
                raise AssertionError('The output order differs from arrival order')
            results = [item[1] for item in records]
            key = (tag,size,window)
            if key in predictions and predictions[key] != results:
                raise AssertionError('Nondeterministic greedy output with the same batch configuration')
            predictions[key] = results
            exact=sum(p['ended'] and p['tokens']==r['target'] for p,r in zip(results,selected))
            groups[key].append(dict(elapsed_s=elapsed,exact=exact))
    table=[]
    for (tag,size,window),trials in sorted(groups.items()):
        elapsed=median(t['elapsed_s'] for t in trials)
        baseline = predictions[(tag,16,0)]
        changes = [i for i,(a,b) in enumerate(zip(predictions[(tag,size,window)], baseline)) if a!=b]
        table.append(dict(precision=tag,batch=size,length_window=window,rows=len(selected),trials=trials,
                          median_queue_s=elapsed,proposals_per_s=len(selected)/elapsed,
                          changed_greedy_vs_arrival_batch16=changes,
                          exact_actions_per_s=median(t['exact']/t['elapsed_s'] for t in trials)))
    write_json(args.out,dict(scope='Different held-out synthetic families, alternating penetration, assembly and CAE-prep requests, one per family. Warm four-thread CPU, randomized interleaving; excludes OCCT and model loading. Correctness refers to the complete recorded symbolic next action. INT8 activation scales and greedy output can depend on batch composition.',
                             cpu_threads=4,seed=2109,unique_contexts=len({tuple(r['context']) for r in selected}),
                             rows=[{'family':r['family'],'domain':r['domain']} for r in selected],results=table))
    print(json.dumps(table),flush=True)


if __name__=='__main__':
    main()
