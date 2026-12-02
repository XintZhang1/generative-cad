"""Measure physical GPU headroom and complete training updates for the CAD decoder."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch
from torch.nn import functional as F

from workflow_decoder import WorkflowDecoder


MIB = 1024 ** 2


def free_mib():
    cuda_free = torch.cuda.mem_get_info()[0] // MIB
    try:
        value = subprocess.check_output(
            ['nvidia-smi', '-i', str(torch.cuda.current_device()), '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            text=True, timeout=8,
        )
        return min(int(value.strip()), cuda_free)
    except (OSError, ValueError, subprocess.SubprocessError):
        return cuda_free


def trial(width, layers, heads, context, checkpointed, args, prior):
    gc.collect()
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(0).total_memory
    available = free_mib()
    budget = available - args.reserve_mib
    nparams = (12 * width ** 2 + 4 * width) * layers + width * args.vocab + 2 * width
    params_mib = nparams / MIB
    checkpoint_saves = (layers * 5 + 48) if checkpointed else (layers * 45 + 40)
    # FP32 weights, gradients and two moments cost 16 bytes per parameter.
    # The reserve covers the observed allocator overhead on the desktop GPU.
    estimate = 16.5 * params_mib + (context * width * checkpoint_saves + context * args.vocab * 16) / MIB + 192
    peaks = {(r['layers'], r['context']): r['peak_reserved_mib'] for r in prior
             if r.get('status') == 'trained' and r['width'] == width and r['heads'] == heads
             and r['gradient_checkpointing'] == checkpointed}
    for (depth, length), peak in peaks.items():
        if depth < layers and length < context and (depth, context) in peaks and (layers, length) in peaks:
            growth = max(0, peaks[depth, context] - peak) * layers / depth
            estimate = min(estimate, peaks[layers, length] + growth * 1.25 + 256)
    result = dict(width=width, layers=layers, heads=heads, context=context, gradient_checkpointing=checkpointed,
                  batch_size=1, free_mib_before=available, allocator_limit_mib=budget, estimated_peak_mib=round(estimate), parameters=nparams)
    if estimate > budget:
        return dict(result, status='skipped_memory_estimate')
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget * MIB / total))
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(47)
    model = WorkflowDecoder(args.vocab, width, layers, heads, context).cuda()
    model.gradient_checkpointing = checkpointed
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    tokens = torch.randint(args.vocab, (1, context), device='cuda')
    labels = tokens.roll(-1, 1)
    labels[:, -1] = -100
    times, losses = [], []
    for _ in range(args.steps):
        torch.cuda.synchronize()
        begin = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = F.cross_entropy(model(tokens).flatten(0, 1), labels.flatten())
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        times.append(perf_counter() - begin)
        losses.append(float(loss.detach()))
    state_count = len(optimizer.state)
    assert state_count == sum(1 for _ in model.parameters()) and all(torch.isfinite(torch.tensor(losses)))
    return dict(result, status='trained', steps=len(times), adam_state_tensors_with_moments=state_count,
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / MIB, 1),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved() / MIB, 1),
                free_mib_after=free_mib(), times_s=times, losses=losses,
                warm_tokens_per_s=round((len(times) - 1) * context / sum(times[1:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('out/workflow-decoder/capacity.json'))
    parser.add_argument('--vocab', type=int, default=1024)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--reserve-mib', type=int, default=768)
    flags = parser.parse_args()
    if flags.steps < 2 or flags.vocab < 2 or flags.reserve_mib < 0:
        parser.error('Require at least two updates, two tokens and a nonnegative memory reserve.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error('This probe requires a CUDA device with bfloat16 support.')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    configs = [(512, 8, 8, 1024, False), (768, 12, 12, 2048, False), (768, 12, 12, 4096, True),
               (1024, 12, 16, 4096, True), (1024, 12, 16, 8192, True), (1024, 16, 16, 4096, True),
               (1024, 16, 16, 8192, True), (1024, 20, 16, 4096, True), (1024, 20, 16, 8192, True),
               (1024, 16, 16, 1536, False), (1024, 20, 16, 1536, False), (1024, 20, 16, 768, False), (1024, 22, 16, 2048, True),
               (1024, 24, 16, 2048, True), (768, 12, 12, 16384, True), (768, 12, 12, 32768, True)]
    result = dict(gpu=torch.cuda.get_device_name(), total_mib=torch.cuda.get_device_properties(0).total_memory // MIB,
                  torch=torch.__version__, cuda=torch.version.cuda, dtype='fp32 parameters and AdamW state, bf16 autocast',
                  optimizer='fused AdamW', vocab=flags.vocab, reserve_mib=flags.reserve_mib,
                  scope='Random tokens. Warm step timing excludes initialization. Search covers listed configurations only.', trials=[])
    flags.out.parent.mkdir(parents=True, exist_ok=True)
    for config in configs:
        try:
            item = trial(*config, flags, result['trials'])
        except torch.OutOfMemoryError:
            item = dict(config=config, status='allocator_limit_reached')
        result['trials'].append(item)
        print(json.dumps(item), flush=True)
        flags.out.write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
