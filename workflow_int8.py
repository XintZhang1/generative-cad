"""Produce standalone CPU dynamic-qint8 inference weights for the symbolic CAD decoder."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch import nn

from workflow_decoder import WorkflowDecoder


FORMAT = "workflow-decoder-dynamic-qint8/1"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def restore_cpu(data):
    if data.get("format") != FORMAT or data.get("precision") != "dynamic_qint8":
        raise ValueError("Unsupported CPU checkpoint format or projection precision")
    with torch.device("meta"):
        model = WorkflowDecoder(len(data["vocab"]), **data["architecture"])
    buffers = data["decoder_buffers"]
    expected_buffers = dict(model.named_buffers())
    if set(expected_buffers) != set(buffers):
        raise ValueError("Missing or unexpected decoder buffer")
    for name, prototype in expected_buffers.items():
        value = buffers[name]
        if value.dtype != prototype.dtype or value.shape != prototype.shape or value.device.type != "cpu":
            raise ValueError(f"Invalid saved decoder buffer {name}")
        owner, _, local_name = name.rpartition(".")
        model.get_submodule(owner).register_buffer(local_name, value, persistent=False)
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            replacement = torch.ao.nn.quantized.dynamic.Linear(module.in_features, module.out_features,
                                                              module.bias is not None, dtype=torch.qint8)
            packed = data["weights"][name+"._packed_params._packed_params"][0]
            if packed.dtype != torch.qint8 or tuple(packed.shape) != (module.out_features, module.in_features):
                raise ValueError(f"Invalid qint8 projection {name}")
            model.set_submodule(name, replacement)
    model.load_state_dict(data["weights"], strict=True, assign=True)
    return model.eval()


@torch.inference_mode()
def validate_copy(original, restored, vocab, context, output_limit):
    from workflow_runtime import WorkflowPredictor

    # Include source-bank symbols and the prediction boundary in every probe.
    proposed_names = ["TASK", "passage", "ROUTE.ballast", "KERNEL", "ROUTE", "S0", "OUTER_DIAMETER",
                      "S1", "CROSSES", "S3", "HISTORY"]
    lookup = {t:i for i,t in enumerate(vocab)}
    ids = [lookup.get(t, 1) for t in proposed_names]
    while len(ids) + 4 >= context:
        if len(ids) < 2:
            raise ValueError("Context too small for a cached rollout comparison")
        ids.pop(1)
    prompt = torch.tensor([ids + [2], list(reversed(ids)) + [2]])
    before = original(prompt)
    after = restored(prompt)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    a, cache_a = original.prefill(prompt)
    b, cache_b = restored.prefill(prompt)
    torch.testing.assert_close(b, a, rtol=0, atol=0)
    tokens = prompt
    maximum_full_vs_cache = (b - after[:,-1]).abs().max().item()
    for token_name in ("OP.derive_bore", "REL.sum", "S1"):
        step = torch.full((2,1), lookup.get(token_name, 1), dtype=torch.long)
        a, cache_a = original.decode_step(step, cache_a)
        b, cache_b = restored.decode_step(step, cache_b)
        torch.testing.assert_close(b, a, rtol=0, atol=0)
        tokens = torch.cat((tokens,step), dim=1)
        maximum_full_vs_cache = max(maximum_full_vs_cache, (b-restored(tokens)[:,-1]).abs().max().item())
    p = WorkflowPredictor(original, vocab, context, "cpu", output_limit)
    q = WorkflowPredictor(restored, vocab, context, "cpu", output_limit)
    contexts = [proposed_names, proposed_names, [*proposed_names, "EVENT", "OP.locate_crossing", "S0", "S3"]]
    equal_batch = p.batch(contexts[:2]) == q.batch(contexts[:2])
    mixed_batch = p.batch(contexts[1:]) == q.batch(contexts[1:])
    if not equal_batch or not mixed_batch:
        raise AssertionError("Standalone and on-demand quantization decoded differently")
    return {"identical_full_logits": True, "identical_prefill_logits": True, "identical_cached_steps": 3,
            "equal_length_batch_matches": equal_batch, "mixed_length_batch_matches": mixed_batch,
            "within_restored_backend_full_vs_cache_logit_max_abs": maximum_full_vs_cache}


def export(source, target):
    from workflow_runtime import WorkflowPredictor

    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or target.exists():
        raise FileExistsError("Choose a new qint8 output path")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = torch.load(source, map_location="cpu", weights_only=True)
    if data.get("format") == FORMAT:
        raise ValueError("Input is already a CPU INT8 deployment file")
    architecture, vocab, output_limit = data["architecture"], data["vocab"], data["output_limit"]
    provenance = {k:data[k] for k in ("schema", "selected_step", "corpus_sha256") if k in data}
    source_embedding_dtype = str(data["weights"]["word.weight"].dtype)
    model = WorkflowDecoder(vocab_size=len(vocab), **architecture)
    model.load_state_dict(data["weights"])
    del data
    # RoPE and pointer buffers are nonpersistent in training checkpoints. Saving them
    # lets CPU deployment restore the scaffold without initializing full float weights.
    buffers = dict(model.named_buffers())
    original = torch.ao.quantization.quantize_dynamic(model.eval(), {nn.Linear}, dtype=torch.qint8, inplace=True)
    converted = {name: m for name,m in original.named_modules() if isinstance(m, torch.ao.nn.quantized.dynamic.Linear)}
    if not converted:
        raise ValueError("No qint8 projection was produced")
    source_hash = digest(source)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp)/"deployment.pt"
        torch.save({"format": FORMAT, "precision":"dynamic_qint8", "torch_version":str(torch.__version__),
                    "source_sha256":source_hash,"architecture":architecture, "vocab":vocab,
                    "training_provenance":provenance,"output_limit":output_limit,
                    "decoder_buffers":buffers, "weights":original.state_dict()},staged)
        start = perf_counter()
        restored = WorkflowPredictor.load(staged,device="cpu")
        load_s = perf_counter() - start
        parity = validate_copy(original, restored.model, vocab, architecture["context"], output_limit)
        size = staged.stat().st_size
        destination_hash = digest(staged)
        staged.rename(target)
    return {"format":FORMAT, "source":str(source.resolve()), "standalone":str(target.resolve()),
            "source_sha256":source_hash,"standalone_sha256":destination_hash,
            "source_file_bytes":source.stat().st_size,"standalone_file_bytes":size,
            "size_ratio_source_over_qint8":source.stat().st_size/size, "training_provenance":provenance,
            "source_file_embedding_dtype":source_embedding_dtype,
            "projection_modules":len(converted),"embedding_dtype":str(original.word.weight.dtype),
            "pointer_present":original.pointer is not None, "architecture":architecture,
            "torch":str(torch.__version__), "engine":torch.backends.quantized.engine, "cpu":platform.processor(),
            "warm_page_cache_single_load_s":load_s,"parity_against_on_demand_cpu_int8":parity}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("target",type=Path)
    cli.add_argument("--report",type=Path)
    cli.add_argument("--threads",type=int,default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    result = export(args.source,args.target)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,ensure_ascii=False))
