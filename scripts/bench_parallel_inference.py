# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check distributed Llama against an unpartitioned oracle and measure warm requests.

    torchrun --standalone --nproc-per-node=8 -m scripts.bench_parallel_inference --dp 2 --tp 2 --pp 2 --batch 4

Use --check-only for correctness, or --model PATH --dtype bfloat16 --attn sdpa
for a local dense Llama checkpoint. Each worker must fit the reference model.
"""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("dp", 1), ("tp", 1), ("pp", 1), ("batch", 2), ("prompt", 17),
                          ("decode", 5), ("kv-heads", 8), ("warmup", 2), ("runs", 5)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--attn", choices=["eager", "sdpa"], default="eager")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.prompt, args.decode, args.warmup, args.runs, args.dp, args.tp, args.pp) < 1:
        parser.error("Sizes and iteration counts must be positive")
    if args.model is not None and not args.model.is_dir():
        parser.error("--model must be a local checkpoint directory")
    if args.kv_heads < 1 or 8 % args.kv_heads:
        parser.error("--kv-heads must divide 8")
    return args


def build_model(args, device):
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    if args.model:
        model = LlamaForCausalLM.load(str(args.model), attn_implementation=args.attn, dtype=dtype)
    else:
        config = LlamaConfig(
            vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=8,
            num_key_value_heads=args.kv_heads, head_dim=16, num_hidden_layers=4,
            max_position_embeddings=max(512, args.prompt + args.decode), tie_word_embeddings=False,
        )
        config.resolved_attn = args.attn
        model = LlamaForCausalLM(config)
    return model.to(device=device, dtype=dtype).eval()


@torch.inference_mode()
def reference(model, ids, count):
    """Run an ordinary cached greedy decode with no EOS termination."""
    tokens = ids
    cache = None
    parts = [ids]
    for step in range(count):
        out = model(input_ids=tokens, cache=cache, use_cache=True, logits_to_keep=1)
        if step == 0:
            first = out.logits.float().clone()
        cache = out.cache
        tokens = out.logits[:, -1].argmax(-1, keepdim=True)
        parts.append(tokens)
    return first, torch.cat(parts, dim=1)


def maximum(value, device):
    result = torch.tensor(value, device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(result, op=dist.ReduceOp.MAX)
    return result.tolist()


def measure(engine, ids, args):
    device = ids.device
    cuda = device.type == "cuda"

    def elapsed(call):
        if dist.is_initialized():
            dist.barrier()
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        call()
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter() - start

    def run():
        return maximum([
            elapsed(lambda: engine.forward(ids)),
            elapsed(lambda: engine.generate(ids, max_new_tokens=1)),
            elapsed(lambda: engine.generate(ids, max_new_tokens=args.decode)),
        ], device)

    for _ in range(args.warmup):
        run()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    samples = [run() for _ in range(args.runs)]
    prefill, first, full = [statistics.median(column) for column in zip(*samples)]
    delta = statistics.median(total - one for _, one, total in samples)
    generated = args.batch * (args.decode - 1)
    report = {
        "warmup": args.warmup, "runs": args.runs, "prefill_tokens_s": args.batch * args.prompt / prefill,
        "median_ttft_ms": first * 1000, "median_request_ms": full * 1000,
        "request_output_tokens_s": args.batch * args.decode / full,
        "estimated_decode_tokens_s": generated / delta if delta > 0 and generated else None,
    }
    if cuda:
        allocated, reserved = maximum([
            torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device),
        ], device)
        report.update(max_rank_allocated_bytes=int(allocated), max_rank_reserved_bytes=int(reserved))
    return report


def main():
    args = arguments()
    from gptqmodel.distributed import DistributedConfig, DistributedInference, ParallelContext

    modes = (("data", args.dp), ("tensor", args.tp), ("pipeline", args.pp))
    context = ParallelContext.create(tuple(DistributedConfig(mode=m, size=s) for m, s in modes))
    try:
        device = context.device
        model = build_model(args, device)
        ids = torch.randint(3, model.config.vocab_size, (args.batch, args.prompt),
                            generator=torch.Generator().manual_seed(args.seed)).to(device)
        expected_logits, expected_ids = reference(model, ids, args.decode)
        engine = DistributedInference(model, context)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        with torch.inference_mode():
            logits = engine.forward(ids).float()
            result = engine.generate(ids, max_new_tokens=args.decode)
            if logits.shape != expected_logits.shape or result.shape != expected_ids.shape:
                raise AssertionError(f"Unexpected output shapes {logits.shape} and {result.shape}")
            tol = {"float32": 1e-4, "float16": 1e-2, "bfloat16": 0.08}[args.dtype]
            error = (logits - expected_logits).abs()
            mismatch = (result != expected_ids).sum()
            bad = ~torch.isclose(logits, expected_logits, atol=tol, rtol=tol)
            max_error, token_errors, bad_count = maximum(
                [error.max().item(), mismatch.item(), bad.sum().item()], device
            )
            report = {
                "model": str(args.model or "tiny-llama"), "dtype": args.dtype, "attn": args.attn,
                "dp": args.dp, "tp": args.tp, "pp": args.pp, "global_batch": args.batch,
                "prompt": args.prompt, "decode": args.decode, "max_abs_error": max_error,
                "mismatched_tokens": int(token_errors), "out_of_tolerance_logits": int(bad_count),
                "atol": tol, "rtol": tol,
            }
            if bad_count or token_errors:
                raise AssertionError(json.dumps(report))
            del expected_logits, expected_ids, logits, result, error, mismatch, bad
            if not args.check_only:
                report.update(measure(engine, ids, args))
            if context.topology.rank == 0:
                print(json.dumps(report, sort_keys=True), flush=True)
    finally:
        context.close()


if __name__ == "__main__":
    main()
