# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure mixed LoRA requests on a resident, quantized native Gemma, Llama, Mistral, Qwen2 or Qwen3 decoder."""

import argparse
import json
import statistics
import time

import torch

from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, KVCacheConfig, PlacementConfig
from gptqmodel.adapter.adapter import Lora


@torch.inference_mode()
def benchmark(checkpoint, repeats):
    if repeats < 1:
        raise ValueError("Expected at least one repeat")
    model = GPTQModel.load(checkpoint, backend=BACKEND.TORCH, placement=PlacementConfig(device="cuda:0"),
                           dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    model.model.eval()
    torch.manual_seed(42)
    for name, rank in (("a", 8), ("b", 16)):
        projections = {}
        for path, module in model.model.named_modules():
            if path.endswith((".self_attn.q", ".self_attn.v")):
                projections[path] = Lora(
                    rank=rank,
                    lora_A=torch.randn(module.in_features, rank, device="cuda", dtype=torch.float16) * 0.02,
                    lora_B=torch.randn(rank, module.out_features, device="cuda", dtype=torch.float16) * 0.02,
                )
        model.adapters.register(name, projections, dtype=torch.float16)

    prompt = model.tokenizer("The capital of France is")["input_ids"]
    selections = [None, "a", "b", {"a": 0.75, "b": 0.25}]
    tokens = 8

    def run(grouped):
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged"), group_adapters=grouped)
        results = [[] for _ in selections]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for index, selection in enumerate(selections):
            dispatch.submit(index, prompt, max_new_tokens=tokens, adapters=selection)
        for _ in range(len(prompt) + tokens - 1):
            for index, token, _ in dispatch.step():
                results[index].append(token)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if any(len(output) != tokens for output in results):
            raise RuntimeError("Incomplete generation")
        peak = torch.cuda.max_memory_allocated()
        stats = dispatch.cache_stats()
        expected = len(prompt) + tokens - 1 if grouped else 0
        if stats.mixed_adapter_forwards != expected or stats.mixed_adapter_rows != expected * len(selections):
            raise RuntimeError(f"Unexpected mixed selection counts: {stats}")
        return results, stats.text_forwards, elapsed, peak

    baseline, direct_calls, *_ = run(False)
    mixed, mixed_calls, *_ = run(True)
    if baseline != mixed or mixed_calls >= direct_calls:
        raise RuntimeError(f"Unexpected outputs or no batching: {baseline}, {mixed}, {direct_calls}, {mixed_calls}")
    samples = {False: [], True: []}
    peaks = {False: 0, True: 0}
    for grouped in (False, True, True, False) * repeats:
        result, calls, seconds, peak = run(grouped)
        if result != baseline or calls != (mixed_calls if grouped else direct_calls):
            raise RuntimeError("Generated tokens or forward count changed between samples")
        samples[grouped].append(seconds)
        peaks[grouped] = max(peaks[grouped], peak)
    for grouped in (False, True):
        print(json.dumps({
            "grouped": grouped, "requests": len(selections), "prompt_tokens": len(prompt),
            "tokens_per_request": tokens, "calls": mixed_calls if grouped else direct_calls,
            "median_seconds": statistics.median(samples[grouped]), "peak_bytes": peaks[grouped],
            "distinct_outputs": len(set(map(tuple, baseline))),
        }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--repeats", type=int, default=2)
    benchmark(**vars(parser.parse_args()))
