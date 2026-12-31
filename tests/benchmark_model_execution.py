# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare independent and fused full-model generation on a local Torch GPTQ checkpoint."""

import argparse
import json
import statistics
import time

import torch

from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
from gptqmodel.adapter.adapter import Lora


@torch.inference_mode()
def benchmark(checkpoint, prompt, tokens, repeats, rank):
    if tokens < 1 or repeats < 1 or rank < 0:
        raise ValueError("Expected positive tokens and repeats, and a nonnegative rank")
    model = GPTQModel.load(checkpoint, backend=BACKEND.TORCH, placement=PlacementConfig(device="cuda:0"),
                           dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    model.model.eval()
    ids = model.tokenizer(prompt, return_tensors="pt")["input_ids"].cuda()
    mask = torch.ones_like(ids)
    torch.manual_seed(42)
    if rank:
        for path, entry in model.execution_plan().to_dict().items():
            if entry["kernel"] != "TorchLinear" or path.split(".")[-1] not in {"q", "k", "v", "gate", "up"}:
                continue
            module = model.model.get_submodule(path)
            module.adapter = Lora(
                rank=rank,
                lora_A=torch.randn(module.in_features, rank, device=ids.device, dtype=torch.float16) * 0.002,
                lora_B=torch.randn(rank, module.out_features, device=ids.device, dtype=torch.float16) * 0.002,
            )

    def generate():
        return model.generate(ids, attention_mask=mask, max_new_tokens=tokens, min_new_tokens=tokens,
                              do_sample=False, use_cache=True)

    def measure():
        result = generate()
        torch.cuda.synchronize()
        start_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            output = generate()
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
            torch.testing.assert_close(output, result)
            del output
        return result, {"seconds": statistics.median(samples), "resident_bytes": start_bytes,
                            "peak_bytes": torch.cuda.max_memory_allocated()}

    def logits():
        return model.model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float().cpu()

    expected_logits = logits()
    expected, direct = measure()
    plan = model.fuse()
    if not plan.groups:
        raise RuntimeError("Checkpoint has no eligible fusion groups")
    actual_logits = logits()
    if not torch.isfinite(actual_logits).all() or not torch.isfinite(expected_logits).all():
        raise ValueError("Non-finite logits")
    error = (expected_logits - actual_logits).abs().max().item()
    agreement = (expected_logits.argmax(-1) == actual_logits.argmax(-1)).float().mean().item()
    if rank and not all(module.adapter is not None for group in plan.groups for module in group.modules):
        raise RuntimeError("Expected static LoRA on all fused projections")
    calls = [group.calls for group in plan.groups]
    actual, fused = measure()
    torch.testing.assert_close(actual, expected)
    if actual.shape[-1] != ids.size(1) + tokens:
        raise RuntimeError("Generation returned an unexpected sequence length")
    if not all(group.calls > count for group, count in zip(plan.groups, calls, strict=True)):
        raise RuntimeError("Some planned groups never executed")
    print(json.dumps({"groups": len(plan.groups), "rank": rank, "prompt_tokens": ids.size(1),
                      "max_logit_error": error, "top1_agreement": agreement, "generated_tokens": tokens,
                      "direct": direct, "fused": fused, "exact_tokens": True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt", default="The capital of France is Paris. The capital of Germany is Berlin. " * 8)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rank", type=int, default=8)
    benchmark(**vars(parser.parse_args()))
