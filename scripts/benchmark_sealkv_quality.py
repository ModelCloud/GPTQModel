# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare single-token SealKV decode with BF16 on matched WikiText-2 test continuations."""

import argparse
import math

import torch
from benchmark_turboquant_kv import _load_tokens

from gptqmodel import DtypeConfig, GPTQModel, KVBitsConfig, PlacementConfig, SealKVConfig
from gptqmodel.utils.turboquant import make_kv_quant_cache


@torch.inference_mode()
def score(model, windows, context, steps, policy):
    cache = make_kv_quant_cache(model.config, policy)
    start = windows.shape[1] - steps
    model(windows[:, start - context : start], cache=cache, use_cache=True, logits_to_keep=1)
    predictions = []
    for i in range(steps):
        output = model(windows[:, start + i : start + i + 1], cache=cache, use_cache=True)
        predictions.append(output.logits[:, 0].float().log_softmax(-1).cpu())
    if policy and not all(getattr(layer, "_arena_used", 0) for layer in cache.layers):
        raise RuntimeError("The model did not use fused SealKV attention in every layer")
    if policy:
        retained = cache.storage_bytes() + sum(
            tensor.numel() * tensor.element_size() for layer in cache.layers for tensor in (layer.signs, layer.book)
        )
    else:
        retained = sum(t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))
    return torch.stack(predictions, dim=1), retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--contexts", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()
    if min(args.contexts) < 385 or min(args.windows, args.steps) < 1:
        parser.error("use contexts >=385 and positive window and step counts")
    wrapper = GPTQModel.load(args.model, placement=PlacementConfig(device="cuda"), dtypes=DtypeConfig.from_compute(torch.bfloat16))
    width = max(args.contexts) + args.steps + 1
    tokens = _load_tokens(wrapper.tokenizer, "test", args.windows, width)
    windows = tokens.reshape(-1, width)
    if len(windows) != args.windows:
        raise ValueError("The split contains fewer complete windows than requested")
    labels = windows[:, -args.steps :]
    inputs = windows[:, :-1].to(wrapper.model.device)
    print("context,policy,ppl,accuracy_pct,agreement_pct,kl_nats,retained_bytes", flush=True)
    for context in args.contexts:
        for bits in (None, (2, 2), (3, 3), (4, 2), (4, 4)):
            policy = SealKVConfig(bits=KVBitsConfig(*bits)) if bits else None
            logp, retained = score(wrapper.model, inputs, context, args.steps, policy)
            if bits is None:
                reference = logp
            prediction = logp.argmax(-1)
            ppl = math.exp(-logp.gather(-1, labels.unsqueeze(-1)).mean().item())
            accuracy = 100 * (prediction == labels).float().mean().item()
            agreement = 100 * (prediction == reference.argmax(-1)).float().mean().item()
            kl = (reference.exp() * (reference - logp)).sum(-1).mean().item()
            name = f"K{bits[0]}V{bits[1]}" if bits else "BF16"
            print(f"{context},{name},{ppl:.4f},{accuracy:.3f},{agreement:.3f},{kl:.6f},{retained}", flush=True)


if __name__ == "__main__":
    main()
