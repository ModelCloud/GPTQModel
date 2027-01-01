#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end scoring for the TurboQuant runtime KV cache.

The script keeps the weights dense and compares only the cache policy:

* WikiText-2 perplexity over disjoint 2048-token windows, scored twice: once
  with a fresh TurboQuant cache per window (prefill path) and once with a
  prompt followed by token-by-token continuation (decode path);
* packed cache bytes versus a dense FP16/BF16 cache at 2K/4K/8K context;
* greedy decode throughput after a 2K prompt.

Example:
    python scripts/benchmark_turboquant_kv.py \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --configs dense,tq-4/3,tq-3/2
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from gptqmodel import DtypeConfig, GPTQModel, HubConfig, KVBitsConfig, KVCacheConfig, PlacementConfig, TurboQuantConfig
from gptqmodel.models.ports.runtime import DynamicCache
from gptqmodel.utils.dataset_loader import load_dataset
from gptqmodel.utils.torch import torch_sync
from gptqmodel.utils.turboquant import make_turboquant_cache
from gptqmodel_torch.tokenization._framework import load_tokenizer


WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"


def _policy(name: str) -> TurboQuantConfig | None:
    if name == "dense":
        return None
    if not name.startswith("tq-"):
        raise ValueError(f"Unsupported config {name!r}; use dense or tq-KEY/VALUE")
    body = name.removeprefix("tq-")
    center_keys = True
    if body.endswith("-nocenter"):
        body = body.removesuffix("-nocenter")
        center_keys = False
    key_bits, value_bits = body.split("/")
    return TurboQuantConfig(
        bits=KVBitsConfig(int(key_bits), int(value_bits)),
        center_keys=center_keys,
    )


def _load_tokens(tokenizer, split: str, rows: int, seq_len: int) -> torch.Tensor:
    dataset = load_dataset(WIKITEXT_DATASET, WIKITEXT_CONFIG, local_only=False, split=split)
    text = "\n\n".join(row["text"] for row in dataset)
    tokens = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=rows * seq_len,
    ).input_ids
    usable = (tokens.shape[1] // seq_len) * seq_len
    if usable < seq_len:
        raise RuntimeError(f"Only {tokens.shape[1]} tokens available for split {split!r}.")
    return tokens[:, :usable]


def _nll(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, int]:
    loss = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        reduction="sum",
    )
    return float(loss), int(labels.numel())


@torch.inference_mode()
def _prefill_perplexity(model, tokens: torch.Tensor, seq_len: int, policy) -> float:
    total_nll = 0.0
    total_tokens = 0
    for start in range(0, tokens.shape[1] - 1, seq_len):
        window = tokens[:, start : start + seq_len].to(model.device)
        if window.shape[1] < 2:
            continue
        if policy is None:
            output = model(
                window,
                cache=DynamicCache(config=model.config),
                use_cache=True,
            )
        else:
            cache = make_turboquant_cache(model.config, policy)
            output = model(window, cache=cache, use_cache=True)
        loss, count = _nll(output.logits[:, :-1], window[:, 1:])
        total_nll += loss
        total_tokens += count
    return math.exp(total_nll / total_tokens)


@torch.inference_mode()
def _decode_continuation(model, prompt: torch.Tensor, continuation: torch.Tensor, policy):
    prompt = prompt.to(model.device)
    continuation = continuation.to(model.device)
    if policy is None:
        cache = DynamicCache(config=model.config)
    else:
        cache = make_turboquant_cache(model.config, policy)

    output = model(prompt, cache=cache, use_cache=True)
    total_nll, count = _nll(output.logits[:, -1], continuation[:, 0])
    started = time.perf_counter()
    for index in range(continuation.shape[1] - 1):
        output = model(
            continuation[:, index : index + 1],
            cache=output.cache,
            use_cache=True,
        )
        loss, step_count = _nll(output.logits[:, -1], continuation[:, index + 1])
        total_nll += loss
        count += step_count
    elapsed = time.perf_counter() - started
    return math.exp(total_nll / count), (continuation.shape[1] - 1) / elapsed


@torch.inference_mode()
def _decode_perplexity(model, tokens: torch.Tensor, prompt_len: int, decode_tokens: int, policy):
    total_nll = 0.0
    total_tokens = 0
    windows = tokens.shape[1] // (prompt_len + decode_tokens)
    for window_index in range(windows):
        start = window_index * (prompt_len + decode_tokens)
        prompt = tokens[:, start : start + prompt_len]
        continuation = tokens[:, start + prompt_len : start + prompt_len + decode_tokens]
        if continuation.shape[1] < 2:
            continue
        # ``_decode_continuation`` returns the continuation PPL and its
        # measured tokens/second; recompute the NLL denominator from its inputs.
        ppl, _ = _decode_continuation(model, prompt, continuation, policy)
        total_nll += math.log(ppl) * continuation.shape[1]
        total_tokens += continuation.shape[1]
    return math.exp(total_nll / total_tokens)


@torch.inference_mode()
def _decode_throughput(model, prompt: torch.Tensor, steps: int, policy) -> float:
    prompt = prompt.to(model.device)
    if policy is None:
        cache = DynamicCache(config=model.config)
    else:
        cache = make_turboquant_cache(model.config, policy)
    output = model(prompt, cache=cache, use_cache=True)
    token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
    torch_sync(model.device)
    started = time.perf_counter()
    for _ in range(steps):
        output = model(token, cache=output.cache, use_cache=True)
        token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
    torch_sync(model.device)
    elapsed = time.perf_counter() - started
    return steps / elapsed


def _cache_bytes(model, policy, lengths, dtype) -> dict[int, int]:
    config = model.config
    layers = len(make_turboquant_cache(config, policy or TurboQuantConfig()).layers)
    heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    result = {}
    for length in lengths:
        cache = make_turboquant_cache(config, policy or TurboQuantConfig())
        shape = (1, heads, length, head_dim)
        key = torch.randn(shape, device=model.device, dtype=dtype)
        value = torch.randn(shape, device=model.device, dtype=dtype)
        for layer_index in range(layers):
            cache.update(key, value, layer_index)
        result[length] = cache.storage_bytes()
    return result


def _dense_bytes(model, lengths, dtype) -> dict[int, int]:
    config = model.config
    layers = config.num_hidden_layers
    heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    itemsize = torch.tensor([], dtype=dtype).element_size()
    return {length: 2 * layers * heads * length * head_dim * itemsize for length in lengths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--configs", default="dense,tq-4/3,tq-3/2")
    parser.add_argument("--eval-rows", type=int, default=16)
    parser.add_argument("--eval-seq-len", type=int, default=2048)
    parser.add_argument("--decode-prompt-len", type=int, default=2048)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--decode-windows", type=int, default=2)
    parser.add_argument("--context-lengths", default="2048,4096,8192")
    parser.add_argument("--throughput-prompt-len", type=int, default=2048)
    parser.add_argument("--throughput-tokens", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("/tmp/turboquant_kv.json"))
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    torch.cuda.set_device(device)
    dtype = getattr(torch, args.dtype)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = load_tokenizer(
        args.model, local_files_only=args.local_files_only
    )
    tokens = _load_tokens(tokenizer, "test", args.eval_rows, args.eval_seq_len)
    decode_tokens = _load_tokens(
        tokenizer,
        "test",
        args.decode_windows,
        args.decode_prompt_len + args.decode_tokens,
    )

    model = GPTQModel.load(
        args.model,
        placement=PlacementConfig(device=args.device),
        dtypes=DtypeConfig.from_compute(dtype),
        hub=HubConfig(offline=args.local_files_only),
    )
    lengths = [int(item) for item in args.context_lengths.split(",") if item.strip()]
    dense_bytes = _dense_bytes(model.model, lengths, dtype)

    rows = []
    for name in [item.strip() for item in args.configs.split(",") if item.strip()]:
        policy = _policy(name)
        model.configure_kv(KVCacheConfig(quantization=policy))
        prefill_ppl = _prefill_perplexity(model.model, tokens, args.eval_seq_len, policy)
        decode_ppl = _decode_perplexity(
            model.model,
            decode_tokens,
            args.decode_prompt_len,
            args.decode_tokens,
            policy,
        )
        packed = dense_bytes if policy is None else _cache_bytes(model.model, policy, lengths, dtype)
        row = {
            "config": name,
            "prefill_ppl": prefill_ppl,
            "decode_ppl": decode_ppl,
            "cache_bytes": packed,
            "dense_cache_bytes": dense_bytes,
        }
        prompt = tokens[:, : args.throughput_prompt_len]
        row["decode_tokens_per_second"] = _decode_throughput(
            model.model, prompt, args.throughput_tokens, policy
        )
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    args.output.write_text(json.dumps({"model": args.model, "rows": rows}, indent=2))

    print("\n| Config | Prefill PPL | Decode PPL | 2K cache | 4K cache | 8K cache |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        packed = row["cache_bytes"]
        cells = " | ".join(
            f"{packed[length] / 2**20:.2f} MiB" for length in lengths
        )
        print(
            f"| {row['config']} | {row['prefill_ppl']:.4f} | {row['decode_ppl']:.4f} | {cells} |"
        )


if __name__ == "__main__":
    main()
