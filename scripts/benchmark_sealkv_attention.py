# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Time one Qwen3-8B-shaped single-query attention layer over the same cached K/V."""

import argparse
import statistics

import torch
import torch.nn.functional as F
from transformers import LlamaConfig

from gptqmodel import SealKVConfig
from gptqmodel.utils.sealkv_cuda import _packed_attention
from gptqmodel.utils.turboquant import make_kv_quant_cache


def median_ms(fn, repeats):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples)


@torch.inference_mode()
def run(batch, length, kb, vb, repeats):
    dim, qheads, kvheads = 128, 32, 8
    blocks = (length - 384) // 16
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **kw)
    sink = {n: torch.randn(batch, kvheads, 128, dim, **kw) for n in ("k", "v")}
    tail = {n: torch.randn(batch, kvheads, 256, dim, **kw) for n in ("k", "v")}
    cfg = LlamaConfig(head_dim=dim, num_attention_heads=qheads, num_key_value_heads=kvheads, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(kb, vb)).layers[0]
    layer.lazy_initialization(sink["k"], sink["v"])
    arena, dense = {}, {}
    for name, bits in (("k", kb), ("v", vb)):
        shape = (blocks, batch, kvheads)
        arena[name + "_codes"] = torch.randint(256, (*shape, 16, dim * bits // 8), device="cuda", dtype=torch.uint8)
        arena[name + "_mean"] = torch.randint(256, (*shape, 1, dim // 2), device="cuda", dtype=torch.uint8)
        arena[name + "_step"] = torch.full((*shape, 1, 1), 0.125, **kw)
        arena[name + "_scale"] = torch.full((*shape, 16, 1), 0.5, **kw)
        x = torch.empty(batch, kvheads, length, dim, **kw)
        x[:, :, :128] = sink[name]
        x[:, :, -256:] = tail[name]
        # Materialize the identical packed fixture once for the BF16 SDPA baseline.
        for start in range(0, blocks, 16):
            end = min(start + 16, blocks)
            chunk = {k: t[start:end].flatten(0, 1) for k, t in arena.items() if k.startswith(name)}
            rows = layer._read(chunk, name, bits).view(end - start, batch, kvheads, 16, dim)
            x[:, :, 128 + start * 16 : 128 + end * 16] = rows.permute(1, 2, 0, 3, 4).flatten(2, 3)
        dense[name] = x

    def packed_decode():
        return _packed_attention(q, sink, tail, arena, blocks, layer.book, layer.signs, kb, vb, None, dim**-0.5)

    def dense_decode():
        return F.scaled_dot_product_attention(q, dense["k"], dense["v"], enable_gqa=True)

    torch.testing.assert_close(packed_decode().float(), dense_decode().float(), rtol=0.02, atol=0.003)
    dense_ms = median_ms(dense_decode, repeats)
    packed_ms = median_ms(packed_decode, repeats)
    print(f"{batch},{length},{kb},{vb},{dense_ms:.4f},{packed_ms:.4f},{dense_ms / packed_ms:.2f}", flush=True)


@torch.inference_mode()
def cache_size(batch, length, kb, vb):
    """Measure a live Qwen3-8B-shaped layer after prefill and one fused decode."""
    dim, heads = 128, 8
    cfg = LlamaConfig(head_dim=dim, num_attention_heads=32, num_key_value_heads=heads, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, SealKVConfig(kb, vb)).layers[0]
    keys, values = (torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    layer.update(keys[..., :-1, :], values[..., :-1, :])
    q = torch.randn(batch, 32, 1, dim, device=keys.device, dtype=keys.dtype)
    layer._decode_attention(q, keys[..., -1:, :], values[..., -1:, :], None, dim**-0.5)
    dense_bytes = sum(t.numel() * t.element_size() for t in (keys, values))
    packed_bytes = layer.storage_bytes() + sum(t.numel() * t.element_size() for t in (layer.signs, layer.book))
    print(
        f"{batch},{length},{kb},{vb},{dense_bytes},{packed_bytes},{100 * (1 - packed_bytes / dense_bytes):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--context", type=int, nargs="+", default=[16384, 65536])
    parser.add_argument("--bits", type=int, choices=[2, 3, 4], nargs="+", default=[2, 3, 4])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--cache-size", action="store_true", help="measure live cache storage instead of latency")
    args = parser.parse_args()
    if min(args.batch) < 1 or args.repeats < 1 or any(n <= 384 or n % 16 for n in args.context):
        parser.error("use positive batches and repeats, and contexts divisible by 16 above 384")
    torch.manual_seed(42)
    if args.cache_size:
        print("batch,context,key_bits,value_bits,bf16_bytes,sealkv_bytes,saved_pct")
    else:
        print("batch,context,key_bits,value_bits,bf16_ms,packed_ms,speedup")
    for batch in args.batch:
        for context in args.context:
            for bits in args.bits:
                if args.cache_size:
                    cache_size(batch, context, bits, bits)
                else:
                    run(batch, context, bits, bits, args.repeats)
            if args.cache_size and 4 in args.bits and 2 in args.bits:
                cache_size(batch, context, 4, 2)
