# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Time one Qwen3-8B-shaped single-query attention layer over the same cached K/V."""

import argparse
import statistics
from itertools import product

import torch
import torch.nn.functional as F

from gptqmodel import KVBitsConfig, SealKVConfig
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.utils.sealkv_cuda import _packed_attention
from gptqmodel.utils.turboquant import make_kv_quant_cache


def median_ms(fn, repeats, *, cuda_graph=False):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    if cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = fn()
        fn = graph.replay
    samples = []
    for _ in range(repeats):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    if cuda_graph:
        del output
    return statistics.median(samples)


@torch.inference_mode()
def run(batch, length, policy, repeats, strips, cuda_graph, decode_step=False):
    kb, vb = policy.bits.key, policy.bits.value
    dim, qheads, kvheads = 128, 32, 8
    blocks = (length - 384) // 16
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, qheads, 1, dim, **kw)
    sink = {n: torch.randn(batch, kvheads, 128, dim, **kw) for n in ("k", "v")}
    tail = {n: torch.randn(batch, kvheads, 256, dim, **kw) for n in ("k", "v")}
    cfg = LlamaConfig(head_dim=dim, num_attention_heads=qheads, num_key_value_heads=kvheads, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, policy).layers[0]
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

    def dense_decode():
        return F.scaled_dot_product_attention(q, dense["k"], dense["v"], enable_gqa=True)

    expected = dense_decode().float()
    if decode_step:
        old_tail = {name: x[..., :-1, :].contiguous() for name, x in tail.items()}
        key, value = (tail[name][..., -1:, :] for name in ("k", "v"))
        chunks = [sink, *[{name: x[i] for name, x in arena.items()} for i in range(blocks)], old_tail]
        layer._arena = arena
        layer._arena_used = blocks

        def steady_decode():
            chunks[-1] = old_tail
            layer._chunks = chunks
            layer._seq_len = length - 1
            return layer._decode_attention(q, key, value, None, dim**-0.5)

        torch.testing.assert_close(steady_decode().float(), expected, rtol=0.02, atol=0.003)
        print(f"{batch},{length},{kb},{vb},{median_ms(steady_decode, repeats):.4f}", flush=True)
        return

    dense_ms = median_ms(dense_decode, repeats, cuda_graph=cuda_graph)
    for strip in strips:
        def packed_decode():
            return _packed_attention(
                q, sink, tail, arena, blocks, layer.book_lookup, layer.signs, kb, vb, None, dim**-0.5,
                workspace=layer._attention_workspace, strip=strip,
            )

        torch.testing.assert_close(packed_decode().float(), expected, rtol=0.02, atol=0.003)
        packed_ms = median_ms(packed_decode, repeats, cuda_graph=cuda_graph)
        print(f"{batch},{length},{kb},{vb},{strip or 'auto'},{dense_ms:.4f},{packed_ms:.4f},{dense_ms / packed_ms:.2f}",
              flush=True)


@torch.inference_mode()
def seal_latency(batch, policy, repeats):
    kb, vb = policy.bits.key, policy.bits.value
    dim, heads = 128, 8
    cfg = LlamaConfig(head_dim=dim, num_attention_heads=32, num_key_value_heads=heads, num_hidden_layers=1)
    keys, values = (torch.randn(batch, heads, 657, dim, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    def measure(length):
        layer = make_kv_quant_cache(cfg, policy).layers[0]
        layer.update(keys[..., :length, :], values[..., :length, :])
        if length == 656:
            # 17 live blocks leave room in the rounded 32-block arena.
            layer._arena = layer._stage_arena(layer._chunks)
            layer._arena_used = len(layer._chunks) - 2

        def append():
            chunks = layer._stage(keys[..., length:length + 1, :], values[..., length:length + 1, :])
            layer._stage_arena(chunks)

        return median_ms(append, repeats)

    print(f"{batch},{kb},{vb},{measure(383):.4f},{measure(384):.4f},{measure(656):.4f}", flush=True)


@torch.inference_mode()
def prefill_seal_latency(batch, length, policy, repeats):
    kb, vb = policy.bits.key, policy.bits.value
    dim, heads = 128, 8
    cfg = LlamaConfig(head_dim=dim, num_attention_heads=32, num_key_value_heads=heads, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, policy).layers[0]
    keys, values = (torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    layer.lazy_initialization(keys, values)
    elapsed = median_ms(lambda: layer._stage(keys, values), repeats)
    print(f"{batch},{length},{kb},{vb},{elapsed:.4f}", flush=True)


@torch.inference_mode()
def materialize_latency(batch, length, policy, repeats):
    kb, vb = policy.bits.key, policy.bits.value
    dim, heads = 128, 8
    cfg = LlamaConfig(head_dim=dim, num_attention_heads=32, num_key_value_heads=heads, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, policy).layers[0]
    keys, values = (torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    layer.update(keys, values)
    prefill_ms = median_ms(layer.materialize, repeats)
    layer._arena = layer._stage_arena(layer._chunks)
    layer._arena_used = len(layer._chunks) - 2
    arena_ms = median_ms(layer.materialize, repeats)
    print(f"{batch},{length},{kb},{vb},{prefill_ms:.4f},{arena_ms:.4f}", flush=True)


@torch.inference_mode()
def cache_size(batch, length, policy):
    """Measure a live Qwen3-8B-shaped layer after prefill and one fused decode."""
    kb, vb = policy.bits.key, policy.bits.value
    dim, heads = 128, 8
    cfg = LlamaConfig(head_dim=dim, num_attention_heads=32, num_key_value_heads=heads, num_hidden_layers=1)
    layer = make_kv_quant_cache(cfg, policy).layers[0]
    keys, values = (torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    layer.update(keys[..., :-1, :], values[..., :-1, :])
    q = torch.randn(batch, 32, 1, dim, device=keys.device, dtype=keys.dtype)
    layer._decode_attention(q, keys[..., -1:, :], values[..., -1:, :], None, dim**-0.5)
    dense_bytes = sum(t.numel() * t.element_size() for t in (keys, values))
    packed_bytes = layer.storage_bytes() + sum(
        t.numel() * t.element_size() for t in (layer.signs, layer.book, layer.book_lookup)
    )
    print(
        f"{batch},{length},{kb},{vb},{dense_bytes},{packed_bytes},{100 * (1 - packed_bytes / dense_bytes):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--context", type=int, nargs="+", default=[16384, 65536])
    parser.add_argument("--bits", type=int, choices=[2, 3, 4], nargs="+", default=[2, 3, 4])
    parser.add_argument("--all-pairs", action="store_true", help="benchmark every combination of selected K/V bit widths")
    parser.add_argument("--codebook", choices=["cptc", "1mad", "cptc-rate2", "cptc-rate3"], default="cptc",
                        help="shared K/V codebook preset")
    parser.add_argument("--repeats", type=int, default=9)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cache-size", action="store_true", help="measure live cache storage instead of latency")
    modes.add_argument("--seal-latency", action="store_true", help="time append and arena staging with and without sealing")
    modes.add_argument("--decode-step", action="store_true", help="time a non-sealing decode step including cache append")
    modes.add_argument("--prefill-seal", action="store_true", help="time packed-cache construction on an initial prefill")
    modes.add_argument("--materialize", action="store_true", help="time reconstruction of an existing packed cache")
    parser.add_argument("--strip", type=int, choices=[1, 2, 4, 8, 16, 32], nargs="+",
                        help="override the number of packed tiles per attention split")
    parser.add_argument("--cuda-graph", action="store_true", help="measure attention via CUDA graph replay")
    args = parser.parse_args()
    if args.cuda_graph and (args.cache_size or args.seal_latency or args.decode_step or args.prefill_seal or args.materialize):
        parser.error("--cuda-graph applies to attention-only timing")
    if args.decode_step and args.strip:
        parser.error("--decode-step uses the runtime split schedule")
    if min(args.batch) < 1 or args.repeats < 1 or any(n <= 384 or n % 16 for n in args.context):
        parser.error("use positive batches and repeats, and contexts divisible by 16 above 384")
    torch.manual_seed(42)
    widths = list(dict.fromkeys(args.bits))
    if args.all_pairs:
        settings = list(product(widths, repeat=2))
    else:
        settings = [(bits, bits) for bits in widths]
        if 4 in widths and 2 in widths:
            settings.append((4, 2))
    policies = [SealKVConfig(bits=KVBitsConfig(kb, vb), codebook=args.codebook) for kb, vb in settings]
    if args.seal_latency:
        print("batch,key_bits,value_bits,append_ms,append_and_first_seal_ms,append_and_steady_seal_ms")
        for batch in args.batch:
            for policy in policies:
                seal_latency(batch, policy, args.repeats)
    else:
        if args.cache_size:
            print("batch,context,key_bits,value_bits,bf16_bytes,sealkv_bytes,saved_pct")
        elif args.decode_step:
            print("batch,context,key_bits,value_bits,decode_step_ms")
        elif args.prefill_seal:
            print("batch,context,key_bits,value_bits,prefill_seal_ms")
        elif args.materialize:
            print("batch,context,key_bits,value_bits,prefill_materialize_ms,arena_materialize_ms")
        else:
            print("batch,context,key_bits,value_bits,strip,bf16_ms,packed_ms,speedup")
        for batch in args.batch:
            for context in args.context:
                for policy in policies:
                    if args.cache_size:
                        cache_size(batch, context, policy)
                    elif args.prefill_seal:
                        prefill_seal_latency(batch, context, policy, args.repeats)
                    elif args.materialize:
                        materialize_latency(batch, context, policy, args.repeats)
                    else:
                        run(batch, context, policy, args.repeats, args.strip or [None], args.cuda_graph, args.decode_step)
