# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure SealKV CUDA encode scratch, arena growth, batch transforms and latency.

Run this script against a checkout before and after a memory change to compare
peak and retained device memory, the shared encode scratch, arena growth,
batch repeat staging, and sealing/decode time on the Qwen3-8B attention
geometry.
"""

import argparse
import ctypes
import gc
import json
import statistics

import torch

from gptqmodel import KVBitsConfig, SealKVConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig
from gptqmodel.utils import sealkv_cuda
from gptqmodel.utils.turboquant import make_kv_quant_cache


MIB = 1024 * 1024


def make_layer(batch, heads, qheads, dim, kb, vb):
    cfg = LlamaConfig(
        hidden_size=qheads * dim, head_dim=dim, num_attention_heads=qheads,
        num_key_value_heads=heads, num_hidden_layers=1,
    )
    return make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(kb, vb), seed=8436)).layers[0]


def storage_bytes(tensors):
    storages = {}
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            storage = tensor.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def encode_scratch_bytes():
    entries = getattr(sealkv_cuda._ENCODE_SCRATCH, "entries", None) or {}
    tensors = []
    for entry in entries.values():
        if hasattr(entry, "normalized"):
            tensors.extend((entry.normalized, entry.back))
        else:
            tensors.extend(t for t in entry if isinstance(t, torch.Tensor))
    return storage_bytes(tensors)


def cached_encode_tensor_bytes(layer):
    tensors = []
    for entry in layer._encode_ptrs:
        if entry is not None:
            tensors.extend(entry[0])
    return storage_bytes(tensors)


def timed_event(fn):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    begin.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end)


def _status_kb(field):
    try:
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def measure_cpu_materialize():
    """Measure dense CPU materialize peak above the retained packed cache."""
    torch.manual_seed(0)
    dim, heads = 64, 4
    cfg = LlamaConfig(
        hidden_size=heads * dim, head_dim=dim, num_attention_heads=heads,
        num_key_value_heads=heads, num_hidden_layers=1,
    )
    layer = make_kv_quant_cache(cfg, SealKVConfig(bits=KVBitsConfig(4, 2))).layers[0]
    probe = torch.randn(1, heads, 128, dim, dtype=torch.bfloat16)
    layer.lazy_initialization(probe, probe)
    sink = {n: torch.randn(1, heads, 128, dim, dtype=torch.bfloat16) for n in ("k", "v")}
    block = layer._seal({"k": torch.randn(1, heads, 16, dim), "v": torch.randn(1, heads, 16, dim)})
    tail = {n: torch.randn(1, heads, 128, dim, dtype=torch.bfloat16) for n in ("k", "v")}
    layer._chunks = [sink, *([block] * 2048), tail]
    layer._seq_len = 128 + 2048 * 16 + 128
    gc.collect()
    # Release free glibc heap pages so the dense allocation raises RSS even
    # after earlier CPU work (for example Triton compilation) reused the arena.
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
    try:
        with open("/proc/self/clear_refs", "w") as clear:
            clear.write("5")
    except OSError:
        return {"peak_MiB": None}
    before = _status_kb("VmRSS")
    # Keep the dense result alive across the peak read; discarding it lets
    # CPython free the buffers before /proc/self/status reports the high-water
    # mark on this allocator.
    dense = layer.materialize()
    after = _status_kb("VmHWM")
    del dense
    if before is None or after is None:
        return {"peak_MiB": None}
    return {"peak_MiB": round((after - before) / 1024, 2)}


@torch.inference_mode()
def measure(args):
    torch.manual_seed(0)
    # Measure CPU materialization before CUDA/Triton work fills the process
    # heap; otherwise freed compiler buffers can satisfy the allocation.
    result = {"cpu_materialize": measure_cpu_materialize()}
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    dim, heads, qheads = 128, 8, 32
    probe = torch.randn(1, heads, 128, dim, device=device, dtype=torch.bfloat16)

    # Warm Triton compilation on a throwaway layer.
    warm_layer = make_layer(1, heads, qheads, dim, args.kb, args.vb)
    warm_layer.lazy_initialization(probe, probe)
    warm = torch.randn(1, heads, 16, dim, device=device, dtype=torch.bfloat16)
    warm_layer._seal({"k": warm, "v": warm})
    del warm_layer

    for label, prefix in (("initial", 0), ("chunked", 384)):
        layer = make_layer(1, heads, qheads, dim, args.kb, args.vb)
        layer.lazy_initialization(probe, probe)
        x = torch.randn(1, heads, args.tokens, dim, device=device, dtype=torch.bfloat16)
        y = torch.randn_like(x)
        if prefix:
            layer.update(x[:, :, :prefix, :], y[:, :, :prefix, :])
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        if label == "initial":
            ms = timed_event(lambda: layer.update(x, y))
        else:
            ms = timed_event(lambda: layer._stage(x, y))
        peak = torch.cuda.max_memory_allocated() - base
        retained = torch.cuda.memory_allocated() - base
        result[label] = {
            "peak_MiB": round(peak / MIB, 2),
            "retained_MiB": round(retained / MIB, 2),
            "scratch_MiB": round(encode_scratch_bytes() / MIB, 2),
            "ptr_cache_MiB": round(cached_encode_tensor_bytes(layer) / MIB, 2),
            "ms": round(ms, 3),
        }

    # Repeated sealing latency: initial prefill and a chunk after a 384-token tail.
    x = torch.randn(1, heads, args.tokens, dim, device=device, dtype=torch.bfloat16)
    y = torch.randn_like(x)
    for label, prefix in (("initial", 0), ("chunked", 384)):
        seal_layer = make_layer(1, heads, qheads, dim, args.kb, args.vb)
        seal_layer.lazy_initialization(x, y)
        if prefix:
            seal_layer.update(x[:, :, :prefix, :], y[:, :, :prefix, :])
        for _ in range(3):
            seal_layer._stage(x, y)
        samples = [timed_event(lambda: seal_layer._stage(x, y)) for _ in range(args.repeats)]
        result[f"{label}_stage_ms"] = {
            "median": round(statistics.median(samples), 3),
            "min": round(min(samples), 3),
            "max": round(max(samples), 3),
        }

    # Small-M decode: one query token attends over the packed context and
    # appends a token, including the periodic full-tail block seal.
    layer = make_layer(1, heads, qheads, dim, args.kb, args.vb)
    layer.lazy_initialization(probe, probe)
    x = torch.randn(1, heads, args.tokens, dim, device=device, dtype=torch.bfloat16)
    y = torch.randn_like(x)
    layer.update(x, y)
    query = torch.randn(1, qheads, 1, dim, device=device, dtype=torch.bfloat16)
    token_k = torch.randn(1, heads, 1, dim, device=device, dtype=torch.bfloat16)
    token_v = torch.randn_like(token_k)
    scale = dim ** -0.5
    layer._decode_attn_impl(query, token_k, token_v, None, scale)
    # Warm the attention kernels so the first compile is excluded from timing.
    layer._decode_attn_impl(query, token_k, token_v, None, scale)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    samples = []
    for _ in range(args.repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        begin.record()
        for _ in range(16):
            layer._decode_attn_impl(query, token_k, token_v, None, scale)
        end.record()
        torch.cuda.synchronize()
        samples.append(begin.elapsed_time(end) / 16)
    peak = torch.cuda.max_memory_allocated() - base
    result["decode"] = {
        "peak_MiB": round(peak / MIB, 2),
        "median_ms": round(statistics.median(samples), 4),
    }

    # Multi-layer retention after a 1024-token prefill; inputs are released.
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    layers = []
    for _ in range(args.layers):
        layer = make_layer(1, heads, qheads, dim, args.kb, args.vb)
        layer.lazy_initialization(probe, probe)
        small = torch.randn(1, heads, 1024, dim, device=device, dtype=torch.bfloat16)
        small2 = torch.randn_like(small)
        layer.update(small, small2)
        del small, small2
        layers.append(layer)
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    result["multi_layer"] = {
        "layers": args.layers,
        "retained_MiB": round((after - before) / MIB, 2),
        "scratch_MiB": round(encode_scratch_bytes() / MIB, 2),
        "last_ptr_cache_MiB": round(cached_encode_tensor_bytes(layers[-1]) / MIB, 2),
    }

    # Arena growth when a decode append crosses a reserved capacity boundary.
    layer = make_layer(1, heads, qheads, dim, args.kb, args.vb)
    layer.lazy_initialization(probe, probe)
    fill = torch.randn(1, heads, args.tokens, dim, device=device, dtype=torch.bfloat16)
    fill2 = torch.randn_like(fill)
    layer.update(fill, fill2)
    del fill, fill2
    layer._arena = layer._stage_arena(layer._chunks)
    layer._arena_used = len(layer._chunks) - 2
    extra = torch.randn(1, heads, 256, dim, device=device, dtype=torch.bfloat16)
    grown_chunks = layer._stage(extra, extra)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    layer._stage_arena(grown_chunks)
    torch.cuda.synchronize()
    result["arena_growth"] = {
        "peak_MiB": round((torch.cuda.max_memory_allocated() - base) / MIB, 2),
    }

    # Beam batch repeat over a long packed prefill cache.
    layer = make_layer(1, heads, qheads, dim, args.kb, args.vb)
    layer.lazy_initialization(probe, probe)
    fill = torch.randn(1, heads, args.tokens, dim, device=device, dtype=torch.bfloat16)
    fill2 = torch.randn_like(fill)
    layer.update(fill, fill2)
    del fill, fill2
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    layer.batch_repeat_interleave(2)
    torch.cuda.synchronize()
    result["batch_repeat"] = {
        "peak_MiB": round((torch.cuda.max_memory_allocated() - base) / MIB, 2),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--kb", type=int, default=4)
    parser.add_argument("--vb", type=int, default=2)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=21)
    print(json.dumps(measure(parser.parse_args()), indent=2))
