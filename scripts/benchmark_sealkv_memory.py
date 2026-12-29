# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure SealKV CUDA encode scratch, retention and sealing latency.

Run this script against a checkout before and after a memory change to compare
peak and retained device memory, the shared encode scratch, and sealing time on
the Qwen3-8B attention geometry.
"""

import argparse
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


@torch.inference_mode()
def measure(args):
    torch.manual_seed(0)
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    dim, heads, qheads = 128, 8, 32
    probe = torch.randn(1, heads, 128, dim, device=device, dtype=torch.bfloat16)
    result = {}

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
