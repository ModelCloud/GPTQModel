# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak live scratch and latency for GPTVQ solver/codec entry points.

Run on a CPU with a fixed thread count:

    PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python \
        tests/benchmark/bench_gptvq_quant_memory.py --threads 8

Pass ``--device cuda`` with ``CUDA_VISIBLE_DEVICES=1`` for the CUDA peak
column.  Use ``--save``/``--load`` across two trees to compare payloads bitwise.
"""

from __future__ import annotations

import argparse
import json
import time
import weakref

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import gptvq_codec as codec
from gptqmodel.quantization.gptvq import (
    GPTVQ,
    select_gptvq_indices,
    solve_gptvq_weight,
)


class LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _is_cuda(device):
    return torch.device(device).type == "cuda"


def timed(fn, *, warmup, runs, device="cpu"):
    for _ in range(warmup):
        fn()
    if _is_cuda(device):
        torch.cuda.synchronize()
    wall = []
    cpu = []
    for _ in range(runs):
        start_wall = time.perf_counter()
        start_cpu = time.process_time()
        fn()
        if _is_cuda(device):
            torch.cuda.synchronize()
        wall.append(time.perf_counter() - start_wall)
        cpu.append(time.process_time() - start_cpu)
    return {
        "wall_min": min(wall),
        "wall_median": sorted(wall)[len(wall) // 2],
        "cpu_median": sorted(cpu)[len(cpu) // 2],
    }


def measure(fn, inputs=(), device="cpu"):
    cuda = _is_cuda(device)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    probe = LiveBytesProbe(ignore=inputs)
    with probe:
        out = fn()
    cuda_peak = None
    if cuda:
        torch.cuda.synchronize()
        cuda_peak = torch.cuda.max_memory_allocated() - baseline
    return out, probe.peak, cuda_peak


class _QConfig:
    bits = 2
    damp_percent = 0.01
    damp_auto_increment = 0.0
    group_size = 2048
    group_rows = 8
    group_columns = 256
    vector_size = 2
    index_bits = 4
    kmeans_iters = 1
    block_size = 128
    layout_version = codec.GPTVQ_LAYOUT_VERSION
    fallback = None


def scenario_select(device="cpu"):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(101)
    vectors = torch.randn((256, 1024, 2), generator=generator).to(device)
    centroids = torch.randn((256, 16, 2), generator=generator).to(device)
    weights = (torch.rand((1024, 2), generator=generator) + 0.25).to(device)

    def fn():
        return select_gptvq_indices(vectors, centroids, weights)

    out, peak, cuda_peak = measure(fn, inputs=(vectors, centroids, weights), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=2, runs=5, device=device),
        "out": {"indices": out[0], "distances": out[1]},
    }


def scenario_pack(device="cpu"):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(202)
    indices = torch.randint(0, 16, (4096, 8, 128), generator=generator).to(device)

    def fn():
        return codec.pack_gptvq_indices(indices)

    out, peak, cuda_peak = measure(fn, inputs=(indices,), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=2, runs=5, device=device),
        "out": {"packed": out},
    }


def scenario_decode(device="cpu"):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(303)
    out_features, in_features = 2048, 2048
    groups = codec.validate_gptvq_dims(out_features, in_features)
    packed = torch.randint(0, 256, (groups, 512), dtype=torch.uint8, generator=generator).to(device)
    table = torch.randint(-127, 128, (groups, 16, 2), dtype=torch.int8, generator=generator).to(device)
    scale = (torch.rand(groups, generator=generator) * 0.05 + 0.01).to(device)

    def fn():
        return codec.decode_gptvq_weight(
            packed,
            table,
            scale,
            out_features=out_features,
            in_features=in_features,
            dtype=torch.float32,
        )

    out, peak, cuda_peak = measure(fn, inputs=(packed, table, scale), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=2, runs=5, device=device),
        "out": {"decoded": out},
    }


def scenario_solve(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(404)
    rows, columns = 512, 2048
    weight = torch.randn(rows, columns, device=device)
    x = torch.randn(64, columns, device=device)
    hessian = x.transpose(0, 1) @ x / 64.0 + 0.1 * torch.eye(columns, device=device)

    def fn():
        return solve_gptvq_weight(weight, hessian, kmeans_iters=1, block_size=128)

    out, peak, cuda_peak = measure(fn, inputs=(weight, hessian), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=1, runs=3, device=device),
        "out": {
            "indices": out.indices,
            "codebook": out.codebook,
            "codebook_scale": out.codebook_scale,
            "quantized_weight": out.quantized_weight,
            "loss": torch.tensor(out.stats["loss"]),
        },
    }


def scenario_merge(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(505)
    columns = 1024
    layer = nn.Linear(columns, 8, bias=False).to(device)
    x = torch.randn(4, columns, device=device)

    def fn():
        task = GPTVQ(layer, _QConfig())
        task.add_batch(x)
        return task.materialize_hessian(device)

    out, peak, cuda_peak = measure(fn, inputs=(layer.weight, x), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=1, runs=3, device=device),
        "out": {"hessian": out},
    }


def scenario_task(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(606)
    rows, columns = 128, 1024
    layer = nn.Linear(columns, rows, bias=False).to(device)
    x = torch.randn(4, columns, device=device)

    def fn():
        task = GPTVQ(layer, _QConfig())
        task.add_batch(x)
        return task.quantize()

    (result, _duration, _loss), peak, cuda_peak = measure(fn, inputs=(layer.weight, x), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=1, runs=3, device=device),
        "out": {
            "indices": result.indices,
            "codebook": result.codebook,
            "codebook_scale": result.codebook_scale,
            "quantized_weight": result.quantized_weight,
            "loss": torch.tensor(result.stats["loss"]),
        },
    }


SCENARIOS = {
    "gptvq_select": scenario_select,
    "gptvq_pack": scenario_pack,
    "gptvq_decode": scenario_decode,
    "gptvq_solve": scenario_solve,
    "gptvq_merge": scenario_merge,
    "gptvq_task": scenario_task,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scenarios", default=",".join(SCENARIOS), help="comma-separated scenario names")
    parser.add_argument("--save", default="")
    parser.add_argument("--load", default="")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    reference = torch.load(args.load, map_location="cpu", weights_only=False) if args.load else None
    saved = {}
    for name in args.scenarios.split(","):
        res = SCENARIOS[name](args.device)
        out = res["out"]
        saved[name] = {key: value.detach().cpu() for key, value in out.items()}
        report = {
            "peak": res["peak"],
            "cuda_peak": res.get("cuda_peak"),
            "time": res["time"],
        }
        if reference and name in reference:
            checks = {}
            for key, value in out.items():
                expected = reference[name][key]
                if key == "loss":
                    value_f = float(value)
                    expected_f = float(expected)
                    checks[key] = {
                        "value": value_f,
                        "reference": expected_f,
                        "difference": abs(value_f - expected_f),
                    }
                else:
                    value_cpu = value.detach().cpu()
                    expected_cpu = expected.detach().cpu()
                    checks[key] = {
                        "bitwise_equal": bool(
                            value_cpu.shape == expected_cpu.shape and torch.equal(value_cpu, expected_cpu)
                        )
                    }
            report["parity"] = checks
        print(json.dumps({name: report}), flush=True)
    if args.save:
        torch.save(saved, args.save)


if __name__ == "__main__":
    main()
