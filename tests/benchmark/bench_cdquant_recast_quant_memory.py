# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak live scratch and latency for CDQuant/ReCast quantization entry points.

Run on a CPU with a fixed thread count:

    PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python \
        tests/benchmark/bench_cdquant_recast_quant_memory.py --threads 8

Pass ``--device cuda`` with ``CUDA_VISIBLE_DEVICES=0`` for the CUDA peak
column.  Use ``--save``/``--load`` across two trees to compare payloads bitwise.
"""

from __future__ import annotations

import argparse
import json
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import cdquant as cdquant_mod
from gptqmodel.quantization import recast
from gptqmodel.quantization.cdquant import CDQuant, solve_cdquant_weight
from gptqmodel.quantization.config import CDQuantConfig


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
        self.peak = max(
            self.peak, sum(size for _, size in self._refs.values())
        )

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


def scenario_recast_grid(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(101)
    rows, columns = 128, 1024
    weight = torch.randn(rows, columns, device=device) * 0.5
    h = torch.rand(columns, device=device) + 0.25

    def fn():
        return recast.initialize_recast_grid(
            weight,
            h,
            bits=4,
            group_size=-1,
            mode="asymmetric",
            work_dtype=torch.float32,
        )

    out, peak, cuda_peak = measure(fn, inputs=(weight, h), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=2, runs=5, device=device),
        "out": {"scales": out.scales, "zeros": out.zeros, "codes": out.codes},
    }


def scenario_recast_finalize(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(202)
    rows, columns = 512, 513
    weight = torch.randn(rows, columns, dtype=torch.float32, device=device) * 0.5
    x = torch.randn(512, columns, dtype=torch.float64, device=device)
    h = (x.T @ x) / 512
    groups = (columns + 127) // 128
    scales = (
        torch.rand(rows, groups, dtype=torch.float32, device=device) * 0.2 + 0.05
    )
    zeros = torch.randint(0, 2, (rows, groups), device=device).float() + 1.0

    def fn():
        return recast.finalize_recast_quantization(
            weight,
            scales,
            zeros,
            bits=2,
            group_size=128,
            mode="signed",
            quantizer="gptq",
            hessian=h,
            damping=0.01,
            work_dtype=torch.float32,
        )

    out, peak, cuda_peak = measure(
        fn, inputs=(weight, scales, zeros, h), device=device
    )
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=2, runs=5, device=device),
        "out": {
            "codes": out.codes,
            "scales": out.scales,
            "quantized_weight": out.quantized_weight,
        },
    }


def scenario_cdquant_solve(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(303)
    rows, columns = 128, 512
    weight = torch.randn(rows, columns, dtype=torch.float64, device=device) * 0.5
    x = torch.randn(64, columns, dtype=torch.float64, device=device)
    h = x.T @ x

    def fn():
        return solve_cdquant_weight(
            weight,
            h,
            bits=2,
            group_size=-1,
            damping=0.01,
            owc_cd=False,
            cd_steps=0,
            bcd_steps=0,
            scale_dtype=torch.float16,
            work_dtype=torch.float32,
        )

    out, peak, cuda_peak = measure(fn, inputs=(weight, h), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=2, runs=5, device=device),
        "out": {
            "codes": out.codes,
            "scales": out.scales,
            "offsets": out.offsets,
            "quantized_weight": out.quantized_weight,
        },
    }


def scenario_cdquant_energy(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(404)
    rows, columns = 2048, 1024
    weight = torch.randn(rows, columns, dtype=torch.float32, device=device) * 0.5
    x = torch.randn(128, columns, dtype=torch.float64, device=device)
    h = x.T @ x
    layer = torch.nn.Linear(columns, rows, bias=False).to(device)
    layer.weight.data = weight
    cfg = CDQuantConfig(
        bits=2, group_size=128, owc_cd=False, cd_steps=0, bcd_steps=0
    )
    task = CDQuant(layer, cfg)
    task.nsamples = 128
    task.fallback = None
    old_grid = cdquant_mod.CDQUANT_GAMMA_GRID

    def fn():
        cdquant_mod.CDQUANT_GAMMA_GRID = (0.5, 1.0)
        try:
            return task.quantize_weight(weight, h)
        finally:
            cdquant_mod.CDQUANT_GAMMA_GRID = old_grid

    out, peak, cuda_peak = measure(fn, inputs=(weight, h), device=device)
    result, relative = out
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=2, runs=5, device=device),
        "out": {
            "codes": result.codes,
            "scales": result.scales,
            "offsets": result.offsets,
            "quantized_weight": result.quantized_weight,
            "relative": torch.tensor(relative),
        },
    }


def scenario_cdquant_default(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(505)
    rows, columns = 64, 512
    weight = torch.randn(rows, columns, dtype=torch.float32, device=device) * 0.5
    x = torch.randn(128, columns, dtype=torch.double, device=device)
    h = x.T @ x
    layer = torch.nn.Linear(columns, rows, bias=False).to(device)
    layer.weight.data = weight
    cfg = CDQuantConfig(
        bits=2, group_size=128, cd_steps=4, bcd_steps=4, block_size=2, seed=7
    )
    task = CDQuant(layer, cfg)
    task.nsamples = 128
    task.fallback = None

    def fn():
        return task.quantize_weight(weight, h)

    out, peak, cuda_peak = measure(fn, inputs=(weight, h), device=device)
    result, relative = out
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=1, runs=3, device=device),
        "out": {
            "codes": result.codes,
            "scales": result.scales,
            "offsets": result.offsets,
            "quantized_weight": result.quantized_weight,
            "relative": torch.tensor(relative),
        },
    }


SCENARIOS = {
    "recast_grid": scenario_recast_grid,
    "recast_finalize": scenario_recast_finalize,
    "cdquant_solve": scenario_cdquant_solve,
    "cdquant_energy": scenario_cdquant_energy,
    "cdquant_default": scenario_cdquant_default,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--scenarios", default=",".join(SCENARIOS), help="comma-separated scenario names"
    )
    parser.add_argument("--save", default="")
    parser.add_argument("--load", default="")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    reference = (
        torch.load(args.load, map_location="cpu", weights_only=False)
        if args.load
        else None
    )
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
                if key == "relative":
                    checks[key] = {
                        "value": float(value),
                        "reference": float(expected),
                        "difference": abs(float(value) - float(expected)),
                    }
                else:
                    value_cpu = value.detach().cpu()
                    expected_cpu = expected.detach().cpu()
                    checks[key] = {
                        "bitwise_equal": bool(
                            value_cpu.shape == expected_cpu.shape
                            and torch.equal(value_cpu, expected_cpu)
                        )
                    }
            report["parity"] = checks
        print(json.dumps({name: report}), flush=True)
    if args.save:
        torch.save(saved, args.save)


if __name__ == "__main__":
    main()
