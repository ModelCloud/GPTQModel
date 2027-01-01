# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak live scratch and latency for TSGO solver entry points.

Run on a CPU with a fixed thread count:

    PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python \
        tests/benchmark/bench_tsgo_quant_memory.py --threads 8

Pass ``--device cuda`` with ``CUDA_VISIBLE_DEVICES=3`` for the CUDA peak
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

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization.config import TSGOConfig
from gptqmodel.quantization.tsgo import (
    TSGO,
    assign_codes_gptq,
    fit_stage1_grid,
    refine_scales,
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
    for _ in range(runs):
        start_wall = time.perf_counter()
        fn()
        if _is_cuda(device):
            torch.cuda.synchronize()
        wall.append(time.perf_counter() - start_wall)
    return {
        "wall_min": min(wall),
        "wall_median": sorted(wall)[len(wall) // 2],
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


def _inputs(device, rows=4096, columns=4096, groups=128):
    generator = torch.Generator(device="cpu").manual_seed(1234)
    weight = torch.randn((rows, columns), generator=generator).to(device)
    calibration = torch.randn((128, columns), generator=generator)
    hessian = (calibration.T @ calibration / 64.0).to(device)
    drift = (torch.randn((128, columns), generator=generator).T @ calibration / 32.0).to(device)
    ranges = [(start, min(start + groups, columns)) for start in range(0, columns, groups)]
    group_of_column = torch.arange(columns, device=device) // groups
    return weight, hessian, drift, ranges, group_of_column


def scenario_stage1(device="cpu"):
    device = torch.device(device)
    weight, hessian, _drift, ranges, _map = _inputs(device)

    def fn():
        return fit_stage1_grid(
            weight,
            hessian,
            ranges,
            bits=4,
            sym=False,
            literal=False,
            beta_steps=5,
        )

    out, peak, cuda_peak = measure(fn, inputs=(weight, hessian), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=1, runs=3, device=device),
        "out": {"scales": out.scales, "zeros": out.zeros},
    }


def scenario_assign(device="cpu"):
    device = torch.device(device)
    weight, hessian, _drift, ranges, group_of_column = _inputs(device)
    grid = fit_stage1_grid(weight, hessian, ranges, bits=4, sym=False, literal=False, beta_steps=5)

    def fn():
        return assign_codes_gptq(
            weight,
            hessian,
            grid.scales,
            grid.zeros,
            group_of_column,
            bits=4,
            damp_percent=0.01,
            blocksize=128,
        )

    out, peak, cuda_peak = measure(
        fn,
        inputs=(weight, hessian, grid.scales, grid.zeros, group_of_column),
        device=device,
    )
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=1, runs=3, device=device),
        "out": {"codes": out[0], "recon": out[1]},
    }


def scenario_refine(device="cpu"):
    device = torch.device(device)
    weight, hessian, drift, ranges, group_of_column = _inputs(device)
    grid = fit_stage1_grid(weight, hessian, ranges, bits=4, sym=False, literal=False, beta_steps=5)
    codes = assign_codes_gptq(
        weight,
        hessian,
        grid.scales,
        grid.zeros,
        group_of_column,
        bits=4,
        damp_percent=0.01,
        blocksize=128,
    )[0]

    def fn():
        return refine_scales(
            weight,
            hessian,
            drift,
            grid.scales,
            grid.zeros,
            codes,
            ranges,
            group_of_column,
            sweeps=1,
        )

    out, peak, cuda_peak = measure(
        fn,
        inputs=(weight, hessian, drift, grid.scales, grid.zeros, codes, group_of_column),
        device=device,
    )
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=1, runs=3, device=device),
        "out": {"scales": out[0], "reconstruction": out[1]},
    }


def scenario_task(device="cpu"):
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(4321)
    rows, columns = 2048, 4096
    layer = nn.Linear(columns, rows, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(torch.randn((rows, columns), generator=generator).to(device))
    x = torch.randn((64, columns), generator=generator).to(device)
    named = NamedModule(layer, "proj", "model.layers.0.proj", 0)
    config = TSGOConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        beta_steps=5,
        sweeps=1,
        use_drift=False,
    )

    def fn():
        task = TSGO(named, config)
        task.quantizer.configure(perchannel=True)
        task.add_batch(x, None)
        return task.quantize(blocksize=128)

    out, peak, cuda_peak = measure(fn, inputs=(layer.weight, x), device=device)
    return {
        "peak": peak,
        "cuda_peak": cuda_peak,
        "time": timed(fn, warmup=1, runs=3, device=device),
        "out": {
            "replay": out[0],
            "scales": out[1],
            "zeros": out[2],
            "g_idx": out[3],
            "avg_loss": torch.tensor(out[5]),
        },
    }


SCENARIOS = {
    "tsgo_stage1": scenario_stage1,
    "tsgo_assign": scenario_assign,
    "tsgo_refine": scenario_refine,
    "tsgo_task": scenario_task,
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
                if key == "avg_loss":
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
