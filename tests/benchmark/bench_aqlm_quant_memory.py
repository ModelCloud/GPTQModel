# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak transient memory and latency for AQLM quantization and decoding.

Run one scenario per process from a fixed CPU thread count:

    PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        tests/benchmark/bench_aqlm_quant_memory.py \
        --device cuda --rows 2048 --cols 2048 --scenario quantize_zero

Use ``--save`` on one tree and ``--load`` on the other to compare every
returned tensor bit for bit.
"""

from __future__ import annotations

import argparse
import json
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.aqlm import AQLM
from gptqmodel.quantization.aqlm_codec import (
    decode_aqlm_weight,
    pack_codebook_indices,
)
from gptqmodel.quantization.config import AQLMConfig


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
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


def _bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _config(epochs: int, steps: int) -> AQLMConfig:
    return AQLMConfig(
        num_codebooks=1,
        nbits_per_codebook=8,
        in_group_size=8,
        epochs=epochs,
        steps_per_epoch=steps,
        kmeans_iters=2,
        kmeans_sample_limit=256,
        kmeans_seed=11,
        beam_size=1,
    )


def _quantize_scenario(device: torch.device, rows: int, cols: int, epochs: int, steps: int):
    layer = torch.nn.Linear(cols, rows, bias=False, device=device)
    layer.weight.data.copy_(torch.randn((rows, cols), generator=torch.Generator().manual_seed(123)).to(device))
    inputs = torch.randn((rows, cols), generator=torch.Generator().manual_seed(7)).to(device)
    config = _config(epochs, steps)

    def run():
        task = AQLM(layer, config)
        task.fallback = None
        task.add_batch(inputs)
        result, duration, loss = task.quantize()
        return {
            "codes": result.codes,
            "codebooks": result.codebooks,
            "scales": result.scales,
            "quantized_weight": result.quantized_weight,
            "loss": torch.tensor([loss], dtype=torch.float64),
        }

    return run, (layer.weight, inputs)


def _decode_scenario(device: torch.device, rows: int, cols: int, tile_rows):
    generator = torch.Generator().manual_seed(17)
    codebooks = torch.randn((2, 256, 1, 8), generator=generator).to(device)
    codes = pack_codebook_indices(torch.randint(0, 256, (rows, cols // 8, 2), generator=generator), 8).to(device)
    scales = (torch.rand((rows, 1, 1, 1), generator=generator) + 0.5).to(device)

    def run():
        return {
            "decoded": decode_aqlm_weight(
                codebooks,
                codes,
                scales,
                out_dtype=torch.float32,
                device=device,
                tile_rows=tile_rows,
            )
        }

    return run, (codebooks, codes, scales)


def _measure_peak(device: torch.device, run, ignore) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
        del result
        return peak
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak / MIB


def _timed(run, device: torch.device, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    ordered = sorted(samples)
    return {
        "min_ms": ordered[0] * 1000.0,
        "median_ms": ordered[len(ordered) // 2] * 1000.0,
        "runs": runs,
    }


SCENARIOS = ("quantize_zero", "quantize_epoch", "decode_tiled", "decode_full")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--cols", type=int, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--save", default="")
    parser.add_argument("--load", default="")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.scenario.startswith("quantize"):
        epochs = 0 if args.scenario == "quantize_zero" else 1
        steps = 0 if args.scenario == "quantize_zero" else 1
        run, ignore = _quantize_scenario(device, args.rows, args.cols, epochs, steps)
    else:
        tile_rows = 64 if args.scenario == "decode_tiled" else None
        run, ignore = _decode_scenario(device, args.rows, args.cols, tile_rows)

    # Warm allocator/workspace state, then measure the peak of a fresh call.
    run()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    peak = _measure_peak(device, run, ignore)
    timing = _timed(run, device, args.warmup, args.runs)

    report = {
        "device": str(device),
        "rows": args.rows,
        "cols": args.cols,
        "scenario": args.scenario,
        "peak_mib": peak,
        "timing": timing,
    }
    if args.load:
        reference = torch.load(args.load, map_location="cpu", weights_only=False)
        checks = {}
        outputs = run()
        for name, actual in outputs.items():
            expected = reference.get(name)
            checks[name] = {
                "bitwise_equal": expected is not None and _bit_equal(actual, expected),
                "shape": list(actual.shape),
                "dtype": str(actual.dtype),
            }
        report["parity"] = checks
    if args.save:
        outputs = run()
        torch.save({name: value.detach().cpu() for name, value in outputs.items()}, args.save)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
