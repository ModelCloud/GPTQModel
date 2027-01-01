#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure bounded EXL3 reconstruct and Torch fallback forward scratch.

Two independent arms run in one process through ``scripts/bench_ab.py``:

* ``LinearEXL3`` reconstruct output tiles: the baseline arm reconstructs the
  whole projection weight and keeps a full FP32 output plane; the candidate
  arm runs the shipped tiled reconstruct path.
* ``ExllamaV3TorchLinear`` forward: the baseline arm materializes the full
  FP32 activation product and output plane; the candidate arm runs the shipped
  bounded forward.

Peak is the extra live allocation above the caller-held inputs and module.
Latency uses the alternating A/B protocol and reports the measured noise floor.

Example:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_exl3_reconstruct_forward_scratch.py --device cuda:0
    PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_exl3_reconstruct_forward_scratch.py --device cpu --dim 2048
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile


try:
    from scripts.bench_ab import ab, format_result
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.exllamav3.ext import exllamav3_ext as ext
from gptqmodel.exllamav3.modules.quant.exl3 import LinearEXL3
from gptqmodel.nn_modules.exllamav3_torch import (
    ExllamaV3TorchLinear,
    _apply_hadamard_right,
    _cpu_bf16x3_should_use,
    _cpu_bf16x3_support,
    cpu_bf16x3_scope,
)
from gptqmodel.nn_modules.qlinear._numerics import fp32_epilogue_context


MIB = 1024 * 1024
R4NX_MULTIPLIER = 0xBC707477
Q4NX_MULTIPLIER = 0x83DCD12D


def _layer(dim: int, out_features: int, codebook: str, device: torch.device) -> LinearEXL3:
    generator = torch.Generator(device=device).manual_seed(17)
    words = 64 if codebook == "r4nx" else 56
    trellis = torch.randint(
        0,
        65536,
        (dim // 16, out_features // 16, words),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = ((2 * torch.randint(0, 2, (dim,), device=device, generator=generator) - 1) * 0.5).half()
    svh = (torch.randn(out_features, device=device, generator=generator) * 0.03).half()
    bias = (torch.randn(out_features, device=device, generator=generator) * 0.01).half()
    marker = torch.ones(1, dtype=torch.int32, device=device)
    return LinearEXL3(
        config=None,
        in_features=dim,
        out_features=out_features,
        suh=suh,
        svh=svh,
        trellis=trellis,
        bias=bias,
        out_dtype=torch.float16,
        transformers_fix=True,
        key="bench_reconstruct",
        kernel=None,
        **{codebook: marker},
    )


def _baseline_reconstruct(layer: LinearEXL3, x: torch.Tensor, params: dict) -> torch.Tensor:
    """Pre-change reconstruct path: full weight and full FP32 output planes."""
    x = x.reshape(-1, layer.in_features).contiguous()
    rows = x.shape[0]
    out_shape = x.shape[:-1] + (layer.out_features,)
    result_dtype = layer.out_dtype or torch.half
    y = torch.empty((rows, layer.out_features), dtype=torch.float32, device=x.device)
    xh = torch.empty_like(x)
    ext.had_r_128(x, xh, layer.suh, None, 1.0)
    del x
    w = layer.get_inner_weight_tensor()
    ext.hgemm(xh, w, y)
    del w, xh
    ext.had_r_128(y, y, None, layer.svh, 1.0)
    if params.get("include_bias", True) and layer.bias is not None:
        y.add_(layer.bias)
    return y.view(out_shape).to(result_dtype)


class _BaselineTorchLinear(ExllamaV3TorchLinear):
    """Pre-change full-plane forward, retaining the public module wrapper."""

    def _forward_chunked(self, x_2d: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
        _, stored_outputs = self._stored_features()
        if x_2d.shape[0] == 0:
            return x_2d.new_empty((0, self.out_features))
        suh = getattr(self, "suh").to(dtype=compute_dtype)
        svh = getattr(self, "svh").to(dtype=compute_dtype)
        x_work = _apply_hadamard_right(x_2d * suh)
        y = torch.empty(
            (x_2d.shape[0], self.out_features), dtype=compute_dtype, device=x_2d.device
        )
        tiles_n = stored_outputs // 16
        for start in range(0, tiles_n, 32):
            end = min(start + 32, tiles_n)
            out_start, out_end = start * 16, end * 16
            chunk = self._decode_inner_weight(start, end).to(dtype=compute_dtype)
            y_chunk = _apply_hadamard_right(x_work @ chunk)
            y_chunk *= svh[out_start:out_end]
            logical_end = min(out_end, self.out_features)
            y[:, out_start:logical_end] = y_chunk[:, : logical_end - out_start]
        return y

    def _forward_eager(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        compute_dtype = torch.float32
        with fp32_epilogue_context(x.device.type):
            rows = x.numel() // self.in_features
            if (
                x.device.type == "cpu"
                and _cpu_bf16x3_support()
                and _cpu_bf16x3_should_use(
                    rows,
                    self.in_features,
                    self.out_features,
                )
            ):
                with cpu_bf16x3_scope():
                    x_2d = x.reshape(-1, self.in_features).to(compute_dtype)
                    y = self._forward_chunked(x_2d, compute_dtype)
            else:
                x_2d = x.reshape(-1, self.in_features).to(compute_dtype)
                y = self._forward_chunked(x_2d, compute_dtype)
            bias = getattr(self, "bias", None)
            if bias is not None:
                y = y + bias.to(dtype=compute_dtype)
            y = y.view(*x.shape[:-1], self.out_features)
        return y.to(input_dtype)


def _torch_module(
    dim: int, codebook: str, device: torch.device, *, baseline: bool = False
) -> ExllamaV3TorchLinear:
    generator = torch.Generator(device=device).manual_seed(731)
    words = 64 if codebook == "r4nx" else 56
    trellis = torch.randint(
        0, 65536, (dim // 16, dim // 16, words),
        dtype=torch.int32, device=device, generator=generator,
    ).to(torch.int16)
    marker = R4NX_MULTIPLIER if codebook == "r4nx" else Q4NX_MULTIPLIER
    tensors = {
        "trellis": trellis,
        "suh": (torch.rand(dim, device=device, generator=generator) * 0.02 + 0.001).half(),
        "svh": (torch.rand(dim, device=device, generator=generator) * 0.02 + 0.001).half(),
        "bias": (torch.randn(dim, device=device, generator=generator) * 0.01).half(),
        codebook: torch.tensor(marker - (1 << 32), dtype=torch.int32, device=device),
    }
    cls = _BaselineTorchLinear if baseline else ExllamaV3TorchLinear
    return cls.from_tensors(
        in_features=dim, out_features=dim, name=f"bench_{codebook}", tensors=tensors
    ).to(device).eval()


def _peak_mib(fn, device: torch.device, tmp_path: Path) -> float:
    if device.type == "cuda":
        fn()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        out = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
        del out
        return (peak - baseline) / MIB
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            fn()
        prof.export_memory_timeline(str(tmp_path / "exl3_bench_mem.json"), device="cpu")
        _, sizes = prof.mem_tl._coalesce_timeline("cpu")
    totals = [sum(row) for row in sizes]
    return (max(totals) - totals[0]) / MIB


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a, e = actual.double(), expected.double()
    return ((a - e).norm() / e.norm()).item()


def _bench_case(label, baseline_fn, candidate_fn, device, rounds, iters, warmup,
                tmp_path, *, bitwise: bool):
    baseline_out = baseline_fn()
    candidate_out = candidate_fn()
    if bitwise:
        assert torch.equal(
            candidate_out.view(torch.int16), baseline_out.view(torch.int16)
        ), f"{label}: bounded arm is not bitwise equal"
    else:
        error = _relative_error(candidate_out, baseline_out)
        assert error <= 2e-3, f"{label}: relative error {error} exceeds 2e-3"
    del baseline_out, candidate_out

    baseline_peak = _peak_mib(baseline_fn, device, tmp_path)
    candidate_peak = _peak_mib(candidate_fn, device, tmp_path)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else None
    result = ab(
        baseline_fn,
        candidate_fn,
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.5 if device.type == "cuda" else 0.0,
        warm_gpu_device=device if device.type == "cuda" else None,
        sync=sync,
    )
    print(
        f"{label}: peak {baseline_peak:7.1f} -> {candidate_peak:7.1f} MiB; "
        + format_result("latency", result)
    )
    return {
        "case": label,
        "peak_mib_before": round(baseline_peak, 2),
        "peak_mib_after": round(candidate_peak, 2),
        "median_ms_before": round(result.baseline.median, 4),
        "median_ms_after": round(result.candidate.median, 4),
        "speedup": round(result.speedup, 3),
        "noise_floor_pct": round(result.noise_floor * 100, 1),
        "verdict": result.verdict(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dim", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=None)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 512, 2048])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="optional torch intra-op thread count for CPU measurements",
    )
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    device = torch.device(args.device)
    dim = args.dim
    out_features = args.out_features or dim
    records = []
    with torch.no_grad():
        if device.type == "cuda":
            for codebook in ("r4nx", "q4nx"):
                layer = _layer(dim, out_features, codebook, device)
                for rows in args.rows:
                    x = (torch.randn(rows, dim, device=device) * 0.1).half()
                    params = {"reconstruct": True} if codebook == "q4nx" else {}
                    records.append(_bench_case(
                        f"reconstruct {codebook} rows={rows}",
                        lambda layer=layer, x=x, params=params: _baseline_reconstruct(
                            layer, x, params
                        ),
                        lambda layer=layer, x=x, params=params: layer.forward(x, params),
                        device, args.rounds, args.iters, args.warmup, Path("/tmp"),
                        bitwise=False,
                    ))

        for codebook in ("r4nx", "q4nx"):
            baseline_module = _torch_module(dim, codebook, device, baseline=True)
            candidate_module = _torch_module(dim, codebook, device)
            for rows in args.rows:
                x = (torch.randn(rows, dim, device=device) * 0.1).half()
                records.append(_bench_case(
                    f"torch forward {codebook} rows={rows}",
                    lambda module=baseline_module, x=x: module(x),
                    lambda module=candidate_module, x=x: module(x),
                    device, args.rounds, args.iters, args.warmup, Path("/tmp"),
                    bitwise=True,
                ))

    if args.json:
        Path(args.json).write_text(json.dumps(records, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
