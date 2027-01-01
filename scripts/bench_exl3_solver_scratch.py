#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure EXL3 quantization solver transient scratch and latency.

Both arms run in one process. The baseline arm swaps the solver helpers back to
the pre-change full-plane implementations; the candidate arm uses the current
bounded helpers. Peak memory is the CUDA allocator delta above the resident
inputs, and latency uses the alternating protocol in ``scripts/bench_ab.py``.

Example:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_exl3_solver_scratch.py --device cuda:0
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
from functools import partial
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as q


_MIB = 1 << 20
_ARM_FUNCTIONS = (
    "regularize_and_transform_hessian_",
    "_residual_reconstruction_error_metrics",
    "_chunked_hessian_proxy_metrics",
    "_all_finite_rows",
)
_CURRENT = {name: getattr(q, name) for name in _ARM_FUNCTIONS}


def _legacy_regularize_and_transform_hessian_(H, *, su, diag_mean, quant_args):
    sigma_reg = q._hessian_sigma(quant_args)
    regularization = float(sigma_reg) * float(diag_mean.item())
    transformed = H.to(dtype=torch.float64)
    su_fp64 = su.to(dtype=torch.float64)
    transformed *= su_fp64.transpose(0, 1)
    transformed *= su_fp64
    transformed.diagonal().add_(regularization)
    q.blockwise_preapply_had_r_(transformed, q.had_k)
    q.blockwise_preapply_had_l_(transformed, q.had_k)
    q.restore_hessian_symmetry_(transformed, quant_args)
    if quant_args["hessian_symmetry_restoration"] != q.EXL3_HESSIAN_SYMMETRY_CONTRACT:
        raise RuntimeError("EXL3 FP64 Hessian symmetry contract was not recorded")
    H.copy_(transformed)
    quant_args["hessian_numerical_contract"] = q.EXL3_HESSIAN_NUMERICAL_CONTRACT
    quant_args["hessian_transform_compute_dtype"] = "torch.float64"
    quant_args["hessian_storage_dtype"] = "torch.float32"
    quant_args["hessian_regularization_placement"] = "before-fp64-congruence"
    quant_args["hessian_regularization_diagonal_addend"] = regularization


def _legacy_reconstruction_error_metrics(
    error, reference, *, tile_rows=16, tile_cols=16, worst_tiles=16
):
    rows, columns = error.shape
    error_sq = error.square()
    reference_sq = reference.square()
    element_count = error.numel()
    error_sum_sq = error_sq.sum().item()
    reference_sum_sq = reference_sq.sum().item()
    mse = error_sum_sq / max(element_count, 1)
    nmse = error_sum_sq / max(reference_sum_sq, 1e-20)
    tile_sse = (
        error_sq.reshape(rows // tile_rows, tile_rows, columns // tile_cols, tile_cols)
        .sum(dim=(1, 3))
        .flatten()
    )
    levels = torch.tensor(
        [0.5, 0.9, 0.99, 0.999], dtype=torch.float, device=tile_sse.device
    )
    quantiles = torch.quantile(tile_sse.float(), levels).tolist()
    worst_count = min(max(int(worst_tiles), 0), tile_sse.numel())
    if worst_count:
        worst_values, worst_indices = torch.topk(tile_sse, worst_count)
        worst_values = worst_values.tolist()
        worst_indices = worst_indices.tolist()
    else:
        worst_values = []
        worst_indices = []
    tile_columns = columns // tile_cols
    return {
        "domain": "regularized_exl3_search_space",
        "shape": [rows, columns],
        "element_count": element_count,
        "error_sum_sq": error_sum_sq,
        "reference_sum_sq": reference_sum_sq,
        "mse": mse,
        "nmse": nmse,
        "relative_frobenius": math.sqrt(max(nmse, 0.0)),
        "mean_abs_error": error.abs().mean().item(),
        "max_abs_error": error.abs().max().item(),
        "reference_finite": bool(torch.isfinite(reference).all().item()),
        "error_finite": bool(torch.isfinite(error).all().item()),
        "tile_shape": [tile_rows, tile_cols],
        "tile_count": tile_sse.numel(),
        "tile_sse_sum": tile_sse.sum().item(),
        "tile_sse_max": tile_sse.max().item(),
        "tile_sse_percentiles": {
            "p50": quantiles[0],
            "p90": quantiles[1],
            "p99": quantiles[2],
            "p99_9": quantiles[3],
        },
        "worst_tiles": [
            {
                "row": index // tile_columns,
                "column": index % tile_columns,
                "sse": value,
            }
            for index, value in zip(worst_indices, worst_values)
        ],
    }


def _legacy_residual_reconstruction_error_metrics(reference, quantized, **kwargs):
    return _legacy_reconstruction_error_metrics(
        reference - quantized, reference, **kwargs
    )


def _legacy_chunked_hessian_proxy_metrics(
    reference,
    quantized,
    Hd,
    sv_device,
    *,
    need_output_transform,
    need_unreg_norm,
    had_dim=128,
):
    device = Hd.device
    error_device = (reference - quantized).to(device)
    if need_output_transform:
        q.blockwise_preapply_had_r_(error_device, had_dim)
        error_device *= sv_device
    num_reg = q.block_trace(error_device, Hd)
    e_sq = q._chunked_frobenius_sq(error_device) if need_unreg_norm else None
    del error_device
    weight_device = reference.to(device)
    if need_output_transform:
        q.blockwise_preapply_had_r_(weight_device, had_dim)
        weight_device *= sv_device
    den_reg = q.block_trace(weight_device, Hd)
    w_sq = q._chunked_frobenius_sq(weight_device) if need_unreg_norm else None
    return num_reg, e_sq, den_reg, w_sq


def _legacy_all_finite_rows(tensor):
    return bool(torch.isfinite(tensor).all().item())


@contextlib.contextmanager
def _arm(candidate: bool):
    if candidate:
        for name in _ARM_FUNCTIONS:
            setattr(q, name, _CURRENT[name])
    else:
        q.regularize_and_transform_hessian_ = (
            _legacy_regularize_and_transform_hessian_
        )
        q._residual_reconstruction_error_metrics = (
            _legacy_residual_reconstruction_error_metrics
        )
        q._chunked_hessian_proxy_metrics = _legacy_chunked_hessian_proxy_metrics
        q._all_finite_rows = _legacy_all_finite_rows
    try:
        yield
    finally:
        for name in _ARM_FUNCTIONS:
            setattr(q, name, _CURRENT[name])


def _inputs(k: int, n: int, device: torch.device, seed: int):
    generator = torch.Generator(device=device).manual_seed(seed)
    weight = torch.randn(k, n, dtype=torch.float32, device=device, generator=generator)
    rows = max(1, k // 8)
    x = torch.randn(rows, k, dtype=torch.float32, device=device, generator=generator)
    hessian = x.T @ x / rows + torch.eye(k, dtype=torch.float32, device=device) * 0.5
    return weight, hessian


def _quantize_args(device: torch.device):
    return {
        "K": 4,
        "devices": [device],
        "apply_out_scales": None,
        "sigma_reg": 0.025,
        "seed": 787,
        "mul1": True,
    }


def _run_quantize(weight, hessian, device, return_weight_q=False):
    return q.quantize_exl3(
        weight,
        {
            "H": hessian,
            "count": hessian.shape[0],
            "finalized": False,
            "single_use": True,
        },
        _quantize_args(device),
        return_weight_q,
    )


def _peak_mib(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    return peak / _MIB, result


def _warm_tile_workspace(device):
    q.clear_tile_workspace()
    weight, hessian = _inputs(512, 512, device, 7)
    with _arm(True):
        _run_quantize(weight, hessian, device)
    del weight, hessian
    torch.cuda.synchronize()


def _solver_row(k, n, device, rounds, iters, warmup, warm_gpu_seconds):
    orig_weight, orig_hessian = _inputs(k, n, device, 101)

    parity = {}
    for candidate in (False, True):
        weight = orig_weight.clone()
        hessian = orig_hessian.clone()
        with _arm(candidate):
            parity[candidate] = _run_quantize(weight, hessian, device, True)
        del weight, hessian
    weight_equal = torch.equal(parity[False][0], parity[True][0])
    tensors_equal = all(
        torch.equal(parity[False][2][name], parity[True][2][name])
        for name in parity[False][2]
    )
    proxy_diff = abs(float(parity[False][1]) - float(parity[True][1]))
    del parity
    torch.cuda.empty_cache()

    peaks = {}
    for label, candidate in (("before", False), ("after", True)):
        weight = orig_weight.clone()
        hessian = orig_hessian.clone()
        with _arm(candidate):
            peak, _ = _peak_mib(
                partial(_run_quantize, weight, hessian, device)
            )
        peaks[label] = peak
        del weight, hessian
        torch.cuda.empty_cache()

    work_weight = orig_weight.clone()
    work_hessian = orig_hessian.clone()

    def arm_call(candidate):
        def call():
            work_weight.copy_(orig_weight)
            work_hessian.copy_(orig_hessian)
            with _arm(candidate):
                _run_quantize(work_weight, work_hessian, device)

        return call

    result = ab(
        arm_call(False),
        arm_call(True),
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=warm_gpu_seconds,
        warm_gpu_device=device,
        sync=torch.cuda.synchronize,
    )
    print(
        f"solver {k:5d}x{n:<5d} peak {peaks['before']:7.1f} -> "
        f"{peaks['after']:7.1f} MiB  median {result.baseline.median:8.3f} -> "
        f"{result.candidate.median:8.3f} ms  noise {result.noise_floor * 100:4.1f}%  "
        f"{result.verdict():12s} weight_bitwise={weight_equal} "
        f"tensors_bitwise={tensors_equal} proxy_diff={proxy_diff:.3e}"
    )


def _congruence_row(size, device, rounds, iters, warm_gpu_seconds):
    generator = torch.Generator(device=device).manual_seed(211)
    hessian = torch.randn(
        size, size, dtype=torch.float32, device=device, generator=generator
    )
    su = torch.randn(size, 1, dtype=torch.float32, device=device, generator=generator)
    diag_mean = torch.tensor(1.0, device=device)
    work = hessian.clone()

    def arm_call(candidate):
        def call():
            work.copy_(hessian)
            with _arm(candidate):
                q.regularize_and_transform_hessian_(
                    work,
                    su=su,
                    diag_mean=diag_mean,
                    quant_args={"sigma_reg": 0.025},
                )

        return call

    baseline_work = hessian.clone()
    with _arm(False):
        q.regularize_and_transform_hessian_(
            baseline_work, su=su, diag_mean=diag_mean, quant_args={"sigma_reg": 0.025}
        )
    candidate_work = hessian.clone()
    with _arm(True):
        q.regularize_and_transform_hessian_(
            candidate_work, su=su, diag_mean=diag_mean, quant_args={"sigma_reg": 0.025}
        )
    max_diff = (baseline_work - candidate_work).abs().max().item()
    del baseline_work, candidate_work
    torch.cuda.empty_cache()

    peaks = {}
    for label, candidate in (("before", False), ("after", True)):
        peaks[label] = _peak_mib(arm_call(candidate))[0]
        torch.cuda.empty_cache()

    result = ab(
        arm_call(False),
        arm_call(True),
        rounds=rounds,
        iters=iters,
        warmup=0,
        warm_gpu_seconds=warm_gpu_seconds,
        warm_gpu_device=device,
        sync=torch.cuda.synchronize,
    )
    print(
        f"congruence {size:5d} peak {peaks['before']:7.1f} -> "
        f"{peaks['after']:7.1f} MiB  median {result.baseline.median:8.3f} -> "
        f"{result.candidate.median:8.3f} ms  noise {result.noise_floor * 100:4.1f}%  "
        f"{result.verdict():12s} max_diff={max_diff:.3e}"
    )


def _metrics_row(rows, columns, device, rounds, iters, warm_gpu_seconds):
    generator = torch.Generator(device=device).manual_seed(307)
    error = torch.randn(
        rows, columns, dtype=torch.float32, device=device, generator=generator
    )
    reference = torch.randn(
        rows, columns, dtype=torch.float32, device=device, generator=generator
    )

    def baseline():
        return _legacy_reconstruction_error_metrics(error, reference)

    def candidate():
        return q.reconstruction_error_metrics(error, reference)

    peaks = {
        "before": _peak_mib(baseline)[0],
        "after": _peak_mib(candidate)[0],
    }
    torch.cuda.empty_cache()
    result = ab(
        baseline,
        candidate,
        rounds=rounds,
        iters=iters,
        warmup=0,
        warm_gpu_seconds=warm_gpu_seconds,
        warm_gpu_device=device,
        sync=torch.cuda.synchronize,
    )
    print(
        f"metrics {rows:5d}x{columns:<5d} peak {peaks['before']:7.1f} -> "
        f"{peaks['after']:7.1f} MiB  median {result.baseline.median:8.3f} -> "
        f"{result.candidate.median:8.3f} ms  noise {result.noise_floor * 100:4.1f}%  "
        f"{result.verdict()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["2048x4096", "4096x4096"],
        help="solver shapes as KxN",
    )
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.5)
    parser.add_argument("--congruence", type=int, nargs="*", default=[4096])
    parser.add_argument("--metrics-shape", default="2048x4096")
    parser.add_argument("--no-phases", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    print(
        f"device={device} name={torch.cuda.get_device_name(device)} "
        f"torch={torch.__version__} rounds={args.rounds} iters={args.iters}"
    )
    _warm_tile_workspace(device)

    for shape in args.shapes:
        k_text, n_text = shape.lower().split("x")
        _solver_row(
            int(k_text),
            int(n_text),
            device,
            args.rounds,
            args.iters,
            args.warmup,
            args.warm_gpu_seconds,
        )

    if args.no_phases:
        return

    for size in args.congruence:
        _congruence_row(size, device, args.rounds, args.iters, args.warm_gpu_seconds)
    rows_text, columns_text = args.metrics_shape.lower().split("x")
    _metrics_row(
        int(rows_text),
        int(columns_text),
        device,
        args.rounds,
        max(args.iters, 5),
        args.warm_gpu_seconds,
    )


if __name__ == "__main__":
    main()
