#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Interleaved A/B for the non-fused Paro optimizer rotation and empty dequant range.

The baseline rotation arm reproduces the pre-change implementation (full-plane
clone per Givens stage plus full autograd graph).  The candidate arm calls the
shipped ``_apply_rotation(..., fused_rotation=False)`` path.  Both arms run in
one process with alternating order through ``scripts/bench_ab.py``.  The
dequant case compares an empty output-column request before and after moving
the packed-operand ``.contiguous()`` staging below the empty-range return.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
      scripts/bench_paro_optimizer_rotation_scratch.py --device cuda:0 \
      --shapes 2048x4096 --modes grad,no_grad,dequant --rounds 6 --iters 5
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab

from gptqmodel.quantization.paro import optimization as paro_optimization
from gptqmodel.quantization.paro.modules.dequant import paro_dequantize
from gptqmodel.utils.paro import _normalize_group_size


MIB = 1024 * 1024


def _legacy_rotation(x, pairs, theta, *, scales, group_size):
    out = x
    if scales is not None:
        out = out * scales.view(1, -1)
    hidden = out.shape[-1]
    normalized_group_size = _normalize_group_size(group_size, hidden)
    num_groups = hidden // normalized_group_size
    half_group = normalized_group_size // 2
    offsets = torch.arange(num_groups, device=out.device, dtype=torch.long).unsqueeze(1) * normalized_group_size
    pair_view = pairs.to(device=out.device, dtype=torch.long).view(pairs.shape[0], num_groups, half_group, 2)
    theta_view = theta.to(device=out.device, dtype=out.dtype).view(theta.shape[0], num_groups, half_group)
    for rot_idx in range(pair_view.shape[0]):
        idx_i = (pair_view[rot_idx, :, :, 0] + offsets).reshape(-1)
        idx_j = (pair_view[rot_idx, :, :, 1] + offsets).reshape(-1)
        xi = out[:, idx_i].view(out.shape[0], num_groups, half_group)
        xj = out[:, idx_j].view(out.shape[0], num_groups, half_group)
        cos_t = torch.cos(theta_view[rot_idx]).unsqueeze(0)
        sin_t = torch.sin(theta_view[rot_idx]).unsqueeze(0)
        next_out = out.clone()
        next_out[:, idx_i] = (xi * cos_t + xj * sin_t).reshape(out.shape[0], -1)
        next_out[:, idx_j] = (-xi * sin_t + xj * cos_t).reshape(out.shape[0], -1)
        out = next_out
    return out


def _legacy_rotation_arm(x, pairs, theta, *, scales, group_size, fused_rotation=None):
    del fused_rotation
    return _legacy_rotation(x, pairs, theta, scales=scales, group_size=group_size)


def _digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _peak(fn, *, warmup=2) -> int:
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    torch.cuda.synchronize()
    return peak


def _parse_shape(text: str) -> tuple[int, int]:
    rows, hidden = text.lower().split("x")
    return int(rows), int(hidden)


def _rotation_inputs(rows: int, hidden: int, device: torch.device, *, requires_grad: bool):
    torch.manual_seed(0)
    pairs, _ = paro_optimization.build_random_rotation_buffers(
        in_features=hidden, group_size=128, krot=8, pair_ratio=0.5, seed=0, device=device
    )
    x = torch.randn(rows, hidden, device=device, dtype=torch.float32, requires_grad=requires_grad)
    theta = (torch.randn(pairs.shape[0], hidden // 2, device=device, dtype=torch.float32) * 0.1).requires_grad_(
        requires_grad
    )
    scales = (torch.rand(hidden, device=device, dtype=torch.float32) + 0.5).requires_grad_(requires_grad)
    return x, pairs, theta, scales


def _run_rotation(op, x, pairs, theta, scales, upstream, *, grad: bool):
    if not grad:
        with torch.no_grad():
            return op(x, pairs, theta, scales=scales, group_size=128, fused_rotation=False)
    y = op(x, pairs, theta, scales=scales, group_size=128, fused_rotation=False)
    torch.autograd.grad(y, [x, theta, scales], grad_outputs=upstream)
    return y


def _empty_dequant_inputs(device: torch.device):
    in_features, out_features, group_size = 4096, 8192, 128
    groups = in_features // group_size
    qweight = torch.randint(
        -(2**31), 2**31 - 1, (out_features // 8, in_features), dtype=torch.int32, device=device
    ).t()
    qzeros = torch.randint(
        -(2**31), 2**31 - 1, (out_features // 8, groups), dtype=torch.int32, device=device
    ).t()
    scales = torch.rand((out_features, groups), dtype=torch.float32, device=device).t()
    return qweight, scales, qzeros


def _legacy_empty_dequant(qweight, scales, qzeros):
    qweight = qweight.contiguous()
    scales = scales.contiguous()
    qzeros = qzeros.contiguous()
    return torch.empty(qweight.shape[0], 0, device=qweight.device, dtype=scales.dtype)


def _optimize_kwargs(weight, inputs):
    return {
        "weight": weight,
        "bias": None,
        "inputs": inputs,
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "krot": 8,
        "pair_ratio": 0.5,
        "train_rows": 8,
        "val_rows": 8,
        "batch_size": 8,
        "rotation_epochs": 1,
        "finetune_epochs": 0,
        "rotation_lr": 0.05,
        "weight_lr": 1e-5,
        "quantizer_lr": 1e-6,
        "seed": 0,
        "fused_rotation": False,
        "stage_cudagraph": False,
        "stage_impl": "fast",
        "pair_impl": "fast",
        "quantizer_impl": "reference",
    }


def _optimize_digest(result) -> str:
    return _digest(result.pseudo_weight, result.pack_weight, result.theta, result.channel_scales)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shapes", default="2048x4096")
    parser.add_argument("--modes", default="grad,no_grad,dequant")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(args.device)
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    shapes = [_parse_shape(item) for item in args.shapes.split(",") if item.strip()]
    for rows, hidden in shapes:
        for mode in modes:
            if mode == "dequant":
                qweight, scales, qzeros = _empty_dequant_inputs(device)

                def baseline():
                    return _legacy_empty_dequant(qweight, scales, qzeros)

                def candidate():
                    return paro_dequantize(qweight, scales, qzeros, col_start=8, col_stop=8)

                base_out = baseline()
                cand_out = candidate()
                assert base_out.shape == cand_out.shape == (qweight.shape[0], 0)
                base_peak = _peak(baseline, warmup=2)
                cand_peak = _peak(candidate, warmup=2)
                result = ab(baseline, candidate, rounds=args.rounds, iters=args.iters, warmup=args.warmup)
                print(
                    f"dequant-empty rows={rows} hidden={hidden} "
                    f"peak_before={base_peak / MIB:.2f}MiB peak_after={cand_peak / MIB:.2f}MiB "
                    f"before={result.baseline.median:.4f}ms after={result.candidate.median:.4f}ms "
                    f"speedup={result.speedup:.3f}x noise={result.noise_floor * 100:.1f}% "
                    f"verdict={result.verdict()}"
                )
                continue
            if mode == "optimize":
                weight = torch.randn((rows, hidden), device=device, dtype=torch.float32) * 0.02
                inputs = torch.randn((16, hidden), device=device, dtype=torch.float32)
                kwargs = _optimize_kwargs(weight, inputs)
                shipped_apply_rotation = paro_optimization._apply_rotation

                def baseline():
                    paro_optimization._apply_rotation = _legacy_rotation_arm
                    try:
                        return paro_optimization.optimize_paro_linear(**kwargs)
                    finally:
                        paro_optimization._apply_rotation = shipped_apply_rotation

                def candidate():
                    paro_optimization._apply_rotation = shipped_apply_rotation
                    return paro_optimization.optimize_paro_linear(**kwargs)

                base_out = baseline()
                cand_out = candidate()
                assert _optimize_digest(base_out) == _optimize_digest(cand_out)
                del base_out, cand_out
                base_peak = _peak(baseline, warmup=1)
                cand_peak = _peak(candidate, warmup=1)
                result = ab(baseline, candidate, rounds=args.rounds, iters=args.iters, warmup=args.warmup)
                print(
                    f"optimize-rotation rows={rows} hidden={hidden} "
                    f"peak_before={base_peak / MIB:.2f}MiB peak_after={cand_peak / MIB:.2f}MiB "
                    f"before={result.baseline.median:.3f}ms after={result.candidate.median:.3f}ms "
                    f"speedup={result.speedup:.3f}x noise={result.noise_floor * 100:.1f}% "
                    f"verdict={result.verdict()}"
                )
                continue

            grad = mode == "grad"
            x, pairs, theta, scales = _rotation_inputs(rows, hidden, device, requires_grad=grad)
            upstream = torch.randn(rows, hidden, device=device, dtype=torch.float32) if grad else None

            def baseline():
                return _run_rotation(_legacy_rotation_arm, x, pairs, theta, scales, upstream, grad=grad)

            def candidate():
                return _run_rotation(paro_optimization._apply_rotation, x, pairs, theta, scales, upstream, grad=grad)

            base_out = baseline()
            cand_out = candidate()
            assert torch.equal(base_out.detach(), cand_out.detach())
            base_peak = _peak(baseline, warmup=2)
            cand_peak = _peak(candidate, warmup=2)
            result = ab(baseline, candidate, rounds=args.rounds, iters=args.iters, warmup=args.warmup)
            print(
                f"rotation-{mode} rows={rows} hidden={hidden} "
                f"peak_before={base_peak / MIB:.2f}MiB peak_after={cand_peak / MIB:.2f}MiB "
                f"before={result.baseline.median:.3f}ms after={result.candidate.median:.3f}ms "
                f"speedup={result.speedup:.3f}x noise={result.noise_floor * 100:.1f}% "
                f"verdict={result.verdict()} digest={_digest(cand_out)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
