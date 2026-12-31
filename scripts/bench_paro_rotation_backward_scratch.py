#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro fused-rotation backward scratch and latency.

The legacy arm is an in-process autograd Function reproducing the pre-change
backward: it asks the native ``rotate_pair_grad`` op for the full inverse-rotated
activation plane and materializes the channel-scale product and input-gradient
planes out of place.  The candidate arm calls the shipped
``apply_paro_rotation_autograd``.  Both arms share the same kernel binary,
inputs, allocator and GPU clock state, so the delta is the change itself.

    PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_paro_rotation_backward_scratch.py \\
        --device cuda:0 --rows 1,16,512,2048,4096 --hidden 4096
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, self_check

from gptqmodel.utils.paro import (
    _apply_fused_rotation,
    _apply_fused_rotation_pair,
    _fused_grad_theta_op,
    _fused_grad_theta_ready,
    _fused_rotate_pair_grad_op,
    _fused_rotate_pair_grad_ready,
    _fused_rotate_pair_op,
    _fused_rotate_pair_ready,
    _resolve_rotation_launch,
    _rotation_requested_launch,
    apply_paro_rotation_autograd,
    build_identity_rotation_buffers,
    prewarm_paro_rotation_extension,
)


MIB = 1024 * 1024
_MODE_FLAGS = {
    "rotation": (False, True, True),
    "all": (True, True, True),
    "theta": (False, True, False),
    "scale": (False, False, True),
}


class _LegacyRotate(torch.autograd.Function):
    """Pre-change Paro rotation autograd path, kept as the benchmark baseline."""

    @staticmethod
    def forward(ctx, x, pairs, theta, scales, group_size):
        scale_tensor = None if scales is None else scales.contiguous()
        ctx.orig_shape = x.shape
        ctx.orig_dtype = x.dtype
        ctx.has_scale = scale_tensor is not None
        ctx.group_size = int(group_size)
        ctx.needs_x_grad = bool(x.requires_grad)
        ctx.needs_theta_grad = bool(theta.requires_grad)
        ctx.needs_scale_grad = bool(scale_tensor is not None and scale_tensor.requires_grad)
        y = _apply_fused_rotation(x, pairs, theta, scale_tensor, int(group_size))
        saved = (x, pairs, theta, y, scale_tensor) if ctx.has_scale else (x, pairs, theta, y)
        ctx.save_for_backward(*saved)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors
        x, pairs, theta, y = saved[:4]
        scale_tensor = saved[4] if ctx.has_scale else None
        group_size = ctx.group_size
        _, hidden = pairs.shape
        num_groups = hidden // group_size
        half_group = group_size // 2
        batch_rows = y.numel() // hidden
        grad = grad_out.reshape(batch_rows, hidden)
        grad_theta = None
        if ctx.needs_theta_grad:
            rotated = y.reshape(batch_rows, hidden)
            fused_pair_grad = (
                _fused_rotate_pair_grad_op() if _fused_rotate_pair_grad_ready(rotated, grad) else None
            )
            if fused_pair_grad is not None:
                cta_m, row_pad = _resolve_rotation_launch(
                    rotated,
                    scales=None,
                    group_size=int(group_size),
                    krot=int(theta.shape[0]),
                    requested_cta_m=_rotation_requested_launch()[0],
                    requested_row_pad=_rotation_requested_launch()[1],
                )
                rotated, grad, grad_theta = tuple(
                    fused_pair_grad(rotated, grad, pairs, theta, int(group_size), int(cta_m), int(row_pad))
                )
                grad_theta = grad_theta.reshape(theta.shape).to(theta.dtype)
            else:
                grad_theta = torch.zeros_like(theta)
                offsets = (
                    torch.arange(num_groups, device=pairs.device, dtype=torch.long).unsqueeze(1)
                    * group_size
                )
                krot = pairs.shape[0]
                neg_theta_all = theta.neg()
                pair_view_all = pairs.reshape(krot, num_groups, group_size)
                idx_i_all = (pair_view_all[:, :, 0::2] + offsets).reshape(krot, -1)
                idx_j_all = (pair_view_all[:, :, 1::2] + offsets).reshape(krot, -1)
                fused_grad_theta = (
                    _fused_grad_theta_op() if _fused_grad_theta_ready(rotated, grad) else None
                )
                fused_parts = [None] * krot if fused_grad_theta is not None else None
                fused_rotate_pair = (
                    _fused_rotate_pair_op() if _fused_rotate_pair_ready(rotated, grad) else None
                )
                for rot_idx in range(krot - 1, -1, -1):
                    pair_row = pairs.narrow(0, rot_idx, 1)
                    neg_theta = neg_theta_all.narrow(0, rot_idx, 1)
                    if fused_rotate_pair is not None:
                        rotated, grad = _apply_fused_rotation_pair(
                            rotated, grad, pair_row, neg_theta, group_size, op=fused_rotate_pair
                        )
                    else:
                        rotated = _apply_fused_rotation(rotated, pair_row, neg_theta, None, group_size)
                        grad = _apply_fused_rotation(grad, pair_row, neg_theta, None, group_size)
                    idx_i = idx_i_all[rot_idx]
                    idx_j = idx_j_all[rot_idx]
                    if fused_grad_theta is not None:
                        fused_parts[rot_idx] = fused_grad_theta(rotated, grad, idx_i, idx_j)
                        continue
                    xi = rotated[:, idx_i].reshape(batch_rows, num_groups, half_group)
                    xj = rotated[:, idx_j].reshape(batch_rows, num_groups, half_group)
                    grad_i = grad[:, idx_i].reshape(batch_rows, num_groups, half_group)
                    grad_j = grad[:, idx_j].reshape(batch_rows, num_groups, half_group)
                    grad_theta[rot_idx] = (grad_i * xj - grad_j * xi).sum(0).reshape(-1).to(theta.dtype)
                if fused_parts is not None:
                    grad_theta = torch.stack(fused_parts, dim=0).reshape(theta.shape).to(theta.dtype)
        else:
            grad = _apply_fused_rotation(grad, pairs, theta, None, group_size, reverse=True)
        if ctx.has_scale:
            scale_flat = scale_tensor.reshape(-1)
            grad_x = None
            if ctx.needs_x_grad:
                grad_x = (grad * scale_flat.unsqueeze(0)).reshape(ctx.orig_shape).to(ctx.orig_dtype)
            grad_scale = None
            if ctx.needs_scale_grad:
                grad_scale = (
                    (
                        x.reshape(batch_rows, hidden).to(torch.float32)
                        * grad.to(torch.float32)
                    )
                    .sum(0)
                    .to(dtype=scale_tensor.dtype, device=scale_tensor.device)
                    .reshape_as(scale_tensor)
                )
        else:
            grad_x = grad.reshape(ctx.orig_shape).to(ctx.orig_dtype) if ctx.needs_x_grad else None
            grad_scale = None
        return grad_x, None, grad_theta, grad_scale, None


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for tensor in tensors:
        if tensor is None:
            continue
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:12]


def _make_case(device, rows, hidden, krot, group_size, dtype):
    pairs, _, _ = build_identity_rotation_buffers(
        in_features=hidden, group_size=group_size, krot=krot, dtype=torch.float32, device=device
    )
    torch.manual_seed(17)
    theta = (torch.rand(krot, hidden // 2, device=device) * 0.5 - 0.25).to(dtype)
    scales = (torch.rand(1, hidden, device=device) * 0.5 + 0.5).to(dtype)
    return pairs, theta, scales


def _run_arm(arm, inputs, pairs, theta_base, scales_base, flags, group_size):
    nx, nt, ns = flags
    x, theta, scales, grad_out = inputs
    theta_leaf = theta_base.detach().clone().requires_grad_(nt)
    scales_leaf = scales_base.detach().clone().requires_grad_(ns)
    x_leaf = x.detach().clone().requires_grad_(nx)
    out = arm(x_leaf, pairs, theta_leaf, scales_leaf, group_size)
    leaves = [t for t in (x_leaf, theta_leaf, scales_leaf) if t.requires_grad]
    grads = torch.autograd.grad(out, leaves, grad_outputs=grad_out)
    return (out, *grads)


def _peak(fn, *, warmup: int = 2) -> int:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    torch.cuda.empty_cache()
    return peak


def _median_ms(fn, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", default="1,16,512,2048,4096")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--krot", type=int, default=8)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--modes", default="rotation,all,theta,scale")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if not prewarm_paro_rotation_extension(
        fused_rotation=True, group_size=args.group_size, krot=args.krot, device=device
    ):
        raise RuntimeError("Paro rotation extension is unavailable")
    if args.self_check:
        check = self_check(lambda: torch.mm(torch.randn(64, 64, device=device), torch.randn(64, 64, device=device)))
        print(f"self-check: noise {check.noise_floor * 100:.1f}% verdict={check.verdict()}")
    pairs, theta_base, scales_base = _make_case(
        device, 1, args.hidden, args.krot, args.group_size, dtype
    )
    print(
        f"device={torch.cuda.get_device_name(device)} torch={torch.__version__} "
        f"dtype={args.dtype} hidden={args.hidden} group_size={args.group_size} krot={args.krot}"
    )
    print("mode,rows,peak_before_mib,peak_after_mib,saved_mib,before_ms,after_ms,speedup,noise,verdict,digest_equal")
    for mode in args.modes.split(","):
        flags = _MODE_FLAGS[mode]
        for rows in (int(item) for item in args.rows.split(",")):
            torch.manual_seed(29)
            x = torch.randn(rows, args.hidden, device=device, dtype=dtype)
            grad_out = torch.randn(rows, args.hidden, device=device, dtype=dtype)
            inputs = (x, None, None, grad_out)

            def legacy():
                return _run_arm(
                    lambda a, b, c, d, e: _LegacyRotate.apply(a, b, c, d, e),
                    inputs,
                    pairs,
                    theta_base,
                    scales_base,
                    flags,
                    args.group_size,
                )

            def candidate():
                return _run_arm(
                    apply_paro_rotation_autograd,
                    inputs,
                    pairs,
                    theta_base,
                    scales_base,
                    flags,
                    args.group_size,
                )

            base_out = legacy()
            cand_out = candidate()
            digest_equal = _digest(base_out) == _digest(cand_out)
            base_peak = _peak(legacy)
            cand_peak = _peak(candidate)
            result = ab(
                legacy,
                candidate,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
            )
            print(
                f"{mode},{rows},{base_peak / MIB:.1f},{cand_peak / MIB:.1f},"
                f"{(base_peak - cand_peak) / MIB:.1f},"
                f"{result.baseline.median:.4f},{result.candidate.median:.4f},"
                f"{result.speedup:.3f},{result.noise_floor * 100:.1f},{result.verdict()},{digest_equal}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
