# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro optimizer rotation scratch and bitwise parity regressions.

"""Regression tests for the non-fused Paro optimizer rotation path.

The reference optimizer rotation cloned the whole activation/weight plane for
every Givens stage and retained each stage's gathered pair operands for
backward.  The bounded path rotates row tiles in place and recomputes stage
states in the backward node while preserving every output and gradient bit.
"""

import pytest
import torch

from gptqmodel.quantization.paro import optimization as paro_optimization
from gptqmodel.quantization.paro.optimization import _apply_rotation
from gptqmodel.utils.paro import _normalize_group_size


MIB = 1024**2
requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required for Paro rotation peak measurements",
)


def _legacy_rotation(x, pairs, theta, *, scales, group_size):
    """Pre-change non-fused rotation used as the bitwise reference."""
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


def _peak_delta(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    torch.cuda.empty_cache()
    return peak


def _cases(device, dtype, rows=7, hidden=32, group_size=8, krot=4, pair_ratio=0.5):
    torch.manual_seed(rows * 100 + hidden)
    x = torch.randn(rows, hidden, device=device, dtype=dtype)
    pairs, _ = paro_optimization.build_random_rotation_buffers(
        in_features=hidden,
        group_size=group_size,
        krot=krot,
        pair_ratio=pair_ratio,
        seed=2,
        device=device,
    )
    theta = torch.randn(pairs.shape[0], hidden // 2, device=device, dtype=dtype) * 0.3
    scales = torch.rand(hidden, device=device, dtype=dtype) + 0.5
    return x, pairs, theta, scales


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale_dtype", [None, torch.float32])
def test_paro_nonfused_rotation_matches_legacy_reference(dtype, scale_dtype):
    """Forward and every requested gradient stay bitwise identical on CPU."""
    x, pairs, theta, scales = _cases("cpu", dtype)
    if scale_dtype is None:
        use_scales = False
    else:
        use_scales = True
        scales = scales.to(dtype=scale_dtype)

    for grad_flags in ((True, True, True), (False, True, True), (True, False, True), (False, False, True)):
        if not use_scales and not (grad_flags[0] or grad_flags[1]):
            continue
        xr = x.clone().requires_grad_(grad_flags[0])
        thr = theta.clone().requires_grad_(grad_flags[1])
        scr = scales.clone().requires_grad_(grad_flags[2]) if use_scales else None
        actual = _apply_rotation(xr, pairs, thr, scales=scr, group_size=8, fused_rotation=False)
        upstream = torch.randn_like(actual)

        xl = x.clone().requires_grad_(True)
        thl = theta.clone().requires_grad_(True)
        scl = scales.clone().requires_grad_(True) if use_scales else None
        expected = _legacy_rotation(xl, pairs, thl, scales=scl, group_size=8)
        assert torch.equal(actual, expected)

        active = [t for t, flag in ((xr, grad_flags[0]), (thr, grad_flags[1]), (scr, grad_flags[2])) if t is not None and flag]
        ref_inputs = [xl, thl] + ([scl] if scl is not None else [])
        ref_grads = torch.autograd.grad(expected, ref_inputs, grad_outputs=upstream)
        actual_grads = torch.autograd.grad(actual, active, grad_outputs=upstream)
        names = [name for name, flag in (("x", grad_flags[0]), ("theta", grad_flags[1])) if flag]
        if use_scales and grad_flags[2]:
            names.append("scales")
        expected_by_name = {
            "x": ref_grads[0],
            "theta": ref_grads[1],
            **({"scales": ref_grads[2]} if use_scales else {}),
        }
        for name, grad in zip(names, actual_grads):
            assert torch.equal(grad, expected_by_name[name]), f"{name} gradient drifted"


def test_paro_nonfused_rotation_partial_pairs_and_noncontiguous_inputs(monkeypatch):
    """Partial pair schedules, non-contiguous views and forced multi-tile rows stay bitwise."""
    device = torch.device("cpu")
    hidden, rows, group_size = 32, 9, 8
    base = torch.randn(rows, hidden + 8, dtype=torch.float32)
    x = base[:, :hidden]
    assert not x.is_contiguous()
    pairs, _ = paro_optimization.build_random_rotation_buffers(
        in_features=hidden, group_size=group_size, krot=4, pair_ratio=0.25, seed=3, device=device
    )
    theta = torch.randn(pairs.shape[0], hidden // 2, dtype=torch.float32) * 0.2
    scales = torch.rand(hidden, dtype=torch.float32) + 0.5

    # Force several row tiles so the tiled forward path runs on this tiny shape.
    monkeypatch.setattr(paro_optimization, "_PARO_OPT_ROTATION_TILE_BYTES", 256, raising=False)
    xr = x.clone().requires_grad_(True)
    thr = theta.clone().requires_grad_(True)
    scr = scales.clone().requires_grad_(True)
    actual = _apply_rotation(xr, pairs, thr, scales=scr, group_size=group_size, fused_rotation=False)
    upstream = torch.randn_like(actual)

    xl = x.clone().requires_grad_(True)
    thl = theta.clone().requires_grad_(True)
    scl = scales.clone().requires_grad_(True)

    def legacy():
        return _legacy_rotation(xl, pairs, thl, scales=scl, group_size=group_size)

    # The legacy reference still works because it only slices rows, not tiles.
    expected = legacy()
    assert torch.equal(actual, expected)
    actual_grads = torch.autograd.grad(actual, [xr, thr, scr], grad_outputs=upstream)
    expected_grads = torch.autograd.grad(expected, [xl, thl, scl], grad_outputs=upstream)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert torch.equal(actual_grad, expected_grad)


def test_paro_nonfused_rotation_empty_rows_and_zero_pairs():
    """Boundary cases keep the output contract without a zero-size reshape failure."""
    hidden = 32
    pairs, _ = paro_optimization.build_random_rotation_buffers(
        in_features=hidden, group_size=8, krot=2, pair_ratio=0.5, seed=0, device=torch.device("cpu")
    )
    theta = torch.randn(pairs.shape[0], hidden // 2, dtype=torch.float32, requires_grad=True)
    scales = (torch.rand(hidden, dtype=torch.float32) + 0.5).requires_grad_(True)

    empty = torch.empty(0, hidden, dtype=torch.float32, requires_grad=True)
    out = _apply_rotation(empty, pairs, theta, scales=scales, group_size=8, fused_rotation=False)
    assert out.shape == (0, hidden)
    theta_grad, scale_grad = torch.autograd.grad(out.sum(), [theta, scales])
    assert theta_grad.shape == theta.shape and torch.equal(theta_grad, torch.zeros_like(theta))
    assert scale_grad.shape == scales.shape and torch.equal(scale_grad, torch.zeros_like(scales))

    no_pairs = torch.empty((0, hidden), dtype=torch.int16)
    no_theta = torch.empty((0, hidden // 2), dtype=torch.float32)
    x = torch.randn(3, hidden, dtype=torch.float32, requires_grad=True)
    no_scale = _apply_rotation(x, no_pairs, no_theta, scales=None, group_size=8, fused_rotation=False)
    assert no_scale is x
    scaled = _apply_rotation(x, no_pairs, no_theta, scales=scales, group_size=8, fused_rotation=False)
    assert torch.equal(scaled, x * scales.view(1, -1))


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_paro_nonfused_rotation_cuda_matches_legacy_reference(dtype):
    """CUDA forward and gradients stay bitwise identical to the legacy path."""
    x, pairs, theta, scales = _cases(torch.device("cuda"), dtype)
    xr = x.clone().requires_grad_(True)
    thr = theta.clone().requires_grad_(True)
    scr = scales.clone().requires_grad_(True)
    actual = _apply_rotation(xr, pairs, thr, scales=scr, group_size=8, fused_rotation=False)
    upstream = torch.randn_like(actual)

    xl = x.clone().requires_grad_(True)
    thl = theta.clone().requires_grad_(True)
    scl = scales.clone().requires_grad_(True)
    expected = _legacy_rotation(xl, pairs, thl, scales=scl, group_size=8)
    assert torch.equal(actual, expected)
    actual_grads = torch.autograd.grad(actual, [xr, thr, scr], grad_outputs=upstream)
    expected_grads = torch.autograd.grad(expected, [xl, thl, scl], grad_outputs=upstream)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert torch.equal(actual_grad, expected_grad)


@requires_nvidia_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("with_grad", "limit_mib"),
    [(False, 100), (True, 320)],
)
def test_paro_nonfused_rotation_peak_bounded(with_grad, limit_mib):
    """The non-fused rotation bounds its transient planes at a real layer size."""
    device = torch.device("cuda")
    rows, hidden, group_size, krot = 2048, 4096, 128, 8
    x, pairs, theta, scales = _cases(device, torch.float32, rows=rows, hidden=hidden, group_size=group_size, krot=krot)
    upstream = torch.randn(rows, hidden, device=device, dtype=torch.float32)

    def run_grad():
        a = x.clone()
        a.requires_grad_(True)
        b = theta.clone()
        b.requires_grad_(True)
        c = scales.clone()
        c.requires_grad_(True)
        y = _apply_rotation(a, pairs, b, scales=c, group_size=group_size, fused_rotation=False)
        torch.autograd.grad(y, [a, b, c], grad_outputs=upstream)

    def run_no_grad():
        with torch.no_grad():
            return _apply_rotation(x, pairs, theta, scales=scales, group_size=group_size, fused_rotation=False)

    if with_grad:
        run_grad()
        peak = _peak_delta(run_grad)
        label = "gradient rotation"
    else:
        run_no_grad()
        peak = _peak_delta(run_no_grad)
        label = "forward rotation"
    assert peak < limit_mib * MIB, f"{label} peak {peak / MIB:.1f} MiB exceeded {limit_mib} MiB"


@requires_nvidia_cuda
@pytest.mark.cuda
def test_paro_optimize_linear_rotation_stage_peak_bounded():
    """One rotation optimizer epoch stays bounded on the layer-scope non-fused path."""
    device = torch.device("cuda")
    weight = torch.randn((1024, 2048), device=device, dtype=torch.float32) * 0.02
    inputs = torch.randn((16, 2048), device=device, dtype=torch.float32)

    def run():
        return paro_optimization.optimize_paro_linear(
            weight=weight,
            bias=None,
            inputs=inputs,
            bits=4,
            group_size=128,
            sym=True,
            krot=8,
            pair_ratio=0.5,
            train_rows=8,
            val_rows=8,
            batch_size=8,
            rotation_epochs=1,
            finetune_epochs=0,
            rotation_lr=0.05,
            weight_lr=1e-5,
            quantizer_lr=1e-6,
            seed=0,
            fused_rotation=False,
            stage_cudagraph=False,
            stage_impl="fast",
            pair_impl="fast",
            quantizer_impl="reference",
        )

    result = run()
    del result
    peak = _peak_delta(run)
    assert peak < 90 * MIB, f"optimize rotation stage peak {peak / MIB:.1f} MiB exceeded 90 MiB"
