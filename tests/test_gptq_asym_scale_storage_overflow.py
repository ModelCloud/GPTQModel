# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Asymmetric GPTQ scale storage must preserve finite FP16 replay codes.

GPTQ stores group scales as FP16. An asymmetric grid with its zero point at a
code endpoint decodes the top code as ``maxq * scale``. The FP32 scale can be
finite while its FP16 rounding makes that product exceed the FP16 maximum, so
the checkpoint decodes to ``inf``. Packing must lower only those scales to the
largest FP16 value that keeps the affected code finite. A bounded FP16 fit
can select an interior code even when the nominal grid endpoint overflows.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import FORMAT, QuantizeConfig
from gptqmodel.quantization.quantizer import FitLimits, Quantizer, _finite_code_bounds


FP16_MAX = float(torch.finfo(torch.float16).max)
IN_FEATURES = 64
OUT_FEATURES = 32


def _fit(bits, weight):
    qcfg = QuantizeConfig(bits=bits, group_size=-1, sym=False, desc_act=False, format=FORMAT.GPTQ)
    quantizer = Quantizer(qcfg, shape=1)
    quantizer.configure(bits=bits, perchannel=True, sym=False)
    grid = quantizer.fit_weight(weight.detach().float(), FitLimits.for_dtype(torch.float16))
    return grid


def _module(bits):
    return TorchLinear(
        bits=bits,
        group_size=-1,
        desc_act=False,
        sym=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        register_buffers=False,
        format=FORMAT.GPTQ,
        name="layer.q_proj",
    )


def _pack(module, method, linear, grid):
    g_idx = torch.zeros(IN_FEATURES, dtype=torch.int32, device=linear.weight.device)
    if method == "pack_gpu":
        module.pack_gpu(linear, grid.scale, grid.zero, g_idx, device=linear.weight.device)
    elif method == "pack_block":
        module.pack_block(linear, grid.scale, grid.zero, g_idx, workers=1)
    else:
        module.pack_original(linear, grid.scale, grid.zero, g_idx)


def _linear(weight):
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False, device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(weight)
    return linear


def _widest_code_factor(module, grid):
    """``max(zero, maxq - zero)`` per stored group, in the checkpoint layout."""

    zero = grid.zero.T.to(torch.float32)
    return torch.maximum(zero, float(module.maxq) - zero)


def _extreme_weight():
    weight = torch.full((OUT_FEATURES, IN_FEATURES), 10.0, dtype=torch.float16)
    weight[0, 0] = torch.finfo(torch.float16).max
    return weight


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_asymmetric_top_code_decodes_finitely_in_fp16(bits):
    weight = _extreme_weight()
    grid = _fit(bits, weight)
    module = _module(bits)
    _pack(module, "pack_block", _linear(weight), grid)

    assert module.scales.dtype is torch.float16
    factor = _widest_code_factor(module, grid)
    decoded = module.scales.float() * factor
    assert torch.isfinite(decoded).all()
    assert decoded.max().item() <= FP16_MAX
    # The repair must actually run for the extreme group, not merely pass.
    assert module.scales.float().max().item() < grid.scale.max().item()
    # The stored layout is now self-consistent, so the dense decode keeps the
    # requested FP16 width instead of widening to FP32.
    dense = module.dequantize_weight(dtype=torch.float16)
    assert dense.dtype is torch.float16
    assert torch.isfinite(dense).all()
    assert dense[0, 0] == (module.scales[0, 0] * module.maxq)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_mixed_sign_replay_preserves_selected_codes(bits):
    weight = _extreme_weight()
    weight[0, 1] = -FP16_MAX
    grid = _fit(bits, weight)
    # The fit can exclude an endpoint of a mixed-sign grid. Packing receives
    # the reconstruction after those code bounds have been applied.
    codes = ((weight.double() / grid.scale).round() + grid.zero).clamp(grid.code_lo, grid.code_hi)
    centered_codes = codes - grid.zero
    replay = (centered_codes * grid.scale).to(torch.float16)

    module = _module(bits)
    _pack(module, "pack_block", _linear(replay), grid)

    torch.testing.assert_close(module.scales, grid.scale.T.to(torch.float16), rtol=0, atol=0)
    decoded = module.dequantize_weight(dtype=torch.float32)
    expected = centered_codes.T.to(decoded) * module.scales.float()
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    assert torch.isfinite(decoded.to(torch.float16)).all()


def test_ordinary_asymmetric_scale_is_unchanged():
    weight = torch.linspace(-0.5, 0.5, IN_FEATURES, dtype=torch.float16).repeat(OUT_FEATURES, 1)
    grid = _fit(4, weight)
    module = _module(4)
    _pack(module, "pack_block", _linear(weight), grid)

    expected = grid.scale.T.to(torch.float16)
    assert torch.equal(module.scales, expected)


def test_symmetric_scale_is_not_lowered():
    weight = torch.full((OUT_FEATURES, IN_FEATURES), 10.0, dtype=torch.float16)
    weight[0, 0] = torch.finfo(torch.float16).max
    qcfg = QuantizeConfig(bits=4, group_size=-1, sym=True, desc_act=False, format=FORMAT.GPTQ)
    quantizer = Quantizer(qcfg, shape=1)
    quantizer.configure(bits=4, perchannel=True, sym=True)
    grid = quantizer.fit_weight(weight.float(), FitLimits.for_dtype(torch.float16))

    module = TorchLinear(
        bits=4, group_size=-1, desc_act=False, sym=True,
        in_features=IN_FEATURES, out_features=OUT_FEATURES, bias=False,
        register_buffers=False, format=FORMAT.GPTQ, name="layer.q_proj",
    )
    _pack(module, "pack_block", _linear(weight), grid)
    assert torch.equal(module.scales, grid.scale.T.to(torch.float16))


@pytest.mark.parametrize("method", ["pack_block", "pack_original", "pack_gpu"])
def test_all_packers_repair_asymmetric_scale(method):
    if method == "pack_gpu" and not torch.cuda.is_available():
        pytest.skip("pack_gpu requires a CUDA or ROCm device")
    device = "cuda" if method == "pack_gpu" else "cpu"
    weight = _extreme_weight().to(device)
    grid = _fit(4, weight)
    module = _module(4)
    _pack(module, method, _linear(weight), grid)

    factor = _widest_code_factor(module, grid).to(module.scales.device)
    decoded = module.scales.float() * factor
    assert torch.isfinite(decoded).all()
    assert decoded.max().item() <= FP16_MAX


@pytest.mark.parametrize("method", ["pack_block", "pack_original", "pack_gpu"])
@pytest.mark.parametrize("source_scale", [8192.0, 9356.8])
def test_pack_preserves_wide_asymmetric_grid(method, source_scale):
    if method == "pack_gpu" and not torch.cuda.is_available():
        pytest.skip("pack_gpu requires a CUDA or ROCm device")
    device = "cuda" if method == "pack_gpu" else "cpu"
    scale = torch.full((OUT_FEATURES, 1), source_scale, device=device)
    zero = torch.zeros_like(scale)
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, 0] = 15 * source_scale
        linear.weight[:, 1] = 8 * source_scale
        linear.weight[:, 2] = 7 * source_scale

    module = _module(4)
    g_idx = torch.zeros(IN_FEATURES, dtype=torch.int32, device=device)
    getattr(module, method)(linear, scale, zero, g_idx)

    torch.testing.assert_close(module.scales, scale.T.to(module.scales), rtol=0, atol=0)
    decoded = module.dequantize_weight(dtype=torch.float32)
    expected = torch.zeros_like(decoded)
    expected[:3] = torch.tensor([[15], [8], [7]], device=decoded.device) * scale.T.half().to(decoded)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["pack_block", "pack_original", "pack_gpu"])
def test_pack_repairs_stored_scale_without_moving_code_thresholds(method):
    if method == "pack_gpu" and not torch.cuda.is_available():
        pytest.skip("pack_gpu requires a CUDA or ROCm device")
    device = "cuda" if method == "pack_gpu" else "cpu"
    scale = torch.full((OUT_FEATURES, 1), 65504 / 15, device=device)
    zero = torch.zeros_like(scale)
    # Exercise both endpoint zero points. 6549 is below 1.5 steps of the
    # supplied scale, but above 1.5 steps of the repaired checkpoint scale.
    zero[1::2] = 15
    sign = torch.where(zero == 0, 1, -1)
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False, device=device)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, :2] = sign * torch.tensor([65504.0, 6549.0], device=device)

    module = _module(4)
    g_idx = torch.zeros(IN_FEATURES, dtype=torch.int32, device=device)
    getattr(module, method)(linear, scale, zero, g_idx)

    # 4368 * 15 is the overflow midpoint. 4364 is its FP16 predecessor.
    assert (module.scales == 4364).all()
    decoded = module.dequantize_weight(dtype=torch.float32)
    expected = torch.zeros_like(decoded)
    expected[:2] = torch.tensor([[65460.0], [4364.0]], device=decoded.device) * sign.T.to(decoded)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["pack_block", "pack_original", "pack_gpu"])
def test_bounded_endpoint_does_not_lower_scale(method):
    if method == "pack_gpu" and not torch.cuda.is_available():
        pytest.skip("pack_gpu requires a CUDA or ROCm device")
    device = "cuda" if method == "pack_gpu" else "cpu"
    # The nominal 15th step of this FP32 grid is just over the FP16 limit, so
    # the quantizer's code bound is 14. Every selected code stays finite with
    # the rounded scale, so the stored scale must not be lowered.
    scale = torch.full((OUT_FEATURES, 1), 4366.93359375, device=device)
    zero = torch.zeros_like(scale)
    lo, hi = _finite_code_bounds(scale, zero, 15, False, FP16_MAX)
    assert (hi == 14).all()

    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False, device=device, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, 0] = 14 * scale[:, 0]
        linear.weight[:, 1] = 7 * scale[:, 0]

    module = _module(4)
    g_idx = torch.zeros(IN_FEATURES, dtype=torch.int32, device=device)
    getattr(module, method)(linear, scale, zero, g_idx)

    torch.testing.assert_close(module.scales, scale.T.to(module.scales), rtol=0, atol=0)
    decoded = module.dequantize_weight(dtype=torch.float32)
    expected = torch.zeros_like(decoded)
    expected[:2] = torch.tensor([[14], [7]], device=decoded.device) * scale.T.half().to(decoded)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["pack_block", "pack_original", "pack_gpu"])
def test_asymmetric_bounded_replay_keeps_interior_code_finite(method):
    if method == "pack_gpu" and not torch.cuda.is_available():
        pytest.skip("pack_gpu requires a CUDA or ROCm device")
    device = "cuda" if method == "pack_gpu" else "cpu"
    # GPTQ fits corrected weights in FP32, then replays in the layer dtype.
    working = torch.zeros((OUT_FEATURES, IN_FEATURES), device=device)
    working[:, :2] = torch.tensor([65504.0, -74848.0], device=device)
    working[1::2].neg_()
    grid = _fit(4, working)
    codes = (working / grid.scale).round().add(grid.zero).clamp(grid.code_lo, grid.code_hi)
    replay = ((codes - grid.zero) * grid.scale).half()
    assert torch.isfinite(replay).all()

    module = _module(4)
    _pack(module, method, _linear(replay), grid)

    # The grid extends to eight steps, but only seven steps fit the replay.
    # 9360 * 7 rounds to infinity. The preceding scale, 9352, is safe.
    module.to(device)
    selectors = torch.eye(2, IN_FEATURES, device=device, dtype=torch.float16)
    result = module(selectors)
    expected = torch.empty((2, OUT_FEATURES), device=device, dtype=torch.float16)
    expected[0] = 65472.0
    expected[1] = -65472.0
    expected[:, 1::2].neg_()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert (module.scales == 9352).all()
