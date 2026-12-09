# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Asymmetric GPTQ scales must decode their widest code finitely in FP16.

GPTQ stores group scales as FP16. An asymmetric grid with its zero point at a
code endpoint decodes the top code as ``maxq * scale``. The FP32 scale can be
finite while its FP16 rounding makes that product exceed the FP16 maximum, so
the checkpoint decodes to ``inf``. Packing must lower only those scales to the
largest FP16 value whose widest code stays finite.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import FORMAT, QuantizeConfig
from gptqmodel.quantization.quantizer import FitLimits, Quantizer


FP16_MAX = float(torch.finfo(torch.float16).max)
IN_FEATURES = 64
OUT_FEATURES = 32


def _fit(bits, weight):
    qcfg = QuantizeConfig(bits=bits, group_size=-1, sym=False, desc_act=False, format=FORMAT.GPTQ)
    quantizer = Quantizer(qcfg, shape=1)
    quantizer.configure(bits=bits, perchannel=True, sym=False)
    grid = quantizer.fit_weight(weight.detach().float(), FitLimits.for_dtype(torch.float16))
    return grid


def _module(bits, device="cpu"):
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
    ).to(device)


def _pack(module, method, linear, grid):
    g_idx = torch.zeros(IN_FEATURES, dtype=torch.int32, device=linear.weight.device)
    if method == "pack_gpu":
        module.pack_gpu(linear, grid.scale, grid.zero, g_idx, device=linear.weight.device)
    elif method == "pack_block":
        module.pack_block(linear, grid.scale, grid.zero, g_idx, workers=1)
    else:
        module.pack_original(linear, grid.scale, grid.zero, g_idx)


def _widest_code_factor(module, grid):
    """``max(zero, maxq - zero)`` per stored group, in the checkpoint layout."""

    zero = grid.zero.T.to(torch.float32)
    return torch.maximum(zero, float(module.maxq) - zero)


def _extreme_weight(bits):
    weight = torch.full((OUT_FEATURES, IN_FEATURES), 10.0, dtype=torch.float16)
    weight[0, 0] = torch.finfo(torch.float16).max
    return weight


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_asymmetric_top_code_decodes_finitely_in_fp16(bits):
    weight = _extreme_weight(bits)
    grid = _fit(bits, weight)
    module = _module(bits)
    _pack(module, "pack_block", nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False), grid)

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


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_asymmetric_top_code_decodes_finitely_in_fp16_mixed_sign(bits):
    weight = torch.full((OUT_FEATURES, IN_FEATURES), 10.0, dtype=torch.float16)
    weight[0, 0] = torch.finfo(torch.float16).max
    weight[0, 1] = -torch.finfo(torch.float16).max
    grid = _fit(bits, weight)
    module = _module(bits)
    _pack(module, "pack_block", nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False), grid)

    factor = _widest_code_factor(module, grid)
    decoded = module.scales.float() * factor
    assert torch.isfinite(decoded).all()
    assert decoded.max().item() <= FP16_MAX


def test_ordinary_asymmetric_scale_is_unchanged():
    weight = torch.linspace(-0.5, 0.5, IN_FEATURES, dtype=torch.float16).repeat(OUT_FEATURES, 1)
    grid = _fit(4, weight)
    module = _module(4)
    _pack(module, "pack_block", nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False), grid)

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
    _pack(module, "pack_block", nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False), grid)
    assert torch.equal(module.scales, grid.scale.T.to(torch.float16))


@pytest.mark.parametrize("method", ["pack_block", "pack_original", "pack_gpu"])
def test_all_packers_repair_asymmetric_scale(method):
    if method == "pack_gpu" and not torch.cuda.is_available():
        pytest.skip("pack_gpu requires a CUDA or ROCm device")
    device = "cuda" if method == "pack_gpu" else "cpu"
    weight = _extreme_weight(4)
    grid = _fit(4, weight)
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False, device=device)
    with torch.no_grad():
        linear.weight.copy_(weight.float())
    module = _module(4, device=device)
    _pack(module, method, linear, grid)

    factor = _widest_code_factor(module, grid)
    decoded = module.scales.float() * factor
    assert torch.isfinite(decoded).all()
    assert decoded.max().item() <= FP16_MAX


def test_helper_leaves_representable_scale_bitwise_identical():
    from gptqmodel.nn_modules.qlinear import _bound_affine_scale_for_storage

    scales = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float32)
    zeros = torch.tensor([[0.0, 8.0, 15.0]], dtype=torch.float32)
    out = _bound_affine_scale_for_storage(scales, zeros, maxq=15, sym=False)
    assert torch.equal(out, scales)


def test_helper_repairs_only_overflowing_lanes():
    from gptqmodel.nn_modules.qlinear import _bound_affine_scale_for_storage

    scales = torch.tensor([[4366.93, 1.0]], dtype=torch.float32)
    zeros = torch.tensor([[0.0, 8.0]], dtype=torch.float32)
    out = _bound_affine_scale_for_storage(scales, zeros, maxq=15, sym=False)
    assert out[0, 1].item() == 1.0
    assert out[0, 0].item() < scales[0, 0].item()
    assert torch.isfinite(out.to(torch.float16) * torch.tensor([[15.0, 7.0]], dtype=torch.float16)).all()


def test_unrepresentable_scale_still_fails_closed():
    from gptqmodel.nn_modules.qlinear import _bound_affine_scale_for_storage

    scales = torch.tensor([[65520.0]], dtype=torch.float32)
    zeros = torch.tensor([[0.0]], dtype=torch.float32)
    out = _bound_affine_scale_for_storage(scales, zeros, maxq=15, sym=False)
    # The scale itself is not representable, so the storage validator keeps
    # owning that failure instead of silently lowering it.
    assert torch.equal(out, scales)
