# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public dense-weight decoding for MACaQ, NVFP4, Tetra and LLVQ linears."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel import CodeBookSearchConfig, LLVQConfig, OffloadConfig
from gptqmodel.looper.llvq_processor import LLVQ
from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.nn_modules.qlinear.nvfp4 import NVFP4Linear
from gptqmodel.nn_modules.qlinear.spqr import SpQRLinear
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import TetraConfig
from gptqmodel.quantization.spqr import fit_spqr_weight
from gptqmodel.quantization.tetra import Tetra
from gptqmodel.utils.backend import BACKEND


def _devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _e2m1_levels(dtype=torch.float64, device=None):
    return torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=dtype,
        device=device,
    )


def _e4m3_value(code: int) -> float:
    # GPT-QModel clamps the stored zero scale code to the first grid value.
    code = max(1, code)
    exponent = (code >> 3) & 0xF
    mantissa = code & 0x7
    if exponent == 0:
        return mantissa / 8.0 * 2.0**-6
    return (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)


def _macaq_oracle(module: MacaqLinear, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    packed = module.W_packed
    rows = packed.shape[0]
    in_features = packed.shape[1] * 2
    lo = (packed.to(torch.int64) & 0x0F)
    hi = ((packed.to(torch.int64) >> 4) & 0x0F)
    codes = torch.stack((lo, hi), dim=-1).reshape(rows, in_features)
    magnitude = _e2m1_levels(dtype, packed.device)[codes & 7]
    sign = torch.where((codes & 8) != 0, -1.0, 1.0).to(dtype)
    weight = magnitude * sign
    scale = torch.pow(
        torch.tensor(2.0, dtype=dtype, device=packed.device),
        module.W_scales.to(dtype) - 127.0,
    )
    weight = weight * scale.repeat_interleave(module.block_size, dim=1)
    if module.BH is not None:
        block = module.BH.shape[0]
        bh = module.BH.to(dtype)
        weight = (weight.reshape(rows, -1, block) @ bh.T).reshape(rows, in_features)
    if module.pre_scale is not None:
        weight = weight * module.pre_scale.to(dtype).unsqueeze(0)
    return weight


def _nvfp4_oracle(module: NVFP4Linear, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    packed = module.weight
    rows = packed.shape[0]
    in_features = packed.shape[1] * 2
    lo = (packed.to(torch.int64) & 0x0F)
    hi = ((packed.to(torch.int64) >> 4) & 0x0F)
    codes = torch.stack((lo, hi), dim=-1).reshape(rows, in_features)
    levels = _e2m1_levels(dtype, packed.device)
    values = torch.where((codes & 8) != 0, levels[codes & 7] * -1.0, levels[codes & 7])
    scale_codes = module.weight_scale.to(torch.int64)
    values_table = torch.tensor(
        [_e4m3_value(code) for code in range(256)], dtype=dtype, device=packed.device
    )
    block_scale = values_table[scale_codes]
    effective_scale = block_scale * module.weight_scale_2.to(dtype)
    weight = values * effective_scale.repeat_interleave(16, dim=1)
    return weight


def _tetra_quantized(in_features: int = 120, out_features: int = 8, seed: int = 3):
    torch.manual_seed(seed)
    layer = nn.Linear(in_features, out_features, bias=True)
    weight = layer.weight.data.float()
    generator = torch.Generator().manual_seed(seed + 1)
    hessian = torch.randn(in_features, in_features, generator=generator)
    hessian = hessian @ hessian.t() / in_features + torch.eye(in_features)
    task = Tetra(
        layer,
        TetraConfig(search_effort="fast", percdamp=0.05, offload=OffloadConfig(enabled=False)),
    )
    task.nsamples = 128
    result, _ = task.quantize_weight(weight, hessian, target_dtype=torch.float32)
    return layer, result


def _llvq_quantized(in_features: int = 48, out_features: int = 8, seed: int = 5):
    torch.manual_seed(seed)
    layer = nn.Linear(in_features, out_features, bias=True)
    # Give one input column a much smaller typical magnitude so the LLVQ
    # column scaling folds a non-unit factor into `rotation_signs`.
    with torch.no_grad():
        layer.weight[:, 7].mul_(0.05)
    weight = layer.weight.data.float()
    generator = torch.Generator().manual_seed(seed + 1)
    hessian = torch.randn(in_features, in_features, generator=generator)
    hessian = hessian @ hessian.t() / in_features + torch.eye(in_features)
    config = LLVQConfig(
        codebook_search=CodeBookSearchConfig("fast"),
        percdamp=0.05,
        offload=OffloadConfig(enabled=False),
    )
    task = LLVQ(layer, config)
    task.nsamples = 128
    result, _ = task.quantize_weight(weight, hessian, target_dtype=torch.float32)
    return layer, result


def _build_tetra(linear, result, cls, backend):
    module = cls(
        bits=2,
        in_features=linear.in_features,
        out_features=linear.out_features,
        bias=linear.bias is not None,
        register_buffers=False,
        backend=backend,
        dtype=torch.float32,
    )
    module.pack(linear=linear, tetra_result=result)
    return module


def _assert_no_new_persistent_weight(module, call):
    keys_before = set(module.state_dict().keys())
    weight = call()
    assert set(module.state_dict().keys()) == keys_before
    return weight


@pytest.mark.parametrize("device", _devices())
def test_macaq_effective_weight_restores_model_frame(device):
    torch.manual_seed(0)
    module = MacaqLinear(
        bits=4,
        group_size=32,
        in_features=64,
        out_features=8,
        bias=True,
        activation_precision="w4a16",
        rotation="hadamard",
        pre_mode="balance",
        dtype=torch.float32,
    )
    module.W_packed.copy_(
        torch.randint(0, 256, module.W_packed.shape, generator=torch.Generator().manual_seed(1))
    )
    module.W_scales.copy_(
        torch.randint(120, 134, module.W_scales.shape, generator=torch.Generator().manual_seed(2))
    )
    # Non-identity Hadamard and non-unit pre-scale prove the model-frame
    # restoration is present.
    module.BH.copy_(torch.randn(32, 32, generator=torch.Generator().manual_seed(3)))
    module.pre_scale.copy_(torch.linspace(0.5, 2.0, 64))
    module.bias.copy_(torch.randn(8, generator=torch.Generator().manual_seed(4)))
    module = module.to(device)

    expected = _macaq_oracle(module, dtype=torch.float64)
    effective = _assert_no_new_persistent_weight(
        module, lambda: module.effective_weight(dtype=torch.float64)
    )
    assert effective.shape == (module.out_features, module.in_features)
    assert effective.dtype == torch.float64
    assert effective.device == module.W_packed.device
    torch.testing.assert_close(effective, expected, rtol=0, atol=1e-12)

    default_weight = module.effective_weight()
    assert default_weight.dtype == torch.float32
    torch.testing.assert_close(default_weight, expected.to(torch.float32), rtol=0, atol=1e-6)

    x = torch.randn(4, module.in_features, generator=torch.Generator().manual_seed(5)).to(device)
    reference = x @ expected.to(torch.float32).T + module.bias.to(torch.float32)
    torch.testing.assert_close(module(x), reference, rtol=1e-4, atol=1e-4)


def test_macaq_effective_weight_plain_mxfp4_has_no_transform():
    module = MacaqLinear(
        bits=4,
        group_size=32,
        in_features=64,
        out_features=4,
        bias=False,
        rotation="none",
        pre_mode="none",
        dtype=torch.float32,
    )
    module.W_packed.copy_(
        torch.randint(0, 256, module.W_packed.shape, generator=torch.Generator().manual_seed(11))
    )
    module.W_scales.copy_(
        torch.randint(120, 134, module.W_scales.shape, generator=torch.Generator().manual_seed(12))
    )
    expected = _macaq_oracle(module, dtype=torch.float64)
    torch.testing.assert_close(
        module.effective_weight(dtype=torch.float64), expected, rtol=0, atol=1e-12
    )


def test_macaq_effective_weight_is_independent_of_activation_precision():
    modules = []
    for precision in ("w4a4", "w4a16"):
        module = MacaqLinear(
            bits=4,
            group_size=32,
            in_features=64,
            out_features=4,
            bias=False,
            activation_precision=precision,
            dtype=torch.float32,
        )
        module.W_packed.copy_(
            torch.randint(
                0, 256, module.W_packed.shape, generator=torch.Generator().manual_seed(21)
            )
        )
        module.W_scales.copy_(
            torch.randint(
                120, 134, module.W_scales.shape, generator=torch.Generator().manual_seed(22)
            )
        )
        modules.append(module)
    w4a4, w4a16 = modules
    torch.testing.assert_close(w4a4.effective_weight(), w4a16.effective_weight(), rtol=0, atol=0)
    torch.testing.assert_close(
        w4a4.effective_weight(), _macaq_oracle(w4a4).to(torch.float32), rtol=0, atol=1e-6
    )


def test_effective_weight_available_on_fresh_modules():
    cases = (
        MacaqLinear(
            bits=4, group_size=32, in_features=64, out_features=4, bias=False, had_block=32
        ),
        NVFP4Linear(bits=4, in_features=64, out_features=4, bias=False),
        TetraLinear(bits=2, in_features=48, out_features=4, bias=False),
        LLVQLinear(bits=2, in_features=48, out_features=4, bias=False),
        SpQRLinear(bits=3, in_features=48, out_features=4, bias=False),
    )
    for module in cases:
        weight = module.effective_weight()
        assert weight.shape == (module.out_features, module.in_features)
        assert weight.dtype == torch.float32
        assert torch.isfinite(weight).all()


@pytest.mark.parametrize("device", _devices())
def test_spqr_effective_weight_matches_packed_decode(device):
    torch.manual_seed(7)
    linear = nn.Linear(32, 5, bias=True)
    with torch.no_grad():
        linear.weight[0, 3] = 5.0
    weight = linear.weight.detach().float()
    result = fit_spqr_weight(
        weight,
        hessian=None,
        outlier_relative_threshold=0.2,
        simplified_outliers=True,
    )
    module = SpQRLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=True,
        row_group_size=result.row_group_size,
        layout_version=result.layout_version,
        dtype=torch.float32,
    ).to(device)
    module.pack(linear=linear, spqr_result=result)

    effective = _assert_no_new_persistent_weight(module, lambda: module.effective_weight())
    assert effective.shape == (result.out_features, result.in_features)
    assert effective.dtype == torch.float32
    assert effective.device == module.spqr_qweight.device
    torch.testing.assert_close(
        effective, result.quantized_weight.to(device), rtol=1e-6, atol=1e-6
    )

    effective64 = module.effective_weight(dtype=torch.float64)
    assert effective64.dtype == torch.float64
    torch.testing.assert_close(
        effective64, effective.to(torch.float64), rtol=0, atol=1e-6
    )

    x = torch.randn(4, linear.in_features, generator=torch.Generator()).to(device)
    reference = x.float() @ effective.float().T + module.bias.float()
    torch.testing.assert_close(module(x), reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_nvfp4_effective_weight_decodes_model_frame(device):
    torch.manual_seed(0)
    module = NVFP4Linear(
        bits=4, in_features=64, out_features=8, bias=True, dtype=torch.float32
    )
    module.weight.copy_(
        torch.randint(0, 256, module.weight.shape, generator=torch.Generator(), dtype=torch.int64)
        .to(torch.uint8)
    )
    module.weight_scale.copy_(
        torch.randint(
            1, 127, module.weight_scale.shape, generator=torch.Generator(), dtype=torch.int64
        ).to(torch.uint8)
    )
    module.weight_scale_2.fill_(0.75)
    module.bias.copy_(torch.randn(8, generator=torch.Generator()))
    module = module.to(device)

    expected = _nvfp4_oracle(module, dtype=torch.float64)
    effective = _assert_no_new_persistent_weight(
        module, lambda: module.effective_weight(dtype=torch.float64)
    )
    assert effective.shape == (module.out_features, module.in_features)
    assert effective.dtype == torch.float64
    assert effective.device == module.weight.device
    torch.testing.assert_close(effective, expected, rtol=0, atol=1e-12)

    default_weight = module.effective_weight()
    assert default_weight.dtype == torch.float32
    torch.testing.assert_close(default_weight, expected.to(torch.float32), rtol=0, atol=1e-6)

    x = torch.randn(4, module.in_features, generator=torch.Generator()).to(device)
    reference = x @ expected.to(torch.float32).T + module.bias.to(torch.float32)
    torch.testing.assert_close(module(x), reference, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("in_features", (120, 125))
@pytest.mark.parametrize("device", _devices())
def test_tetra_effective_weight_is_model_frame(in_features, device, monkeypatch):
    linear, result = _tetra_quantized(in_features=in_features)
    module = _build_tetra(linear, result, TetraLinear, BACKEND.TETRA_TORCH).to(device)
    monkeypatch.setattr(module, "DECODE_TILE_VALUES", 3 * in_features)

    effective = _assert_no_new_persistent_weight(
        module, lambda: module.effective_weight()
    )
    assert effective.shape == (linear.out_features, linear.in_features)
    assert effective.dtype == torch.float32
    assert effective.device == module.codes.device
    torch.testing.assert_close(
        effective, result.quantized_weight.to(device), rtol=2e-3, atol=2e-3
    )

    effective64 = module.dequantize_weight(dtype=torch.float64)
    assert effective64.dtype == torch.float64
    torch.testing.assert_close(effective64, effective.to(torch.float64), rtol=0, atol=1e-5)

    x = torch.randn(5, linear.in_features, generator=torch.Generator()).to(device)
    reference = x.float() @ effective.float().T + module.bias.float()
    torch.testing.assert_close(module(x), reference, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("in_features", (48, 50))
@pytest.mark.parametrize("device", _devices())
def test_llvq_effective_weight_includes_folded_column_scaling(in_features, device):
    linear, result = _llvq_quantized(in_features=in_features)
    # The fixture must actually exercise a non-unit folded column scale.
    assert bool((result.rotation_signs.abs() < 0.5).any())
    module = _build_tetra(linear, result, LLVQLinear, BACKEND.LLVQ_TORCH).to(device)

    effective = _assert_no_new_persistent_weight(
        module, lambda: module.effective_weight()
    )
    assert effective.shape == (linear.out_features, linear.in_features)
    assert effective.dtype == torch.float32
    assert effective.device == module.codes.device
    torch.testing.assert_close(
        effective, result.quantized_weight.to(device), rtol=2e-3, atol=2e-3
    )

    x = torch.randn(5, linear.in_features, generator=torch.Generator()).to(device)
    reference = x.float() @ effective.float().T + module.bias.float()
    torch.testing.assert_close(module(x), reference, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", _devices())
def test_nvfp4_effective_weight_rounds_after_scaling_the_codes(device):
    module = NVFP4Linear(bits=4, in_features=32, out_features=1, bias=False).to(device)
    module.weight.fill_(0x01)  # One half and one zero in each byte.
    module.weight_scale.copy_(torch.tensor([[64, 0]], device=device))
    module.weight_scale_2.fill_(2.0**127)
    # Code 64 is 2.0. Code 0 is clamped to the smallest positive E4M3 scale.
    expected = torch.tensor(
        [[2.0**127, 0.0] * 8 + [2.0**117, 0.0] * 8], device=device, dtype=torch.float32
    )
    torch.testing.assert_close(module.effective_weight(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("linear_cls", (TetraLinear, LLVQLinear))
def test_lattice_effective_weight_widens_before_inverse_rotation(device, linear_cls):
    module = linear_cls(bits=2, in_features=12, out_features=1, bias=False).to(device)
    module.tail.fill_(2.0**127)
    # Each group of four is transformed by the normalized Hadamard. Its
    # DC coefficient is twice the input and the other coefficients are zero.
    expected = torch.tensor([[2.0**128, 0.0, 0.0, 0.0] * 3], device=device, dtype=torch.float64)
    torch.testing.assert_close(module.effective_weight(dtype=torch.float64), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", _devices())
def test_llvq_effective_weight_widens_before_scaling_the_lattice_point(device):
    module = LLVQLinear(bits=2, in_features=24, out_features=1, bias=False).to(device)
    module.row_scales.fill_(2.0**127)
    module.gain_centroids.fill_(4.0)
    module.rotation_signs.fill_(0.5)
    # The first four coordinates of shell word zero occupy the first half
    # of the first eight-wide Hadamard block. The remaining blocks are zero.
    point_wht = torch.tensor(
        [[-24, -8, -8, -8, -24, -8, -8, -8] + [0] * 16],
        device=device,
        dtype=torch.float64,
    )
    expected = point_wht * (2.0**128 / (8 * 192) ** 0.5)
    torch.testing.assert_close(module.effective_weight(dtype=torch.float64), expected, rtol=1e-14, atol=0)
    torch.testing.assert_close(module.effective_weight(), expected.float(), rtol=0, atol=0)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype, pre_scale, expected",
    [
        (torch.bfloat16, 5.8557281494140625, 1.0390625),
        (torch.float16, 5.670665264129639, 1.0029296875),
    ],
)
def test_macaq_effective_weight_rounds_directly_to_half(device, dtype, pre_scale, expected):
    module = MacaqLinear(
        bits=4, group_size=32, in_features=32, out_features=1, bias=False,
        rotation="hadamard", had_block=32, pre_mode="balance", dtype=torch.float32,
    ).to(device)
    module.W_packed.zero_()
    module.W_packed[0, 0] = 2  # The first code is 1.0.
    module.W_scales.fill_(127)
    module.pre_scale.fill_(pre_scale)
    # The wide coefficient is just above a half-precision midpoint, but
    # conversion through FP32 lands on the midpoint and rounds down.
    decoded = module.effective_weight(dtype=dtype)
    torch.testing.assert_close(decoded, torch.full_like(decoded, expected), rtol=0, atol=0)


@pytest.mark.parametrize("device", _devices())
def test_tetra_effective_weight_rounds_directly_to_bfloat16(device):
    module = TetraLinear(bits=2, in_features=3, out_features=1, bias=False).to(device)
    module.tail.copy_(torch.tensor([[1 + 2**-8, 2**-13, 0]], device=device))
    # Sine of a small rotation whose cosine rounds to 1 in FP32.
    module.rotation_small[0, 1] = -2**-12
    module.rotation_small[1, 0] = 2**-12
    decoded = module.effective_weight(dtype=torch.bfloat16)
    assert decoded[0, 0].item() == 1.0 + 2**-7
