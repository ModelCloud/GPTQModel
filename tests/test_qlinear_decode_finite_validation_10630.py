# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Loaded-state validation must reject finite metadata that decodes non-finite.

Each format has a valid neighbor whose decode stays finite and a corrupted
state whose metadata is finite but whose decoded weights are not.
"""

from __future__ import annotations

import struct

import pytest
import torch
from torch import nn

from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.nn_modules.qlinear.fitq import FITQLinear
from gptqmodel.nn_modules.qlinear.ftq import FTQLinear, FTQModelLinear
from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.nn_modules.qlinear.nvfp4 import NVFP4Linear
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.nn_modules.qlinear.twla import TwlaTorchLinear
from gptqmodel.quantization.cptc import gaussian_table


_FP32_MAX = torch.finfo(torch.float32).max


def _clone_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}


def _f32_bits(value: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def _variable_ftq_layer(rates=(24, 40), scales=None) -> FTQLinear:
    records = []
    offset = 0
    for rate in rates:
        records.append(list(struct.pack("<QfH2x", offset, 0.0, rate)))
        offset += 4 * rate
    payload = torch.arange(offset, dtype=torch.uint8)
    return FTQLinear(
        shape=(32, 16),
        rate_q3=32,
        payload=payload,
        scales=torch.ones(32, dtype=torch.float32) if scales is None else scales,
        lut_kind=2,
        fine_delta=0.0,
        flags=4,
        row_meta=torch.tensor(records, dtype=torch.uint8),
    )


def _macaq_overflow():
    source = MacaqLinear(
        bits=4, group_size=32, in_features=64, out_features=32, bias=True,
        register_buffers=True, rotation="hadamard", pre_mode="balance",
        dtype=torch.bfloat16,
    )
    state = _clone_state(source)
    state["W_packed"].fill_(0x77)
    state["W_scales"].fill_(254)
    target = MacaqLinear(
        bits=4, group_size=32, in_features=64, out_features=32, bias=True,
        register_buffers=True, rotation="hadamard", pre_mode="balance",
        dtype=torch.bfloat16,
    )
    return target, state, "decod"


def _nvfp4_overflow():
    source = NVFP4Linear(bits=4, in_features=32, out_features=2)
    state = _clone_state(source)
    state["weight"].fill_(0x77)
    state["weight_scale"].fill_(126)
    state["weight_scale_2"].fill_(1e38)
    target = NVFP4Linear(bits=4, in_features=32, out_features=2)
    return target, state, "decod"


def _fitq_overflow():
    source = FITQLinear(bits=3, in_features=16, out_features=16)
    state = _clone_state(source)
    state["fitq_streams"].fill_(-1)
    state["fitq_s_row"].view(torch.float16).fill_(65504)
    state["fitq_meta"][3] = _f32_bits(1e38)
    target = FITQLinear(bits=3, in_features=16, out_features=16)
    return target, state, "decod"


def _ftq_fixed_overflow():
    source = FTQModelLinear(4, 32, 4, bias=False, register_buffers=False)
    linear = nn.Linear(32, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(4, 32) * 0.1)
    source.pack_original(linear)
    state = _clone_state(source)
    state["ftq_scales"].view(torch.float32).fill_(_FP32_MAX)
    target = FTQModelLinear(4, 32, 4, bias=False, register_buffers=True)
    return target, state, "FP32"


def _ftq_variable_overflow():
    target = _variable_ftq_layer()
    source = _variable_ftq_layer()
    state = _clone_state(source)
    state["_scales_wire"].view(torch.float32).fill_(_FP32_MAX)
    return target, state, "FP32"


def _tetra_overflow():
    source = TetraLinear(bits=2, in_features=48, out_features=4, dtype=torch.float32)
    state = _clone_state(source)
    state["codes"].fill_(1)
    state["row_scales"].fill_(_FP32_MAX)
    state["gain_centroids"].fill_(_FP32_MAX)
    target = TetraLinear(bits=2, in_features=48, out_features=4, dtype=torch.float32)
    return target, state, "non-finite"


def _llvq_overflow():
    source = LLVQLinear(bits=2, in_features=48, out_features=4, dtype=torch.float32)
    state = _clone_state(source)
    state["shell_codes"].fill_(1)
    state["row_scales"].fill_(_FP32_MAX)
    state["gain_centroids"].fill_(_FP32_MAX)
    target = LLVQLinear(bits=2, in_features=48, out_features=4, dtype=torch.float32)
    return target, state, "non-finite"


def _cptc_overflow():
    source = CPTCLinear(4, 16, 4)
    source.cptc_table.copy_(gaussian_table(source.spec, "cpu"))
    source.cptc_coeffs.copy_(torch.tensor(source.spec.coefficients(), dtype=torch.int32))
    state = _clone_state(source)
    state["cptc_scale_bits"].view(torch.float32).fill_(_FP32_MAX)
    target = CPTCLinear(4, 16, 4)
    target.cptc_table.copy_(gaussian_table(target.spec, "cpu"))
    target.cptc_coeffs.copy_(torch.tensor(target.spec.coefficients(), dtype=torch.int32))
    return target, state, r"decoded|FP32|range"


def _twla_overflow():
    source = _twla_module()
    state = _clone_state(source)
    state["twla_l"].fill_(1e20)
    state["twla_r"].fill_(1e20)
    target = _twla_module()
    return target, state, r"orthogonal|rotation"


def _twla_module() -> nn.Module:
    module = TwlaTorchLinear(
        bits=2, in_features=32, out_features=4, bias=False, group_size=32,
        sym=False, desc_act=False, dtype=torch.float16, bias_dtype=torch.float16,
        register_buffers=False,
    )
    module._allocate_buffers(bias=False)
    module.twla_enabled.fill_(1)
    return module


_CASES = {
    "macaq": _macaq_overflow,
    "nvfp4": _nvfp4_overflow,
    "fitq": _fitq_overflow,
    "ftq-fixed": _ftq_fixed_overflow,
    "ftq-variable": _ftq_variable_overflow,
    "tetra": _tetra_overflow,
    "llvq": _llvq_overflow,
    "cptc": _cptc_overflow,
    "twla": _twla_overflow,
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_loaded_state_rejects_finite_metadata_decoding_to_nonfinite(case):
    target, state, match = _CASES[case]()
    with pytest.raises((ValueError, RuntimeError), match=match):
        target.load_state_dict(state)
        target.post_init()


def test_valid_controls_keep_finite_loaded_state():
    # MACaQ: all-zero codes make the largest E8M0 scale decode to zero.
    macaq = MacaqLinear(
        bits=4, group_size=32, in_features=64, out_features=32, bias=False,
        register_buffers=True, rotation="hadamard", pre_mode="balance",
        dtype=torch.bfloat16,
    )
    macaq.W_packed.zero_()
    macaq.W_scales.fill_(254)
    macaq.post_init()
    assert torch.isfinite(macaq.dequantize()).all()

    # NVFP4: a finite effective block scale with zero codes stays zero.
    nvfp4 = NVFP4Linear(bits=4, in_features=32, out_features=2)
    nvfp4.weight.zero_()
    nvfp4.weight_scale.fill_(126)
    nvfp4.weight_scale_2.fill_(5e35)
    nvfp4.post_init()
    assert torch.isfinite(nvfp4._decode_tile(0, 2, torch.float32)).all()

    # FITQ: valid metadata and zero streams decode to zero.
    fitq = FITQLinear(bits=3, in_features=16, out_features=16)
    fitq.post_init()
    assert torch.isfinite(fitq.dequantize_weight()).all()

    # SINQ: a normal affine layer fits FP16.
    sinq = SinqLinear(
        bits=4, group_size=32, desc_act=False, sym=False,
        in_features=64, out_features=16, bias=False, dtype=torch.float16,
        register_buffers=True,
    )
    sinq.scales.fill_(0.5)
    sinq.qzeros.zero_()
    sinq.qweight.fill_(0x11111111)
    sinq.sinq_scale.fill_(1)
    sinq.post_init()
    assert torch.isfinite(sinq(torch.ones(1, 64, dtype=torch.float16))).all()


def test_sinq_reported_metadata_decodes_finite_weights_with_wide_fallback():
    """The SINQ row decodes finite weights; its FP16 output is genuinely out of range."""

    module = SinqLinear(
        bits=4, group_size=32, desc_act=False, sym=False,
        in_features=64, out_features=16, bias=False, dtype=torch.float16,
        register_buffers=True,
    )
    module.qweight.fill_(0x11111111)
    module.scales.fill_(65504)
    module.qzeros.zero_()
    module.sinq_scale.fill_(1)
    module.post_init()
    decoded = module.dequantize_weight(dtype=torch.float32)
    assert torch.isfinite(decoded).all()
    assert decoded.abs().max() == 65504
    assert not module._decoded_weight_fits(torch.float16)


@pytest.mark.parametrize("value", (0.0, -1.0))
def test_macaq_pre_scale_must_be_strictly_positive(value):
    module = MacaqLinear(
        bits=4, group_size=32, in_features=64, out_features=32, bias=False,
        register_buffers=True, rotation="hadamard", pre_mode="balance",
        dtype=torch.float32,
    )
    module.pre_scale.fill_(value)
    with pytest.raises(ValueError, match="pre_scale"):
        module.post_init()


def test_macaq_rotation_factor_must_be_orthogonal():
    module = MacaqLinear(
        bits=4,
        group_size=32,
        in_features=64,
        out_features=32,
        bias=False,
        register_buffers=False,
        rotation="hadamard",
        pre_mode="balance",
        dtype=torch.float32,
    )
    module._allocate_buffers(bias=False)
    module.BH.fill_(2.0)
    with pytest.raises(ValueError, match="BH"):
        module.post_init()


def test_nvfp4_rejects_non_finite_bias():
    module = NVFP4Linear(bits=4, in_features=32, out_features=2, bias=True)
    module.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="bias"):
        module.post_init()


@pytest.mark.parametrize("buffer_name", ("fitq_sign_in", "fitq_sign_out"))
def test_fitq_rejects_nonzero_sign_padding_bits(buffer_name):
    module = FITQLinear(bits=3, in_features=16, out_features=16)
    getattr(module, buffer_name)[0] = -65536  # bits 16..31 set
    with pytest.raises(ValueError, match="padding|pad"):
        module.post_init()


@pytest.mark.parametrize("row_scale", (0.0, 1e-6))
def test_fitq_rejects_unit_overflow_hidden_by_row_scale(row_scale):
    module = FITQLinear(bits=3, in_features=16, out_features=16)
    module.fitq_streams.zero_()
    module.fitq_s_row.view(torch.float16).fill_(row_scale)
    module.fitq_meta[3] = _f32_bits(1e38)
    with pytest.raises(ValueError, match="non-finite"):
        module.post_init()


def test_cptc_rejects_non_finite_bias():
    module = CPTCLinear(4, 16, 4, bias=True)
    module.cptc_table.copy_(gaussian_table(module.spec, "cpu"))
    module.cptc_coeffs.copy_(torch.tensor(module.spec.coefficients(), dtype=torch.int32))
    module.bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="bias"):
        module.post_init()


@pytest.mark.parametrize("value", (float("nan"), float("inf"), -1.0, 0.0))
def test_sinq_rejects_non_positive_scales(value):
    module = SinqLinear(
        bits=4, group_size=32, desc_act=False, sym=False,
        in_features=64, out_features=16, bias=False, dtype=torch.float16,
        register_buffers=True,
    )
    module.scales.fill_(value)
    with pytest.raises(ValueError, match="scales"):
        module.post_init()


def test_twla_rejects_scaled_finite_rotation_factor():
    module = _twla_module()
    module.twla_l.copy_(torch.eye(module.twla_l.shape[0]) * 1.01)
    with pytest.raises(ValueError, match="orthogonal"):
        module.post_init()


@pytest.mark.parametrize("variable", [False, True])
def test_ftq_validates_incoming_builtin_lut(variable):
    target = _variable_ftq_layer() if variable else FTQLinear(
        shape=(16, 16), rate_q3=40, payload=torch.zeros(160, dtype=torch.uint8),
        scales=torch.ones(16), lut_kind=2, fine_delta=0.0,
    )
    state = _clone_state(target)
    state["_lut_wire"].view(torch.float16).fill_(float("nan"))
    with pytest.raises(RuntimeError, match="codebook"):
        target.load_state_dict(state)
    assert torch.isfinite(target.lut).all()


def test_ftq_fixed_zero_scale_cannot_hide_fine_overflow():
    with pytest.raises(ValueError, match="FP32"):
        FTQLinear(
            shape=(16, 16), rate_q3=40, payload=torch.zeros(160, dtype=torch.uint8),
            scales=torch.zeros(16), lut_kind=2, fine_delta=_FP32_MAX,
        )


def test_ftq_variable_zero_scale_cannot_hide_fine_overflow():
    target = _variable_ftq_layer()
    state = _clone_state(target)
    state["row_meta"][1, 8:12] = torch.tensor(list(struct.pack("<f", _FP32_MAX)))
    state["_scales_wire"].zero_()
    state["payload"].zero_()
    with pytest.raises(RuntimeError, match="FP32"):
        target.load_state_dict(state)


def test_ftq_rejects_bias_overflow_on_copy():
    target = FTQLinear(
        shape=(16, 16), rate_q3=40, payload=torch.zeros(160, dtype=torch.uint8),
        scales=torch.ones(16), lut_kind=2, fine_delta=0.0, bias=torch.zeros(16, dtype=torch.float16),
    )
    state = _clone_state(target)
    state["bias"] = torch.full((16,), 65536.0)
    with pytest.raises(RuntimeError, match="bias"):
        target.load_state_dict(state)
    target.load_state_dict(state, assign=True)
    torch.testing.assert_close(target.bias, state["bias"])


def test_cptc_unused_table_entry_does_not_overflow():
    target, state, _ = _cptc_overflow()
    # Zero trellis states select entry zero. Only the unused entry exceeds one.
    state["cptc_table"].zero_()
    state["cptc_table"][1] = 64
    target.load_state_dict(state)
    target.post_init()
    torch.testing.assert_close(target(torch.ones(1, 16)), torch.zeros(1, 4))


def test_ftq_model_rejects_bias_overflow_on_copy():
    target = FTQModelLinear(4, 32, 4, bias=True, register_buffers=True)
    state = _clone_state(target)
    state["bias"] = torch.full((4,), 1e40, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="bias"):
        target.load_state_dict(state)
    assert torch.isfinite(target.bias).all()
