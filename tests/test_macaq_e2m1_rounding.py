# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MACaQ E2M1 midpoint rounding and OCP MXFP4 RNE conformance.

The MACaQ reference implementation rounds weight ties down (``>``) and
activation ties up (``>=``).  OCP MXFP4 specifies round-to-nearest-even (RNE)
at exact midpoints, which is also the behavior of ``nvfp4.round_e2m1`` in this
repository.  ``rounding="reference"`` keeps the upstream bit-exact behavior;
``rounding="rne"`` selects the OCP rule for weights, exponent screening, and
W4A4 activations on every runtime path.
"""

from __future__ import annotations

import copy

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear, MacaqTritonLinear
from gptqmodel.quantization import FORMAT, MacaqConfig, QuantizeConfig, macaq, nvfp4
from gptqmodel.quantization.module_config import resolve_module_constructor_config
from gptqmodel.utils import macaq_triton
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.macaq_triton import triton_mxfp4_available


BLOCK = 32
MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# E2M1 magnitudes and the OCP RNE result at each exact midpoint.
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
RNE_MAGNITUDES = (0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0)
# Existing MACaQ reference behavior: weights round every tie down, activations
# round every tie up.
REFERENCE_WEIGHT_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
REFERENCE_ACTIVATION_MAGNITUDES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
RNE_CODES = (0, 2, 2, 4, 4, 6, 6)


def _midpoint_block(device: str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """One 32-value block whose scale is exactly 1.0 (amax = 4.0)."""

    row = torch.zeros(BLOCK, dtype=dtype, device=device)
    row[: len(MIDPOINTS)] = torch.tensor(MIDPOINTS, dtype=dtype, device=device)
    row[len(MIDPOINTS)] = 4.0
    return row.unsqueeze(0)


def _decode_signed_index(signed_index: torch.Tensor, scale_element: torch.Tensor) -> torch.Tensor:
    return macaq.E2M1_VALUES.to(signed_index.device)[signed_index] * scale_element


def test_reference_tie_modes_are_not_rne_on_midpoints():
    """Control: the legacy modes stay bit-exact to the MACaQ reference."""

    midpoints = torch.tensor(MIDPOINTS, dtype=torch.float32)
    low = macaq._e2m1_code_from_scaled(midpoints, tie_high=False)
    high = macaq._e2m1_code_from_scaled(midpoints, tie_high=True)
    low_values = torch.tensor(E2M1_MAGNITUDES)[low.long()]
    high_values = torch.tensor(E2M1_MAGNITUDES)[high.long()]
    assert tuple(low_values.tolist()) == REFERENCE_WEIGHT_MAGNITUDES
    assert tuple(high_values.tolist()) == REFERENCE_ACTIVATION_MAGNITUDES
    assert tuple(low_values.tolist()) != RNE_MAGNITUDES
    assert tuple(high_values.tolist()) != RNE_MAGNITUDES


def test_rne_midpoint_codes_match_nvfp4_oracle():
    midpoints = torch.tensor(MIDPOINTS, dtype=torch.float32)
    codes = macaq._e2m1_code_from_scaled(midpoints, rounding="rne")
    assert tuple(codes.tolist()) == RNE_CODES

    values = torch.tensor(E2M1_MAGNITUDES)[codes.long()]
    assert tuple(values.tolist()) == RNE_MAGNITUDES
    assert torch.equal(values, nvfp4.round_e2m1(midpoints))


def test_mxfp4_rtn_signed_index_rne_weights_and_activations():
    row = _midpoint_block()
    signed, log2_scale, scale_element = macaq.mxfp4_rtn_signed_index(
        row, BLOCK, rounding="rne"
    )
    assert float(log2_scale[0, 0].item()) == 0.0
    assert bool((scale_element == 1.0).all())
    decoded = _decode_signed_index(signed, scale_element)
    expected = torch.tensor(
        RNE_MAGNITUDES + (4.0,), dtype=torch.float32
    )
    assert torch.equal(decoded[0, : len(MIDPOINTS) + 1], expected)

    # Negative midpoints mirror the positive RNE magnitudes.
    negative = -row
    signed_neg, _, scale_neg = macaq.mxfp4_rtn_signed_index(
        negative, BLOCK, rounding="rne"
    )
    decoded_neg = _decode_signed_index(signed_neg, scale_neg)
    assert torch.equal(decoded_neg[0, : len(MIDPOINTS) + 1], -expected)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator"),
        ),
    ],
)
def test_rne_weight_scale_distinguishes_a_power_of_two_from_its_predecessor(device):
    weight = torch.zeros((2, BLOCK), device=device)
    power = torch.tensor(8.0, device=device)
    weight[:, 0] = power
    weight[0, 0] = torch.nextafter(power, torch.zeros_like(power))
    weight[:, 1] = 3.5

    result = macaq.macaq_quantize_weight(
        weight, torch.eye(BLOCK, device=device), BLOCK,
        rotation="none", pre_mode="none", do_flip=False, exp_screen=False, rounding="rne",
    )

    # Below 8 the scale is 1 and 3.5 ties to 4. At 8 the scale
    # doubles and 3.5 / 2 ties to 2.
    assert result.W_scales.view(torch.uint8).flatten().tolist() == [127, 128]
    assert result.W_packed[:, 0].tolist() == [0x67, 0x46]


def test_macaq_quantize_activations_rne_and_reference():
    row = _midpoint_block()
    rne = macaq.macaq_quantize_activations(row, rounding="rne")
    expected_rne = torch.tensor(RNE_MAGNITUDES + (4.0,), dtype=torch.float32)
    assert torch.equal(rne[0, : len(MIDPOINTS) + 1], expected_rne)

    reference = macaq.macaq_quantize_activations(row)
    expected_reference = torch.tensor(
        REFERENCE_ACTIVATION_MAGNITUDES + (4.0,), dtype=torch.float32
    )
    assert torch.equal(reference[0, : len(MIDPOINTS) + 1], expected_reference)
    assert not torch.equal(rne, reference)


def test_screen_block_exponents_propagates_rounding():
    row = _midpoint_block()
    hdiag = torch.ones(BLOCK)
    screen_signed, screen_log2, screen_scale = macaq.screen_block_exponents(
        row, hdiag, BLOCK, offsets=(0,), rounding="rne"
    )
    rtn_signed, rtn_log2, rtn_scale = macaq.mxfp4_rtn_signed_index(
        row, BLOCK, 0, rounding="rne"
    )
    assert torch.equal(screen_signed, rtn_signed)
    assert torch.equal(screen_log2, rtn_log2)
    assert torch.equal(screen_scale, rtn_scale)


@pytest.mark.parametrize("rounding", ["rne", "reference"])
def test_macaq_quantize_weight_rounding(rounding):
    row = _midpoint_block()
    result = macaq.macaq_quantize_weight(
        row,
        torch.eye(BLOCK),
        BLOCK,
        rotation="none",
        pre_mode="none",
        do_flip=False,
        exp_screen=False,
        exp_offsets=(0,),
        rounding=rounding,
    )
    decoded = macaq.dequantize_mxfp4(result.W_packed, result.W_scales, BLOCK)
    expected_magnitudes = (
        RNE_MAGNITUDES if rounding == "rne" else REFERENCE_WEIGHT_MAGNITUDES
    )
    expected = torch.tensor(expected_magnitudes + (4.0,), dtype=torch.float32)
    assert torch.equal(decoded[0, : len(MIDPOINTS) + 1], expected)


def test_macaq_config_rounding_roundtrip_and_dynamic_override():
    assert MacaqConfig(offload=OffloadConfig(enabled=False)).rounding == "reference"
    assert MacaqConfig(rounding=None, offload=OffloadConfig(enabled=False)).rounding == "reference"
    config = MacaqConfig(rounding=" RNE ", offload=OffloadConfig(enabled=False))
    assert config.rounding == "rne"
    payload = config.to_dict()
    assert payload["rounding"] == "rne"
    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, MacaqConfig)
    assert restored.rounding == "rne"
    assert config.quant_linear_init_kwargs()["rounding"] == "rne"

    dynamic = MacaqConfig(
        dynamic={"mlp": {"rounding": "rne"}}, offload=OffloadConfig(enabled=False)
    )
    assert dynamic.dynamic_get("mlp")["rounding"] == "rne"
    module_config = resolve_module_constructor_config(
        bits=4,
        group_size=BLOCK,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        format=FORMAT.MXFP4_MACAQ,
        init_kwargs=MacaqConfig(offload=OffloadConfig(enabled=False)).quant_linear_init_kwargs(),
        overrides=dynamic.resolve_module_config("mlp").overrides,
    )
    assert module_config.options_dict()["rounding"] == "rne"
    with pytest.raises(ValueError, match="rounding"):
        MacaqConfig(rounding="ties-to-away", offload=OffloadConfig(enabled=False))


def test_macaq_linear_rounding_runtime_and_checkpoint_config():
    from gptqmodel.looper.checkpoint_modules import (
        packed_module_config,
        restore_packed_module,
    )

    config = MacaqConfig(
        bits=4,
        group_size=BLOCK,
        rotation="none",
        pre_mode="none",
        rounding="rne",
        offload=OffloadConfig(enabled=False),
    )
    module = MacaqLinear(
        bits=4,
        group_size=BLOCK,
        in_features=BLOCK,
        out_features=1,
        bias=False,
        rotation="none",
        pre_mode="none",
        activation_precision="w4a4",
        rounding="rne",
        dtype=torch.bfloat16,
    )
    assert module.rounding == "rne"
    module_config = packed_module_config(module, config, module_name="layer")
    assert module_config["options"]["rounding"] == "rne"

    restored = restore_packed_module(
        module_config, name="layer", config=config, kernel=MacaqLinear, lm_head_name="lm_head"
    )
    assert restored.rounding == "rne"

    legacy = copy.deepcopy(module_config)
    legacy["options"].pop("rounding")
    legacy_config = MacaqConfig(
        bits=4,
        group_size=BLOCK,
        rotation="none",
        pre_mode="none",
        offload=OffloadConfig(enabled=False),
    )
    legacy_restored = restore_packed_module(
        legacy, name="layer", config=legacy_config, kernel=MacaqLinear, lm_head_name="lm_head"
    )
    assert legacy_restored.rounding == "reference"

    with pytest.raises(ValueError, match="rounding"):
        MacaqLinear(
            bits=4,
            group_size=BLOCK,
            in_features=BLOCK,
            out_features=1,
            rotation="none",
            pre_mode="none",
            rounding="ties-to-away",
        )


def test_macaq_linear_w4a4_torch_forward_uses_rne_activations():
    row = _midpoint_block()
    result = macaq.macaq_quantize_weight(
        row,
        torch.eye(BLOCK),
        BLOCK,
        rotation="none",
        pre_mode="none",
        do_flip=False,
        exp_screen=False,
        exp_offsets=(0,),
        rounding="rne",
    )

    def make_module(rounding):
        module = MacaqLinear(
            bits=4,
            group_size=BLOCK,
            in_features=BLOCK,
            out_features=1,
            bias=False,
            rotation="none",
            pre_mode="none",
            activation_precision="w4a4",
            rounding=rounding,
            dtype=torch.bfloat16,
        )
        module.load_quant_result(result)
        return module

    x = _midpoint_block(dtype=torch.bfloat16)
    weight = macaq.dequantize_mxfp4(
        result.W_packed, result.W_scales, BLOCK, dtype=torch.bfloat16
    )
    activation = macaq.macaq_quantize_activations(x, rounding="rne").to(torch.bfloat16)
    expected = (activation.float() @ weight.float().T).to(torch.bfloat16)

    actual = make_module("rne")(x)
    assert torch.equal(actual, expected)

    reference = make_module("reference")(x)
    assert not torch.equal(actual, reference)


def test_macaq_quantizer_passes_rounding_from_config():
    layer = torch.nn.Linear(BLOCK, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(_midpoint_block())
    config = MacaqConfig(
        rotation="none",
        pre_mode="none",
        do_flip=False,
        exp_screen=False,
        exp_offsets=(0,),
        rounding="rne",
        offload=OffloadConfig(enabled=False),
    )
    task = macaq.Macaq(layer, config)
    task.add_batch(torch.eye(BLOCK))
    result, _, _ = task.quantize()
    expected = macaq.macaq_quantize_weight(
        layer.weight.detach(),
        torch.eye(BLOCK),
        BLOCK,
        rotation="none",
        pre_mode="none",
        do_flip=False,
        exp_screen=False,
        exp_offsets=(0,),
        rounding="rne",
    )
    assert torch.equal(result.W_packed, expected.W_packed)
    assert torch.equal(result.W_scales.view(torch.uint8), expected.W_scales.view(torch.uint8))


def test_macaq_processor_replay_uses_configured_rounding():
    from gptqmodel.looper.macaq_processor import MacaqProcessor
    from gptqmodel.looper.named_module import NamedModule

    wrapped = NamedModule(
        torch.nn.Linear(BLOCK, 1, bias=False),
        name="proj",
        full_name="model.proj",
        layer_index=0,
    )
    with torch.no_grad():
        wrapped.module.weight.copy_(_midpoint_block())
    config = MacaqConfig(
        rotation="none",
        pre_mode="none",
        activation_precision="w4a4",
        do_flip=False,
        exp_screen=False,
        exp_offsets=(0,),
        rounding="rne",
        offload=OffloadConfig(enabled=False),
    )
    processor = MacaqProcessor(
        tokenizer=None, qcfg=config, calibration=None, backend=BACKEND.MACAQ_TORCH,
    )
    processor.preprocess(wrapped)
    processor.tasks[wrapped.name].add_batch(torch.eye(BLOCK))
    processor.process(wrapped)
    replay = wrapped.module._macaq_replay
    assert replay.rounding == "rne"
    x = _midpoint_block(dtype=torch.bfloat16)
    weight = macaq.dequantize_mxfp4(
        replay.W_packed, replay.W_scales, BLOCK, dtype=torch.bfloat16
    )
    activation = macaq.macaq_quantize_activations(x, rounding="rne").to(torch.bfloat16)
    expected = (activation.float() @ weight.float().T).to(torch.bfloat16)
    assert torch.equal(replay(x), expected)


@pytest.mark.skipif(
    not triton_mxfp4_available(),
    reason="MACaQ Triton kernels require NVIDIA CUDA or ROCm gfx1201",
)
@pytest.mark.parametrize("rounding", ["rne", "reference"])
def test_triton_activation_quantizers_honor_rounding(monkeypatch, rounding):
    row = _midpoint_block(device="cuda")
    packed, scales = macaq_triton.quantize_mxfp4(row, rounding=rounding)
    decoded = macaq_triton.dequantize_mxfp4(packed, scales, BLOCK).to(torch.float32)
    expected = macaq.macaq_quantize_activations(row, rounding=rounding).to(torch.float32)
    assert torch.equal(decoded, expected)

    bh = torch.eye(BLOCK, device="cuda", dtype=torch.bfloat16)
    fused_packed, fused_scales = macaq_triton.rot_scale_quantize_mxfp4(
        row.to(torch.bfloat16), None, bh, rounding=rounding
    )
    fused_decoded = macaq_triton.dequantize_mxfp4(fused_packed, fused_scales, BLOCK).to(torch.float32)
    expected_fused = macaq.macaq_quantize_activations(
        row.to(torch.bfloat16), None, bh, rounding=rounding
    ).to(torch.float32)
    assert torch.equal(fused_decoded, expected_fused)

    # A partial final program must write the last group and leave its
    # neighbours finite when one element poisons the middle group.
    monkeypatch.setattr(macaq_triton.macaq_cuda, "supported", lambda *_: False)
    x = row.repeat(2, 17).bfloat16()
    x[0, BLOCK] = torch.nan
    x[1, BLOCK + 1] = torch.inf
    direct = macaq_triton.quantize_mxfp4(x, rounding=rounding)
    fused = macaq_triton.rot_scale_quantize_mxfp4(x, None, bh, rounding=rounding)
    for codes, exponents in (direct, fused):
        assert (exponents[:, 1] == 255).all()
        assert (exponents[:, 2:] != 255).all()
        assert torch.equal(codes[:, -BLOCK // 2:], packed.expand(2, -1))


@pytest.mark.skipif(
    not triton_mxfp4_available(),
    reason="MACaQ Triton kernels require NVIDIA CUDA or ROCm gfx1201",
)
@pytest.mark.parametrize("fused", [False, True])
def test_triton_rne_activation_packing_at_e8m0_floor(fused):
    row = torch.zeros((1, 2 * BLOCK), dtype=torch.bfloat16, device="cuda")
    # The first group needs the smallest E8M0 scale. The control group
    # has identical normalized values and a unit scale.
    values = torch.tensor([4.0, 3.5, 2.0 if fused else 0.75, -2.5])
    row[0, :4] = (values * 2.0**-127).to(row.device)
    row[0, BLOCK : BLOCK + 4] = values.to(row.device)
    if fused:
        identity = torch.eye(BLOCK, dtype=row.dtype, device=row.device)
        packed, scales = macaq_triton.rot_scale_quantize_mxfp4(row, bh=identity, rounding="rne")
    else:
        packed, scales = macaq_triton.quantize_mxfp4(row, rounding="rne")

    expected_group = [0x66, 0xC4 if fused else 0xC2] + [0] * (BLOCK // 2 - 2)
    assert scales.tolist() == [[0, 127]]
    assert packed.tolist() == [expected_group * 2]


@pytest.mark.skipif(
    not triton_mxfp4_available(),
    reason="MACaQ Triton kernels require NVIDIA CUDA or ROCm gfx1201",
)
@pytest.mark.parametrize("fused", [False, True])
def test_triton_reference_activation_packing_at_e8m0_floor(fused):
    row = torch.zeros((1, 2 * BLOCK), dtype=torch.bfloat16, device="cuda")
    # The first group needs the smallest E8M0 scale. The control group
    # has identical normalized values and a unit scale. The fused kernel's
    # identity matmul does not preserve a subnormal 0.75 input, so use 2.0
    # there and keep 0.75 on the direct quantizer path.
    values = torch.tensor([4.0, 3.5, 2.0 if fused else 0.75, -2.5])
    row[0, :4] = (values * 2.0**-127).to(row.device)
    row[0, BLOCK : BLOCK + 4] = values.to(row.device)
    identity = torch.eye(BLOCK, dtype=row.dtype, device=row.device) if fused else None
    if fused:
        packed, scales = macaq_triton.rot_scale_quantize_mxfp4(
            row, bh=identity, rounding="reference"
        )
    else:
        packed, scales = macaq_triton.quantize_mxfp4(row, rounding="reference")

    # Reference activation ties round up: 3.5 -> 4 and -2.5 -> -3.
    expected_group = [0x66, 0xD4 if fused else 0xD2] + [0] * (BLOCK // 2 - 2)
    assert scales.tolist() == [[0, 127]]
    assert packed.tolist() == [expected_group * 2]

    decoded = macaq_triton.dequantize_mxfp4(packed, scales, 2 * BLOCK).to(torch.float32)
    expected = macaq.macaq_quantize_activations(
        row,
        None,
        identity,
        rounding="reference",
    ).to(torch.float32)
    assert torch.equal(decoded, expected)


@pytest.mark.skipif(
    not triton_mxfp4_available(),
    reason="MACaQ Triton kernels require NVIDIA CUDA or ROCm gfx1201",
)
@pytest.mark.parametrize("rounding", ["rne", "reference"])
def test_triton_w4a4_linear_and_module_honor_rounding(rounding):
    row = _midpoint_block(device="cuda")
    weight = torch.ones(1, BLOCK, device="cuda", dtype=torch.float32)
    w_packed, w_scales = macaq_triton.quantize_mxfp4(weight, rounding=rounding)
    x = row.to(torch.bfloat16)
    actual = macaq_triton.mxfp4_w4a4_linear(
        x, w_packed, w_scales, rounding=rounding
    )
    decoded_weight = macaq.dequantize_mxfp4(w_packed, w_scales, BLOCK, dtype=torch.float32)
    activation = macaq.macaq_quantize_activations(x, rounding=rounding).to(torch.float32)
    expected = (activation @ decoded_weight.T).to(torch.bfloat16)
    assert torch.equal(actual, expected)

    result = macaq.macaq_quantize_weight(
        weight,
        torch.eye(BLOCK, device="cuda"),
        BLOCK,
        rotation="none",
        pre_mode="none",
        do_flip=False,
        exp_screen=False,
        exp_offsets=(0,),
        rounding=rounding,
    )
    triton_module = MacaqTritonLinear(
        bits=4,
        group_size=BLOCK,
        in_features=BLOCK,
        out_features=1,
        bias=False,
        rotation="none",
        pre_mode="none",
        activation_precision="w4a4",
        rounding=rounding,
        dtype=torch.bfloat16,
    ).to("cuda")
    triton_module.load_quant_result(result)
    torch_module = MacaqLinear(
        bits=4,
        group_size=BLOCK,
        in_features=BLOCK,
        out_features=1,
        bias=False,
        rotation="none",
        pre_mode="none",
        activation_precision="w4a4",
        rounding=rounding,
        dtype=torch.bfloat16,
        backend=BACKEND.MACAQ_TORCH,
    ).to("cuda")
    torch_module.load_quant_result(result)
    torch_out = torch_module(x)
    triton_out = triton_module(x)
    assert not triton_module._triton_disabled
    assert torch.equal(triton_out, torch_out)


@pytest.mark.parametrize("rounding", ["rne", "reference"])
def test_cuda_activation_pack_without_triton(monkeypatch, rounding):
    if not torch.cuda.is_available() or not macaq_triton.macaq_cuda.supported(torch.device("cuda"), torch.bfloat16):
        pytest.skip("Native MACaQ activation packing requires CUDA SM80+ and NVRTC")
    monkeypatch.setattr(macaq_triton, "TRITON_AVAILABLE", False)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(17, 97, device="cuda", dtype=torch.bfloat16)[:, 1:]
        x[0].zero_()
        identity = torch.eye(32, device=x.device, dtype=x.dtype)
        direct = macaq_triton.quantize_mxfp4(x, rounding=rounding)
        rotated = macaq_triton.rot_scale_quantize_mxfp4(x, None, identity, rounding=rounding)
        for actual, expected in zip(rotated, direct):
            assert torch.equal(actual, expected)
        decoded = macaq_triton.dequantize_mxfp4(*direct, x.shape[1])
        assert torch.equal(decoded, macaq.macaq_quantize_activations(x, rounding=rounding))


@pytest.mark.parametrize("rounding", ["reference", "rne"])
def test_cuda_rotated_fp32_prefill_at_16_mib(monkeypatch, rounding):
    if not torch.cuda.is_available() or not macaq_triton.macaq_cuda.supported(torch.device("cuda"), torch.bfloat16):
        pytest.skip("Native MACaQ rotation requires CUDA SM80+ and NVRTC")
    # Exercise dispatch with Triton available, including the largest CUDA prefill.
    monkeypatch.setattr(macaq_triton, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(macaq_triton, "_rot_scale_quant_kernel", None, raising=False)
    x = torch.randn(1024, 4096, device="cuda", dtype=torch.float32)
    identity = torch.eye(32, device=x.device)
    packed, scales = macaq_triton.rot_scale_quantize_mxfp4(x, bh=identity, rounding=rounding)
    actual = macaq_triton.dequantize_mxfp4(packed, scales, x.shape[1])
    expected = macaq.macaq_quantize_activations(x.bfloat16(), rounding=rounding)
    assert torch.equal(actual, expected)
