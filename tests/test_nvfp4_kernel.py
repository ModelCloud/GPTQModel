# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch-oracle tests for the NVFP4 packed kernel and code tables."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.nvfp4 import NVFP4Linear
from gptqmodel.quantization.nvfp4 import (
    NVFP4_BLOCK,
    decode_e4m3_codes,
    dequantize_nvfp4,
    e2m1_codes,
    e4m3_positive_values,
    encode_e4m3_codes,
    gptq_nvfp4_quantize,
    pack_e2m1_codes,
    round_e2m1,
    unpack_e2m1_codes,
)


def _quantized(rows: int = 32, columns: int = 64, seed: int = 0, selector: str = "schur_replay"):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, columns, generator=generator)
    hessian = torch.eye(columns) * 1.3
    result = gptq_nvfp4_quantize(weight, hessian, selector=selector)
    return weight, result


def _oracle(result, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Independent dense oracle: decode, multiply in FP32, add bias, cast once."""

    dense = dequantize_nvfp4(result.packed, result.scale_codes, result.global_scale)
    output = x.reshape(-1, dense.shape[1]).float() @ dense.t()
    if bias is not None:
        output = output + bias.float()
    return output.reshape(*x.shape[:-1], dense.shape[0]).to(x.dtype)


@pytest.mark.parametrize(
    ("value", "expected_code"),
    [
        (0.0, 0x0),
        (0.25, 0x0),
        (0.26, 0x1),
        (0.5, 0x1),
        (0.74, 0x1),
        (0.75, 0x2),
        (1.25, 0x2),
        (1.75, 0x4),
        (2.5, 0x4),
        (3.5, 0x6),
        (5.0, 0x6),
        (6.0, 0x7),
        (9.0, 0x7),
        (-0.5, 0x9),
        (-6.0, 0xF),
    ],
)
def test_e2m1_codes_pin_rounding_thresholds(value, expected_code):
    codes = e2m1_codes(torch.tensor([value], dtype=torch.float32))
    assert int(codes.item()) == expected_code
    # The code must decode back to the value ``round_e2m1`` selects.
    levels = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
    magnitude = levels[(int(codes.item()) & 0x07)]
    decoded = -magnitude if int(codes.item()) & 0x08 else magnitude
    assert float(decoded) == float(round_e2m1(torch.tensor([value]))[0])


def test_pack_unpack_roundtrip_is_exact():
    generator = torch.Generator().manual_seed(1)
    codes = torch.randint(0, 16, (7, 32), generator=generator, dtype=torch.uint8)
    packed = pack_e2m1_codes(codes)
    assert packed.shape == (7, 16)
    assert packed.dtype == torch.uint8
    assert torch.equal(unpack_e2m1_codes(packed), codes)
    # Low nibble first: column 0 in bits 0-3, column 1 in bits 4-7.
    assert int(packed[0, 0]) == int(codes[0, 0]) | (int(codes[0, 1]) << 4)


def test_e4m3_code_roundtrip_covers_the_126_point_grid():
    grid = e4m3_positive_values()
    global_scale = torch.tensor(0.25, dtype=torch.float32)
    effective = grid * global_scale
    codes = encode_e4m3_codes(effective, global_scale)
    assert codes.dtype == torch.uint8
    assert int(codes.min()) == 1 and int(codes.max()) == 126
    assert torch.allclose(decode_e4m3_codes(codes) * global_scale, effective, atol=0, rtol=0)


def test_decode_reproduces_the_solver_reconstruction():
    _, result = _quantized()
    decoded = dequantize_nvfp4(result.packed, result.scale_codes, result.global_scale)
    assert decoded.dtype == torch.float32
    assert torch.equal(decoded, result.weight)
    assert decoded.shape == (32, 64)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_kernel_forward_matches_dense_oracle(dtype):
    _, result = _quantized()
    module = NVFP4Linear(
        bits=4, in_features=64, out_features=32, bias=False, dtype=dtype
    )
    module.pack(nvfp4_result=result)
    x = torch.randn(5, 64, dtype=dtype)
    output = module(x)
    assert output.dtype == dtype
    assert output.shape == (5, 32)
    torch.testing.assert_close(output, _oracle(result, x), rtol=2e-3, atol=2e-3)


def test_forward_is_stable_and_keeps_packed_storage():
    _, result = _quantized()
    module = NVFP4Linear(bits=4, in_features=64, out_features=32, dtype=torch.bfloat16)
    module.pack(nvfp4_result=result)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    first = module(x)
    second = module(x)
    assert torch.equal(first, second)
    # Persistent state stays packed: no dense [out, in] tensor is retained.
    dense_shapes = {
        name: tuple(tensor.shape)
        for name, tensor in module.state_dict().items()
    }
    assert dense_shapes["weight"] == (32, 32)
    assert module.weight.dtype == torch.uint8
    assert module.weight_scale.dtype == torch.uint8
    assert tuple(module.weight_scale.shape) == (32, 64 // NVFP4_BLOCK)
    assert module.weight_scale_2.dtype == torch.float32
    assert not any(shape == (32, 64) for shape in dense_shapes.values())


def test_bias_is_added_once_after_the_fp32_reduction():
    _, result = _quantized()
    module = NVFP4Linear(bits=4, in_features=64, out_features=32, bias=True, dtype=torch.bfloat16)
    # An FP32 bias whose BF16 rounding would lose the exact cancellation value.
    bias = torch.full((32,), -65536.0, dtype=torch.float32)
    module.pack(linear=type("Source", (), {"bias": bias})(), nvfp4_result=result)
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    output = module(x)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, _oracle(result, x, bias), rtol=2e-3, atol=2e-3)
    assert module.bias.dtype == torch.float32
    assert torch.equal(module.bias, bias)


def test_state_dict_roundtrip_reproduces_the_forward():
    _, result = _quantized()
    source = NVFP4Linear(bits=4, in_features=64, out_features=32, dtype=torch.bfloat16)
    source.pack(nvfp4_result=result)
    x = torch.randn(6, 64, dtype=torch.bfloat16)
    expected = source(x)

    target = NVFP4Linear(bits=4, in_features=64, out_features=32, dtype=torch.bfloat16)
    target.load_state_dict(source.state_dict())
    target.post_init()
    assert torch.equal(target(x), expected)
    # The checkpoint payload is the ModelOpt layout, unchanged by the reload.
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.weight_scale, source.weight_scale)
    assert torch.equal(target.weight_scale_2, source.weight_scale_2)


def test_post_init_rejects_a_wrong_packed_shape():
    module = NVFP4Linear(bits=4, in_features=64, out_features=32, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        module.weight = torch.zeros((32, 16), dtype=torch.uint8)
        module.post_init()


def test_kernel_declares_the_nvfp4_contract():
    assert NVFP4Linear.QUANT_TYPE == "nvfp4"
    assert NVFP4Linear.SUPPORTS_BITS == [4]
    assert NVFP4Linear.SUPPORTS_IN_FEATURES_DIVISIBLE_BY == [NVFP4_BLOCK]
    assert NVFP4Linear.CHECKPOINT_REQUIRED_BUFFERS == (
        "weight",
        "weight_scale",
        "weight_scale_2",
    )
    with pytest.raises(ValueError):
        NVFP4Linear(bits=4, in_features=64, out_features=32, block_size=32)


def test_checkpoint_tensor_rules_match_the_packed_layout():
    from gptqmodel.nn_modules.qlinear._checkpoint_layout import nvfp4_tensor_rules

    rules = nvfp4_tensor_rules({"in_features": 64, "out_features": 32, "bias": True})
    assert set(rules) == {"weight", "weight_scale", "weight_scale_2", "bias"}
    assert rules["weight"].shape[0].accepts(32)
    assert rules["weight"].shape[1].accepts(32)
    assert rules["weight_scale"].shape[1].accepts(4)
    assert rules["weight_scale_2"].shape == ()
    assert rules["weight"].dtypes == frozenset({torch.uint8})
    assert rules["weight_scale_2"].dtypes == frozenset({torch.float32})
    with pytest.raises(ValueError):
        nvfp4_tensor_rules(
            {"in_features": 64, "out_features": 32, "options": {"block_size": 32}}
        )
