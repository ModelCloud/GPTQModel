# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch-oracle tests for the NVFP4 packed kernel and code tables."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

import gptqmodel.nn_modules.qlinear.nvfp4 as nvfp4_module
from gptqmodel import OffloadConfig
from gptqmodel.quantization.nvfp4 import (
    NVFP4_BLOCK,
    NVFP4QuantResult,
    _e2m1_pairs,
    decode_e4m3_codes,
    dequantize_nvfp4,
    e2m1_codes,
    e4m3_positive_values,
    encode_e4m3_codes,
    gptq_nvfp4_quantize,
    max_scale_per_block,
    nvfp4_global_scale,
    pack_e2m1_codes,
    project_e4m3_scale,
    round_e2m1,
    unpack_e2m1_codes,
)
from gptqmodel.utils import nvfp4_cuda, nvfp4_triton
from gptqmodel.utils.nvfp4_triton import nvfp4_w4a16_available


def _quantized(rows: int = 32, columns: int = 64, seed: int = 0, selector: str = "schur_replay"):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, columns, generator=generator)
    hessian = torch.eye(columns) * 1.3
    result = gptq_nvfp4_quantize(weight, hessian, selector=selector)
    return weight, result


def test_gptq_quantize_promotes_a_bf16_weight_once_and_matches_fp32():
    """The live BF16 source hands over the same packed payload as FP32 (#8384)."""

    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(64, NVFP4_BLOCK * 2, generator=generator).to(torch.bfloat16)
    hessian = torch.eye(weight.shape[1]) * 1.3

    def run(source):
        return gptq_nvfp4_quantize(
            source.clone(), hessian, selector="schur_replay", iterations=1
        )

    live = run(weight)
    promoted = run(weight.float())
    for field in ("packed", "scale_codes", "global_scale", "weight"):
        assert torch.equal(getattr(live, field), getattr(promoted, field)), field
    assert live.stats == promoted.stats


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nvfp4_task_hands_over_the_live_layer_dtype(dtype):
    """``_layer_weight`` must not materialize a second FP32 projection (#8384)."""

    from gptqmodel.quantization.config import NVFP4Config
    from gptqmodel.quantization.nvfp4 import NVFP4Task

    layer = torch.nn.Linear(NVFP4_BLOCK * 2, 16, bias=False, dtype=dtype)
    task = NVFP4Task(layer, NVFP4Config(scale_selector="max", offload=OffloadConfig(enabled=False)))
    source = task._layer_weight()
    assert source.dtype == dtype
    assert source.data_ptr() == layer.weight.data.data_ptr()


def _oracle(result, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Independent dense oracle: decode, multiply in FP32, add bias, cast once."""

    codes = torch.stack((result.packed % 16, result.packed // 16), dim=-1).flatten(-2)
    levels = torch.tensor([
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ])
    scales = result.scale_codes.view(torch.float8_e4m3fn).float() * result.global_scale
    dense = levels[codes.long()] * scales.repeat_interleave(NVFP4_BLOCK, dim=-1)
    output = x.reshape(-1, dense.shape[1]).float() @ dense.t()
    if bias is not None:
        output = output + bias.float()
    return output.reshape(*x.shape[:-1], dense.shape[0]).to(x.dtype)


def _fused_device():
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda", torch.cuda.current_device())
    return device if nvfp4_w4a16_available(device) else None


_FUSED_DEVICE = _fused_device()


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="requires native NVFP4 CUDA execution")
def test_fused_nvfp4_preserves_bf16_range_after_global_scale_and_bias():
    device = _FUSED_DEVICE
    linear = nvfp4_module.NVFP4Linear(
        bits=4, in_features=16, out_features=3, bias=True, dtype=torch.bfloat16
    ).to(device)
    packed = torch.zeros((3, 8), dtype=torch.uint8, device=device)
    packed[:, 0] = torch.tensor([7, 7 << 4, 7], dtype=torch.uint8, device=device)
    scale = torch.tensor(2.0**-12, device=device)
    bias = torch.tensor([0, 0, -(6 * 448 * 2.0**-12) * 2.0**126], device=device)
    linear.load_state_dict({
        "weight": packed,
        "weight_scale": torch.full((3, 1), 126, dtype=torch.uint8, device=device),
        "weight_scale_2": scale,
        "bias": bias,
    })
    linear.post_init()
    x = torch.zeros((2, 16), dtype=torch.bfloat16, device=device)
    x[:, :2] = torch.tensor([[2.0**126, 2.0**-20], [1.0, 2.0]], device=device)
    coefficient = 6 * 448 * 2.0**-12
    expected = (x.double()[:, [0, 1, 0]] * coefficient + bias.double()).bfloat16()

    with torch.inference_mode():
        assert linear._fused_forward_available(x)
        torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(_FUSED_DEVICE, marks=pytest.mark.skipif(
        _FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable"
    )),
])
def test_accepted_zero_scale_byte_decodes_as_smallest_positive_scale(device, dtype):
    linear = nvfp4_module.NVFP4Linear(
        bits=4, in_features=16, out_features=2, dtype=dtype
    ).to(device)
    state = {
        "weight": torch.zeros((2, 8), dtype=torch.uint8),
        "weight_scale": torch.tensor([[0], [1]], dtype=torch.uint8),
        "weight_scale_2": torch.tensor(1.0),
    }
    state["weight"][:, 0] = 2  # E2M1 +1 in the first column only.
    linear.load_state_dict(state, strict=True)
    linear.post_init()

    x = torch.zeros((1, 16), device=device, dtype=dtype)
    x[0, 0] = 1024
    assert linear._fused_forward_available(x) == (device.type == "cuda")
    # The accepted byte 0 uses the same E4M3 subnormal (2**-9) as byte 1.
    expected = torch.tensor([[2.0, 2.0]], device=device, dtype=dtype)
    with torch.inference_mode():
        for _ in range(2):
            torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)
    for name, value in linear.state_dict().items():
        torch.testing.assert_close(value.cpu(), state[name], rtol=0, atol=0)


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


@pytest.mark.parametrize("non_finite", [float("inf"), float("-inf"), float("nan")])
def test_e4m3_encode_rejects_non_finite_scales(non_finite):
    """A non-finite scale has no nearest E4M3 code and must be rejected."""

    with pytest.raises(ValueError, match="finite scales"):
        encode_e4m3_codes(torch.tensor([1.0, non_finite]), torch.tensor(1.0))


@pytest.mark.parametrize("non_finite", [float("inf"), float("-inf"), float("nan")])
def test_e4m3_encode_rejects_non_finite_global_scale(non_finite):
    with pytest.raises(ValueError, match="finite global scale"):
        encode_e4m3_codes(torch.tensor([1.0]), torch.tensor(non_finite))


def test_e4m3_encode_rejects_float64_scale_that_overflows_float32():
    """Validation must see the float32 values that reach the grid search."""

    with pytest.raises(ValueError, match="finite scales"):
        encode_e4m3_codes(torch.tensor([1e300], dtype=torch.float64), torch.tensor(1.0))


@pytest.mark.parametrize("scale", [-1.0, -1e-30])
def test_e4m3_encode_rejects_negative_scale(scale):
    with pytest.raises(ValueError, match="non-negative scales"):
        encode_e4m3_codes(torch.tensor([scale]), torch.tensor(1.0))


@pytest.mark.parametrize("global_scale", [0.0, -0.0, -1.0])
def test_e4m3_encode_rejects_non_positive_global_scale(global_scale):
    with pytest.raises(ValueError, match="positive global scale"):
        encode_e4m3_codes(torch.tensor([1.0]), torch.tensor(global_scale))


def test_e4m3_encode_zero_scale_keeps_the_smallest_positive_code():
    """A zero-scale block is valid and maps to the smallest positive code."""

    global_scale = torch.tensor(1.0)
    codes = encode_e4m3_codes(torch.tensor([0.0]), global_scale)
    assert codes.tolist() == [1]


def test_e4m3_encode_keeps_finite_saturation():
    """Finite values at and above the maximum still saturate to code 126."""

    codes = encode_e4m3_codes(torch.tensor([448.0, 1024.0, 1e9, 1e10, 1e20, 1e38]), torch.tensor(1.0))
    assert codes.tolist() == [126, 126, 126, 126, 126, 126]


@pytest.mark.parametrize("global_scale_val", [0.25, 1.0, 4.0])
def test_e4m3_projection_saturates_monotonically_for_large_finite_inputs(global_scale_val):
    """Finite scales beyond the E4M3 grid ceiling must saturate at max grid, not drop to 416 (#10449)."""

    global_scale = torch.tensor(global_scale_val)
    max_grid = 448.0 * global_scale_val
    just_above = torch.nextafter(torch.tensor(max_grid), torch.tensor(float("inf"))).item()
    scales = torch.tensor([max_grid, just_above, max_grid * 2.5, 1e10, 1e20, torch.finfo(torch.float32).max])

    projected = project_e4m3_scale(scales, global_scale)
    assert projected.tolist() == [max_grid] * scales.numel()

    codes = encode_e4m3_codes(scales, global_scale)
    assert codes.tolist() == [126] * scales.numel()

    # max_scale_per_block divides amax by E2M1_MAX (6.0) before projecting.
    block_scales = torch.tensor([max_grid, max_grid * 2.5, 1e10])
    weights = (block_scales * 6.0)[:, None].expand(-1, NVFP4_BLOCK)
    projected_blocks = max_scale_per_block(weights, global_scale)
    assert projected_blocks.squeeze(-1).tolist() == [max_grid] * block_scales.numel()


def test_e4m3_projection_retains_lower_index_tie_breaking_at_true_midpoints():
    """True midpoints between adjacent E4M3 grid entries still select the lower entry."""

    grid = e4m3_positive_values()
    global_scale = torch.tensor(1.0)
    midpoints = (grid[:-1] + grid[1:]) * 0.5

    projected = project_e4m3_scale(midpoints, global_scale)
    torch.testing.assert_close(projected, grid[:-1], rtol=0.0, atol=0.0)

    codes = encode_e4m3_codes(midpoints, global_scale)
    assert codes.tolist() == list(range(1, grid.numel()))


@pytest.mark.parametrize("non_finite", [float("inf"), float("-inf"), float("nan")])
def test_e4m3_projection_rejects_non_finite_scales(non_finite):
    with pytest.raises(ValueError, match="finite scales"):
        project_e4m3_scale(torch.tensor([non_finite]), torch.tensor(1.0))


@pytest.mark.parametrize("scale", [-1.0, -1e-30])
def test_e4m3_projection_rejects_negative_scale(scale):
    with pytest.raises(ValueError, match="non-negative scales"):
        project_e4m3_scale(torch.tensor([scale]), torch.tensor(1.0))


@pytest.mark.parametrize("global_scale", [0.0, -0.0, -1.0])
def test_e4m3_projection_rejects_non_positive_global_scale(global_scale):
    with pytest.raises(ValueError, match="positive global scale"):
        project_e4m3_scale(torch.tensor([1.0]), torch.tensor(global_scale))


def test_e4m3_projection_zero_scale_uses_the_smallest_positive_grid_value():
    global_scale = torch.tensor(2.0**-140)
    projected = project_e4m3_scale(torch.tensor([0.0]), global_scale)
    smallest = float(e4m3_positive_values()[0]) * float(global_scale)
    assert smallest > 0.0
    assert projected.tolist() == [smallest]


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires an accelerator"
    )),
])
@pytest.mark.parametrize(("multiplier", "expected_code"), [
    (2.0**-141, 2),
    (2.0**-141 + 2.0**-149, 1),
    (2.0**-140, 1),
])
def test_e4m3_encode_and_project_keep_the_smallest_positive_scale(device, multiplier, expected_code):
    # At 2**-141, code 1 (2**-9) lands halfway between zero and
    # the smallest FP32 subnormal, so code 2 is the first usable scale.
    global_scale = torch.tensor(multiplier, dtype=torch.float32, device=device)
    scales = torch.tensor([0.0, 2.0**-149], dtype=torch.float32, device=device)
    codes = encode_e4m3_codes(scales, global_scale)
    projected = project_e4m3_scale(scales, global_scale)
    assert codes.tolist() == [expected_code, expected_code]
    assert projected.tolist() == [2.0**-149, 2.0**-149]
    assert (decode_e4m3_codes(codes) * global_scale).tolist() == projected.tolist()


@pytest.mark.parametrize("amax", [-1.0, -1e-30])
def test_nvfp4_global_scale_rejects_negative_amax(amax):
    with pytest.raises(ValueError, match="non-negative"):
        nvfp4_global_scale(amax)


def test_nvfp4_global_scale_keeps_zero_and_positive_controls():
    assert nvfp4_global_scale(0.0).item() == 1.0
    assert nvfp4_global_scale(2688.0).item() == 1.0


def test_e4m3_decode_keeps_code_127_nan_instead_of_clamping_to_448():
    """E4M3 code 127 is NaN; 126 is the largest finite positive scale."""

    smallest_positive = float(e4m3_positive_values()[0])
    decoded = decode_e4m3_codes(torch.tensor([0, 1, 126, 127, 128, 255], dtype=torch.uint8))

    assert float(decoded[0]) == smallest_positive
    assert float(decoded[1]) == smallest_positive
    assert float(decoded[2]) == 448.0
    # 127 is the format's NaN, and a positive block scale cannot use the
    # sign-bit codes either, so none of them may become a finite 448.
    assert torch.isnan(decoded[3:]).all()


@pytest.mark.parametrize("invalid_code", [127, 128, 255])
def test_nvfp4_linear_rejects_invalid_scale_code_on_load(invalid_code):
    """A corrupt checkpoint scale code must fail the load with the module name."""

    module = nvfp4_module.NVFP4Linear(bits=4, in_features=32, out_features=2)
    module.name = "model.layers.0.self_attn.q_proj"
    module.weight_scale[0, 0] = invalid_code

    with pytest.raises(ValueError, match="model.layers.0.self_attn.q_proj"):
        module.post_init()

    # The largest finite code is still accepted by the same module.
    module.weight_scale[0, 0] = 126
    module.post_init()


@pytest.mark.parametrize(
    "scale_2",
    [float("nan"), float("inf"), float("-inf"), 0.0, -1.0],
)
def test_nvfp4_linear_rejects_invalid_weight_scale_2_on_load(scale_2):
    """A corrupt per-tensor multiplier must fail the load with the module name."""

    module = nvfp4_module.NVFP4Linear(bits=4, in_features=32, out_features=2)
    module.name = "model.layers.0.self_attn.q_proj"
    module.weight_scale_2.fill_(scale_2)

    with pytest.raises(
        ValueError, match="weight_scale_2 must be finite and positive"
    ) as excinfo:
        module.post_init()
    assert "model.layers.0.self_attn.q_proj" in str(excinfo.value)

    # A finite positive multiplier is accepted by the same module.
    module.weight_scale_2.fill_(1.0)
    module.post_init()


def test_decode_reproduces_the_solver_reconstruction():
    _, result = _quantized()
    decoded = dequantize_nvfp4(result.packed, result.scale_codes, result.global_scale)
    assert decoded.dtype == torch.float32
    assert torch.equal(decoded, result.weight)
    assert decoded.shape == (32, 64)


@pytest.mark.parametrize("selector", ["max", "schur_replay"])
@pytest.mark.parametrize("magnitude", [2688.0 * 2.0**-132, 6.0 * 2.0**-149])
def test_subnormal_global_scale_keeps_the_packed_reconstruction(selector, magnitude):
    weight = torch.zeros(2, NVFP4_BLOCK)
    weight[0, :2] = torch.tensor([magnitude, -magnitude])
    result = gptq_nvfp4_quantize(weight, torch.eye(NVFP4_BLOCK), selector=selector)

    assert 0 < result.global_scale < torch.finfo(torch.float32).tiny
    assert result.packed[0, 0].item() == 0xF7
    assert result.packed[1].count_nonzero().item() == 0
    scales = result.scale_codes.view(torch.float8_e4m3fn).double() * result.global_scale.double()
    decoded_magnitude = (scales.float() * 6.0)[0, 0]
    torch.testing.assert_close(decoded_magnitude, weight[0, 0], rtol=1e-6, atol=0)
    decoded = dequantize_nvfp4(result.packed, result.scale_codes, result.global_scale)
    torch.testing.assert_close(decoded, result.weight, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_kernel_forward_matches_dense_oracle(dtype):
    _, result = _quantized()
    module = nvfp4_module.NVFP4Linear(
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
    module = nvfp4_module.NVFP4Linear(bits=4, in_features=64, out_features=32, dtype=torch.bfloat16)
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


def test_repeated_forwards_reuse_the_cached_e2m1_table():
    """Three forwards must not rebuild the E2M1 codebook for every tile."""

    _, result = _quantized(rows=8, columns=32, seed=7, selector="max")
    module = nvfp4_module.NVFP4Linear(bits=4, in_features=32, out_features=8)
    module.pack(nvfp4_result=result)
    x = torch.randn(3, 32)
    expected = _oracle(result, x)

    _e2m1_pairs.cache_clear()
    outputs = [module(x) for _ in range(3)]
    cache = _e2m1_pairs.cache_info()
    assert cache.misses == 1
    assert cache.hits >= 2
    assert torch.equal(outputs[0], outputs[1])
    assert torch.equal(outputs[1], outputs[2])
    torch.testing.assert_close(outputs[0], expected, rtol=1e-6, atol=1e-6)


def test_load_quant_result_cannot_repack_a_used_kernel():
    _, first = _quantized(seed=1, selector="max")
    _, replacement = _quantized(seed=2, selector="max")
    module = nvfp4_module.NVFP4Linear(bits=4, in_features=64, out_features=32)
    module.load_quant_result(first)
    x = torch.randn(2, 64, dtype=torch.float32)
    expected = module(x)

    with pytest.raises(RuntimeError, match="after the module's first forward"):
        module.load_quant_result(replacement)

    assert torch.equal(module.weight, first.packed)
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_bias_is_added_once_after_the_fp32_reduction():
    _, result = _quantized()
    module = nvfp4_module.NVFP4Linear(bits=4, in_features=64, out_features=32, bias=True, dtype=torch.bfloat16)
    # An FP32 bias whose BF16 rounding would lose the exact cancellation value.
    bias = torch.full((32,), -65536.0, dtype=torch.float32)
    module.pack(linear=type("Source", (), {"bias": bias})(), nvfp4_result=result)
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    output = module(x)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, _oracle(result, x, bias), rtol=2e-3, atol=2e-3)
    assert module.bias.dtype == torch.float32
    assert torch.equal(module.bias, bias)


@pytest.mark.parametrize(
    ("bias_dtype", "bias_value", "expected"),
    [(torch.float32, -1537.0, -1.0), (torch.float64, -1536.0 + 2.0**-25, 2.0**-25)],
)
def test_checkpoint_loader_preserves_wide_bias_for_bf16_forward(tmp_path, bias_dtype, bias_value, expected):
    from safetensors.torch import save_file

    from gptqmodel.utils.model import load_weights

    weight = torch.zeros(1, NVFP4_BLOCK)
    weight[0, 0] = 6.0
    result = NVFP4QuantResult(
        weight=weight,
        packed=torch.tensor([[7] + [0] * 7], dtype=torch.uint8),
        scale_codes=torch.tensor([[56]], dtype=torch.uint8),
        global_scale=torch.tensor(1.0),
        stats=None,
    )
    source = nvfp4_module.NVFP4Linear(bits=4, in_features=NVFP4_BLOCK, out_features=1, bias=True)
    linear = torch.nn.Linear(NVFP4_BLOCK, 1, dtype=bias_dtype)
    linear.bias.data.fill_(bias_value)
    source.pack(linear=linear, nvfp4_result=result)

    class CheckpointModel(torch.nn.Sequential):
        def tie_weights(self, *, missing_keys):
            assert not missing_keys

    checkpoint = tmp_path / "model.safetensors"
    save_file(CheckpointModel(source).state_dict(), checkpoint, metadata={"format": "pt"})
    target = nvfp4_module.NVFP4Linear(bits=4, in_features=NVFP4_BLOCK, out_features=1, bias=True)
    load_weights(
        CheckpointModel(target), src=str(checkpoint), dtype=torch.bfloat16
    )
    target.post_init()
    x = torch.zeros(1, NVFP4_BLOCK, dtype=torch.bfloat16)
    x[0, 0] = 256.0

    assert target.bias.dtype == bias_dtype
    assert torch.equal(target.bias, linear.bias)
    assert torch.equal(target.weight_scale_2, result.global_scale)
    torch.testing.assert_close(target(x), torch.tensor([[expected]], dtype=x.dtype), rtol=0, atol=0)


def _fp64_cancellation_state(device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "weight": torch.tensor([[2] + [0] * 7], dtype=torch.uint8, device=device),
        "weight_scale": torch.tensor([[56]], dtype=torch.uint8, device=device),
        "weight_scale_2": torch.tensor(1.0, dtype=torch.float32, device=device),
        "bias": torch.tensor([-1.0 + 2.0**-25], dtype=torch.float64, device=device),
    }


def _fp64_residue_state(device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Weights 1.5 and 2**-10; x = [1, 2**-14] makes a 2**-24 product residue."""

    weight = torch.zeros((1, 16), dtype=torch.uint8, device=device)
    weight[0, 0] = 3  # E2M1 1.5 in the low nibble.
    weight[0, 8] = 1  # E2M1 0.5 in the low nibble of the second block.
    state = {
        "weight": weight,
        "weight_scale": torch.tensor([[56, 1]], dtype=torch.uint8, device=device),
        "weight_scale_2": torch.tensor(1.0, dtype=torch.float32, device=device),
        "bias": torch.tensor([-1.5], dtype=torch.float64, device=device),
    }
    x = torch.zeros((1, 32), dtype=torch.float32, device=device)
    x[0, 0] = 1.0
    x[0, 16] = 2.0**-14
    return state, x


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_portable_nvfp4_preserves_fp64_bias_cancellation(device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device(device_name)
    module = nvfp4_module.NVFP4Linear(
        bits=4, in_features=16, out_features=1, bias=True, dtype=torch.float32
    ).to(device)
    module.load_state_dict(_fp64_cancellation_state(device), strict=True)
    module.post_init()

    output = module(torch.ones((1, 16), dtype=torch.float32, device=device))

    assert module.bias.dtype is torch.float64
    torch.testing.assert_close(
        output,
        torch.tensor([[2.0**-25]], dtype=torch.float32, device=device),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_portable_nvfp4_preserves_fp64_product_residue(device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device(device_name)
    module = nvfp4_module.NVFP4Linear(
        bits=4, in_features=32, out_features=1, bias=True, dtype=torch.float32
    ).to(device)
    state, x = _fp64_residue_state(device)
    module.load_state_dict(state, strict=True)
    module.post_init()

    output = module(x)

    torch.testing.assert_close(
        output,
        torch.tensor([[2.0**-24]], dtype=torch.float32, device=device),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
@pytest.mark.parametrize(("dtype", "fraction_bits"), [(torch.float16, 10), (torch.bfloat16, 7)])
def test_portable_nvfp4_rounds_fp64_epilogue_once(device_name, dtype, fraction_bits):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    device = torch.device(device_name)
    midpoint = 2.0 ** (-fraction_bits - 1)
    residue = 2.0**-30
    bias = torch.tensor(
        [midpoint - residue, midpoint, midpoint + residue],
        dtype=torch.float64,
        device=device,
    )
    state = _fp64_cancellation_state(device)
    state["weight"] = state["weight"].expand(3, -1).clone()
    state["weight_scale"] = state["weight_scale"].expand(3, -1).clone()
    state["bias"] = bias
    module = nvfp4_module.NVFP4Linear(
        bits=4, in_features=16, out_features=3, bias=True, dtype=dtype
    ).to(device)
    module.load_state_dict(state, strict=True)
    module.post_init()
    x = torch.ones((1, 16), dtype=dtype, device=device, requires_grad=True)

    with mock.patch.object(module, "_fused_forward", side_effect=AssertionError("expected the portable path")):
        output = module(x)

    # Each dot product is exactly 1. The midpoint rounds to even, and its
    # upper neighbor must round up even though both round to the same FP32.
    expected = torch.tensor([[1.0, 1.0, 1.0 + 2 * midpoint]], dtype=dtype, device=device)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)

    output.sum().backward()
    expected_gradient = torch.zeros_like(x)
    expected_gradient[0, 0] = 3
    torch.testing.assert_close(x.grad, expected_gradient, atol=0, rtol=0)


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_nvfp4_preserves_fp64_bias_and_product_residue(dtype, monkeypatch):
    device = _FUSED_DEVICE
    module = nvfp4_module.NVFP4Linear(
        bits=4, in_features=32, out_features=1, bias=True, dtype=dtype
    ).to(device)
    state, x = _fp64_residue_state(device)
    module.load_state_dict(state, strict=True)
    module.post_init()
    x = x.to(dtype)

    calls = []
    real = nvfp4_module.nvfp4_w4a16_linear

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(nvfp4_module, "nvfp4_w4a16_linear", spy)
    with torch.inference_mode():
        assert module._fused_forward_available(x)
        output = module(x)

    assert calls == [1]
    assert output.dtype is dtype
    torch.testing.assert_close(
        output,
        torch.tensor([[2.0**-24]], dtype=dtype, device=device),
        rtol=0,
        atol=0,
    )


def test_state_dict_roundtrip_reproduces_the_forward():
    _, result = _quantized()
    source = nvfp4_module.NVFP4Linear(bits=4, in_features=64, out_features=32, dtype=torch.bfloat16)
    source.pack(nvfp4_result=result)
    x = torch.randn(6, 64, dtype=torch.bfloat16)
    expected = source(x)

    target = nvfp4_module.NVFP4Linear(bits=4, in_features=64, out_features=32, dtype=torch.bfloat16)
    target.load_state_dict(source.state_dict())
    target.post_init()
    assert torch.equal(target(x), expected)
    # Reload preserves the packed payload.
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.weight_scale, source.weight_scale)
    assert torch.equal(target.weight_scale_2, source.weight_scale_2)


def test_post_init_rejects_a_wrong_packed_shape():
    module = nvfp4_module.NVFP4Linear(bits=4, in_features=64, out_features=32, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        module.weight = torch.zeros((32, 16), dtype=torch.uint8)
        module.post_init()


def test_kernel_declares_the_nvfp4_contract():
    assert nvfp4_module.NVFP4Linear.QUANT_TYPE == "nvfp4"
    assert nvfp4_module.NVFP4Linear.CONSTRAINTS.bits == (4,)
    assert nvfp4_module.NVFP4Linear.CONSTRAINTS.in_features_divisible_by == (NVFP4_BLOCK,)
    assert nvfp4_module.NVFP4Linear.CHECKPOINT_REQUIRED_BUFFERS == (
        "weight",
        "weight_scale",
        "weight_scale_2",
    )
    with pytest.raises(ValueError):
        nvfp4_module.NVFP4Linear(bits=4, in_features=64, out_features=32, block_size=32)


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
    assert torch.float64 in rules["bias"].dtypes
    with pytest.raises(ValueError):
        nvfp4_tensor_rules(
            {"in_features": 64, "out_features": 32, "options": {"block_size": 32}}
        )


@pytest.mark.parametrize("transition", ["half", "copy", "copy-inference", "assign"])
def test_checkpoint_precision_before_first_forward(transition):
    source = nvfp4_module.NVFP4Linear(bits=4, in_features=16, out_features=1, bias=True, bias_dtype=torch.float32)
    source.weight[0, 0] = 0x04  # First E2M1 weight is 2.
    source.weight_scale.fill_(0x38)  # E4M3 scale of 1.
    source.weight_scale_2.fill_(1 + 2**-12)
    source.bias.fill_(-65553)
    if transition == "half":
        target = torch.nn.Sequential(source).half()[0]
    else:
        with torch.inference_mode(transition == "copy-inference"):
            target = nvfp4_module.NVFP4Linear(
                bits=4, in_features=16, out_features=1, bias=True,
                bias_dtype=torch.float32 if transition == "copy-inference" else torch.float16,
            )
        target.load_state_dict(source.state_dict(), assign=transition == "assign")

    x = torch.zeros(1, 16, dtype=torch.float16)
    x[0, 0] = 32768
    # Exact product is 65552. Both the scale and bias matter for cancellation.
    torch.testing.assert_close(target(x), torch.tensor([[-1.0]], dtype=x.dtype), atol=0, rtol=0)
    assert target.bias_dtype == torch.float32
    saved = target.state_dict()
    torch.testing.assert_close(saved["weight_scale_2"], torch.tensor(1 + 2**-12), atol=0, rtol=0)
    torch.testing.assert_close(saved["bias"], torch.tensor([-65553.0]), atol=0, rtol=0)


def test_bias_free_meta_construction_and_materialization():
    with torch.device("meta"):
        module = nvfp4_module.NVFP4Linear(bits=4, in_features=16, out_features=1)
    assert all(t.is_meta for t in module.buffers())

    module.to_empty(device="cpu")
    _, result = _quantized(rows=1, columns=16, selector="max")
    module.pack(nvfp4_result=result)
    x = torch.eye(16)
    torch.testing.assert_close(module(x), _oracle(result, x), rtol=0, atol=0)


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable")
def test_fused_forward_is_selected_on_accelerator(monkeypatch):
    _, result = _quantized(seed=11)
    module = nvfp4_module.NVFP4Linear(
        bits=4, in_features=64, out_features=32, dtype=torch.bfloat16
    ).to(_FUSED_DEVICE)
    module.pack(nvfp4_result=result)
    x = torch.randn(5, 64, device=_FUSED_DEVICE, dtype=torch.bfloat16)
    calls = []
    real = nvfp4_module.nvfp4_w4a16_linear

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(nvfp4_module, "nvfp4_w4a16_linear", spy)
    output = module(x)
    assert calls == [1]
    torch.testing.assert_close(
        output,
        _oracle(result, x.cpu()).to(_FUSED_DEVICE),
        rtol=2e-3,
        atol=2e-3,
    )


def _trainable_operand_fixture(device, dtype=torch.bfloat16):
    linear = nvfp4_module.NVFP4Linear(
        bits=4, in_features=16, out_features=1, bias=True, dtype=dtype
    ).to(device)
    linear.load_state_dict({
        "weight": torch.tensor([[2] + [0] * 7], dtype=torch.uint8, device=device),
        "weight_scale": torch.tensor([[56]], dtype=torch.uint8, device=device),
        "weight_scale_2": torch.tensor(1.0, dtype=torch.float32, device=device),
        "bias": torch.tensor([0.5], dtype=dtype, device=device),
    }, strict=True)
    linear.post_init()
    return linear


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable")
@pytest.mark.parametrize("operand", ("x", "bias", "weight_scale_2"))
def test_trainable_nvfp4_operands_keep_gradients_after_fused_warmup(operand, monkeypatch):
    device = _FUSED_DEVICE
    linear = _trainable_operand_fixture(device)
    x = torch.ones((2, 16), dtype=torch.bfloat16, device=device)
    operands = {
        "x": x,
        "bias": linear.bias,
        "weight_scale_2": linear.weight_scale_2,
    }
    operands[operand].requires_grad_(True)

    calls = []
    native = nvfp4_module.nvfp4_w4a16_linear

    def record(*args, **kwargs):
        calls.append(1)
        return native(*args, **kwargs)

    monkeypatch.setattr(nvfp4_module, "nvfp4_w4a16_linear", record)

    with torch.no_grad():
        assert linear._fused_forward_available(x)
        warm = linear(x)
    assert calls == [1]
    assert not warm.requires_grad

    output = linear(x)
    assert output.requires_grad
    assert calls == [1]
    output.sum().backward()

    expected = {
        "x": torch.tensor(
            [1.0] + [0.0] * 15, dtype=torch.bfloat16, device=device
        ).expand(2, 16),
        "bias": torch.tensor([2.0], dtype=torch.bfloat16, device=device),
        "weight_scale_2": torch.tensor(2.0, dtype=torch.float32, device=device),
    }
    torch.testing.assert_close(
        operands[operand].grad, expected[operand], rtol=0, atol=0
    )
    for name, tensor in operands.items():
        if name != operand:
            assert tensor.grad is None


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable")
def test_wide_nvfp4_repair_keeps_trainable_bias_in_autograd(monkeypatch):
    device = _FUSED_DEVICE
    linear = nvfp4_module.NVFP4Linear(
        bits=4, in_features=16, out_features=2, bias=True, dtype=torch.float32
    ).to(device)
    packed = torch.zeros((2, 8), dtype=torch.uint8, device=device)
    packed[:, 0] = torch.tensor([4, 4 << 4], dtype=torch.uint8, device=device)
    bias = torch.tensor([-2.0**127, 0], dtype=torch.float32, device=device)
    linear.load_state_dict({
        "weight": packed,
        "weight_scale": torch.full((2, 1), 56, dtype=torch.uint8, device=device),
        "weight_scale_2": torch.tensor(1.0, dtype=torch.float32, device=device),
        "bias": bias,
    }, strict=True)
    linear.post_init()
    linear.bias.requires_grad_(True)
    x = torch.zeros((2, 16), dtype=torch.float32, device=device)
    x[:, :2] = torch.tensor(
        [[2.0**127, 2.0**-20], [1.0, 2.0]], dtype=torch.float32, device=device
    )
    expected = (x[:, :2].double() * 2 + linear.bias.double()).float()

    calls = []
    native = nvfp4_module.nvfp4_repair_portable_range

    def record(*args, **kwargs):
        calls.append(1)
        return native(*args, **kwargs)

    monkeypatch.setattr(nvfp4_module, "nvfp4_repair_portable_range", record)

    with torch.no_grad():
        torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)
    assert calls == [1]

    calls.clear()
    output = linear(x)
    assert output.requires_grad
    assert calls == []
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    output.sum().backward()
    expected_grad = torch.tensor([2.0, 2.0], dtype=torch.float32, device=device)
    torch.testing.assert_close(linear.bias.grad, expected_grad, rtol=0, atol=0)


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable")
def test_wide_nvfp4_repair_skips_trainable_weight_scale(monkeypatch):
    device = _FUSED_DEVICE
    linear = _trainable_operand_fixture(device, dtype=torch.float32)
    linear.weight_scale_2.requires_grad_(True)
    x = torch.ones((2, 16), dtype=torch.float32, device=device)

    calls = []
    native = nvfp4_module.nvfp4_repair_portable_range

    def record(*args, **kwargs):
        calls.append(1)
        return native(*args, **kwargs)

    monkeypatch.setattr(nvfp4_module, "nvfp4_repair_portable_range", record)

    with torch.no_grad():
        linear(x)
    assert calls == [1]

    calls.clear()
    output = linear(x)
    assert output.requires_grad
    assert calls == []
    output.sum().backward()
    torch.testing.assert_close(
        linear.weight_scale_2.grad,
        torch.tensor(2.0, dtype=torch.float32, device=device),
        rtol=0,
        atol=0,
    )


def test_empty_nvfp4_batch_keeps_trainable_operands_in_graph():
    linear = _trainable_operand_fixture(torch.device("cpu"))
    linear.bias.requires_grad_(True)
    linear.weight_scale_2.requires_grad_(True)
    x = torch.empty((0, 16), dtype=torch.bfloat16)

    output = linear(x)
    assert output.shape == (0, 1)
    assert output.requires_grad
    output.sum().backward()

    assert linear.bias.grad is not None
    assert torch.count_nonzero(linear.bias.grad) == 0
    assert linear.weight_scale_2.grad is not None
    assert torch.count_nonzero(linear.weight_scale_2.grad) == 0
    assert x.grad is None


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable")
def test_portable_forward_remains_available(monkeypatch):
    _, result = _quantized(seed=12)
    module = nvfp4_module.NVFP4Linear(
        bits=4, in_features=64, out_features=32, dtype=torch.bfloat16
    ).to(_FUSED_DEVICE)
    module.pack(nvfp4_result=result)
    x = torch.randn(5, 64, device=_FUSED_DEVICE, dtype=torch.bfloat16)
    calls = []
    monkeypatch.setattr(nvfp4_module, "nvfp4_w4a16_available", lambda device=None: False)
    monkeypatch.setattr(nvfp4_module, "nvfp4_w4a16_linear", lambda *args, **kwargs: calls.append(1))
    output = module(x)
    assert calls == []
    torch.testing.assert_close(
        output,
        _oracle(result, x.cpu()).to(_FUSED_DEVICE),
        rtol=2e-3,
        atol=2e-3,
    )


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable")
def test_fp32_forward_keeps_the_exact_path(monkeypatch):
    _, result = _quantized(seed=13)
    module = nvfp4_module.NVFP4Linear(
        bits=4, in_features=64, out_features=32, dtype=torch.float32
    ).to(_FUSED_DEVICE)
    module.pack(nvfp4_result=result)
    x = torch.randn(5, 64, device=_FUSED_DEVICE, dtype=torch.float32)
    calls = []
    monkeypatch.setattr(nvfp4_module, "nvfp4_w4a16_linear", lambda *args, **kwargs: calls.append(1))
    output = module(x)
    assert calls == []
    assert output.dtype is torch.float32
    torch.testing.assert_close(
        output,
        _oracle(result, x.cpu()).to(_FUSED_DEVICE),
        rtol=2e-3,
        atol=2e-3,
    )


@pytest.mark.skipif(_FUSED_DEVICE is None, reason="fused NVFP4 kernel unavailable")
def test_fused_forward_keeps_packed_storage():
    _, result = _quantized(seed=14)
    module = nvfp4_module.NVFP4Linear(
        bits=4, in_features=64, out_features=32, dtype=torch.bfloat16
    ).to(_FUSED_DEVICE)
    module.pack(nvfp4_result=result)
    expected = {
        name: (tensor.shape, tensor.dtype, tensor.device)
        for name, tensor in module._buffers.items()
    }
    x = torch.randn(5, 64, device=_FUSED_DEVICE, dtype=torch.bfloat16)
    with torch.inference_mode():
        module(x)
        module(x)
    assert {
        name: (tensor.shape, tensor.dtype, tensor.device)
        for name, tensor in module._buffers.items()
    } == expected
    assert module.weight.dtype is torch.uint8
    assert module.weight.numel() == 32 * 64 // 2
    assert module.weight_scale.dtype is torch.uint8
    dense_numel = 32 * 64
    assert not any(
        torch.is_tensor(value) and value.numel() >= dense_numel
        for value in vars(module).values()
    )


def test_fused_availability_aliases_reject_cpu():
    from gptqmodel.utils.nvfp4_triton import mxfp8_w8a16_available

    for device in (torch.device("cpu"), "meta"):
        assert nvfp4_w4a16_available(device) is False
        assert mxfp8_w8a16_available(device) is False


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_portable_nvfp4_adds_bias_before_overflow_rounding(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    linear = nvfp4_module.NVFP4Linear(
        bits=4, in_features=16, out_features=2, bias=True, dtype=torch.float32
    ).to(device)
    packed = torch.zeros((2, 8), dtype=torch.uint8, device=device)
    packed[:, 0] = torch.tensor([4, 4 << 4], dtype=torch.uint8, device=device)
    bias = torch.tensor([-2.0**127, 0], device=device)
    linear.load_state_dict({
        "weight": packed,
        "weight_scale": torch.full((2, 1), 56, dtype=torch.uint8, device=device),
        "weight_scale_2": torch.tensor(1., device=device),
        "bias": bias,
    })
    linear.post_init()
    x = torch.zeros((2, 16), dtype=torch.float32, device=device)
    x[:, :2] = torch.tensor([[2.0**127, 2.0**-20], [1.0, 2.0]], device=device)
    expected = (x[:, :2].double() * 2 + bias.double()).float()

    launches = []
    native = nvfp4_module.nvfp4_repair_portable_range

    def record(*args):
        launches.append(args[0].device.type)
        native(*args)

    monkeypatch.setattr(nvfp4_module, "nvfp4_repair_portable_range", record)
    with torch.inference_mode():
        assert not linear._fused_forward_available(x)
        torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)
    can_repair = nvfp4_w4a16_available(x.device) or nvfp4_cuda.supported(x.device)
    assert launches == (["cuda"] if device == "cuda" and can_repair else [])


@pytest.mark.cuda
def test_portable_nvfp4_strided_bias_recovers_range_without_host_read():
    device = torch.device("cuda")
    if not torch.cuda.is_available() or not (nvfp4_w4a16_available(device) or nvfp4_cuda.supported(device)):
        pytest.skip("requires CUDA and the native NVFP4 repair kernel")

    layer = nvfp4_module.NVFP4Linear(
        bits=4, in_features=16, out_features=2, bias=True, dtype=torch.float32,
    ).to(device).eval()
    layer.weight.zero_()
    layer.weight[:, 0] = torch.tensor([4, 4 << 4], dtype=torch.uint8, device=device)
    layer.weight_scale.fill_(56)
    layer.weight_scale_2.fill_(1)
    layer.bias = torch.tensor([-2.0**127, 111, 3, 222], dtype=torch.float32, device=device)[::2]
    layer.post_init()
    assert layer.bias.stride() == (2,)
    x = torch.zeros((2, 16), dtype=torch.float32, device=device)
    x[:, :2] = torch.tensor([[2.0**127, 1], [1, 2]], dtype=torch.float32, device=device)
    expected = (x[:, :2].double() * 2 + layer.bias.double()).float()

    with torch.inference_mode():
        layer(x)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(event.key != "aten::_local_scalar_dense" for event in profile.key_averages())


@pytest.mark.cuda
@pytest.mark.parametrize("native", [True, False])
def test_nvfp4_wide_dispatch_repair_and_bias(monkeypatch, native):
    """Both device paths preserve strided bias, finite lanes and cancelled FP64 bits."""
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    if native:
        if not nvfp4_cuda.supported(device):
            pytest.skip("native CUDA reduction unavailable")
        monkeypatch.setattr(nvfp4_triton, "TRITON_AVAILABLE", False)
    else:
        if not nvfp4_w4a16_available(device):
            pytest.skip("optional fallback unavailable")
        monkeypatch.setattr(nvfp4_cuda, "supported", lambda device: False)

    with torch.cuda.stream(torch.cuda.Stream()):
        packed = torch.zeros((67, 8), dtype=torch.uint8, device=device)
        packed[:, 0] = 2
        scales = torch.full((67, 1), 56, dtype=torch.uint8, device=device)
        scales[0] = 0
        global_scale = torch.tensor(1.0, device=device)
        bias = torch.full((134,), -1.0 + 2.0**-25, device=device, dtype=torch.float64)[::2]
        x = torch.ones((2, 16), dtype=torch.bfloat16, device=device)
        y = nvfp4_triton.nvfp4_w4a16_linear(x, packed, scales, global_scale, bias=bias)
        assert torch.equal(y[:, 1:], torch.full_like(y[:, 1:], 2.0**-25))
        assert torch.equal(y[:, 0], torch.full_like(y[:, 0], -1.0))

        out = torch.full((2, 67), 7.0, device=device)
        out[1, 0] = float("nan")
        out[0, -1] = float("inf")
        repair_bias = torch.arange(134, device=device, dtype=torch.float32)[::2]
        nvfp4_triton.nvfp4_repair_portable_range(x.float(), packed, scales, global_scale, repair_bias, out)
        expected = torch.full_like(out, 7.0)
        expected[1, 0] = 2.0**-9
        expected[0, -1] = 133.0
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("clamp", [True, False])
def test_nvfp4_native_mma_without_triton(monkeypatch, dtype, clamp):
    device = torch.device("cuda")
    if not torch.cuda.is_available() or not nvfp4_cuda.gemm_supported(device):
        pytest.skip("native NVFP4 MMA requires SM89+")
    monkeypatch.setattr(nvfp4_triton, "TRITON_AVAILABLE", False)
    assert nvfp4_w4a16_available(device)
    # Exercise partial output tiles, an unaligned activation and padded scales.
    n, k = 37, 48
    x = torch.empty(k * k + 1, device=device, dtype=dtype)[1:].view(k, k)
    x.copy_(torch.eye(k, device=device, dtype=dtype))
    q = torch.arange(n * k // 2, device=device).to(torch.uint8).reshape(n, -1)
    scales = torch.arange(n * 4, device=device).reshape(n, -1).remainder(100).byte()
    bias = torch.arange(2 * n, device=device, dtype=torch.float32)[::2] / 1024
    actual = nvfp4_triton.nvfp4_w4a16_linear(
        x, q, scales, 0.5, bias=bias, clamp_zero_block_scales=clamp,
    )
    raw = scales[:, :k // 16].contiguous()
    if clamp:
        raw.clamp_min_(1)
    dense = nvfp4_triton.dequant_nvfp4(q, raw.view(torch.float8_e4m3fn), 0.5)
    torch.testing.assert_close(actual, (dense.T + bias).to(dtype), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_nvfp4_decode_all_bytes(dtype):
    packed = torch.arange(256, dtype=torch.uint8).reshape(8, 32).t()
    levels = [0., 0.5, 1., 1.5, 2., 3., 4., 6.]
    levels += [-value for value in levels]
    expected = torch.tensor([
        [levels[code] for byte in row for code in (byte % 16, byte // 16)]
        for row in packed.tolist()
    ], dtype=dtype)
    scales = torch.full((32, 1), 56, dtype=torch.uint8)  # E4M3 1.0
    decoded = dequantize_nvfp4(packed, scales, torch.tensor(1.), target_dtype=dtype)
    assert decoded.dtype == dtype
    assert torch.equal(decoded, expected)
    assert torch.equal(decoded.signbit(), expected.signbit())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak allocation counter")
def test_nvfp4_decode_scratch():
    packed = torch.zeros((1024, 1024), device="cuda", dtype=torch.uint8)
    scales = torch.full((1024, 128), 56, device="cuda", dtype=torch.uint8)
    factor = torch.tensor(1., device="cuda")
    dequantize_nvfp4(packed, scales, factor)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    decoded = dequantize_nvfp4(packed, scales, factor)
    # Allow 7 bytes per weight including the FP32 result and scale temporaries.
    assert torch.cuda.max_memory_allocated() - before <= 7 * decoded.numel()


def test_nvfp4_decode_scale_gradient_and_table_reuse():
    # Each byte decodes to +1 and -0.5. The second block has twice the scale.
    packed = torch.full((1, 16), 0x92, dtype=torch.uint8)
    scales = torch.tensor([[56, 64]], dtype=torch.uint8)
    factor = torch.tensor(3., requires_grad=True)
    decoded = dequantize_nvfp4(packed, scales, factor)
    decoded.sum().backward()
    assert factor.grad.item() == 12.
    fresh = dequantize_nvfp4(packed, scales, torch.tensor(1.))
    assert torch.equal(fresh * 3, decoded)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak allocation counter")
def test_nvfp4_transposed_projection_peak():
    # A Conv1D view must enter the solver without a second FP32 projection.
    weight = torch.zeros((256, 65536), device="cuda", dtype=torch.bfloat16).t()
    hessian = torch.eye(256, device="cuda")
    gptq_nvfp4_quantize(weight[:32], hessian, selector="max")
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = gptq_nvfp4_quantize(weight, hessian, selector="max")
    peak = torch.cuda.max_memory_allocated() - before
    assert peak < 8 * weight.numel()
    assert result.weight.is_contiguous()
    assert result.weight.count_nonzero() == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("selector", ["max", "schur_replay"])
def test_nvfp4_transposed_projection_matches_contiguous(dtype, selector):
    rng = torch.Generator().manual_seed(2003)
    weight = torch.randn((32, 65), generator=rng).to(dtype).t()
    original = weight.clone()
    tokens = torch.randn((64, 32), generator=rng)
    hessian = tokens.t() @ tokens
    expected = gptq_nvfp4_quantize(weight.contiguous(), hessian, selector=selector)
    actual = gptq_nvfp4_quantize(weight, hessian, selector=selector)
    assert torch.equal(weight, original)
    assert actual.weight.is_contiguous()
    for name in ("weight", "packed", "scale_codes", "global_scale"):
        assert torch.equal(getattr(actual, name), getattr(expected, name))
    assert actual.stats == expected.stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CPU to CUDA transfer")
def test_nvfp4_load_cpu_result_without_device_staging():
    rows, cols = 2048, 4096
    linear = nvfp4_module.NVFP4Linear(bits=4, in_features=cols, out_features=rows).cuda()
    result = NVFP4QuantResult(
        weight=torch.empty(0),
        packed=torch.randint(256, (rows, cols // 2), dtype=torch.uint8),
        scale_codes=torch.randint(1, 127, (rows, cols // NVFP4_BLOCK), dtype=torch.uint8),
        global_scale=torch.tensor([0.125]),
        stats=None,
    )
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    linear.load_quant_result(result)
    extra = torch.cuda.max_memory_allocated() - baseline
    assert extra < result.scale_codes.nbytes
    assert torch.equal(linear.weight.cpu(), result.packed)
    assert torch.equal(linear.weight_scale.cpu(), result.scale_codes)
    assert linear.weight_scale_2.item() == 0.125
