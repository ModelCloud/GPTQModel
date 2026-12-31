# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded-scratch regressions for the portable Torch helper kernels.

CUDA peak-memory cases fail on the pre-chunking implementation and pass once
the helpers fill bounded row tiles into one owned output.  Parity tests compare
bitwise against the original full-tensor formulas and independent FP64 oracles.
"""

from __future__ import annotations

import weakref
from functools import partial

import pytest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.awq_quantize import _quantize_affine_groups
from gptqmodel_torch.bitnet_ops import bitnet_input, ternary_weights
from gptqmodel_torch.gptq import GPTQLinear, _pack_last, _unpack_last, quantize_gptq_weight
from gptqmodel_torch.mx import (
    E8M0Linear,
    decode_e2m1_rows,
    decode_mxfp8_rows,
    decode_weight,
    nearest_e2m1,
)
from gptqmodel_torch.nn import fixed_row_projection


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_TABLE = (*E2M1_LEVELS, 0.0, *(-value for value in E2M1_LEVELS[1:]))


def _bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _measure_peak_mib(device, run, ignore=()):
    run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    probe = _LiveBytesProbe(ignore=ignore)
    with probe:
        output = run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    del output
    return probe.peak / MIB


def _old_pack_last(codes):
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=codes.device)
    return (codes.to(torch.int32).unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.int32)


def _old_decode_e2m1_rows(weight, scale, dtype, *, block_size=32):
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    bits = weight.view(torch.uint8)
    codes = torch.stack((bits & 15, bits >> 4), dim=-1).flatten(-2)
    table = torch.tensor(E2M1_TABLE, dtype=wide, device=weight.device)
    values = table[codes.long()].unflatten(-1, (-1, block_size))
    return (values * scale.to(wide)[..., None]).flatten(-2).to(dtype)


def _fp64_decode_e2m1_rows(weight, scale, dtype, *, block_size=32):
    bits = weight.view(torch.uint8)
    codes = torch.stack((bits & 15, bits >> 4), dim=-1).flatten(-2)
    table = torch.tensor(E2M1_TABLE, dtype=torch.float64, device=weight.device)
    values = table[codes.long()].unflatten(-1, (-1, block_size))
    return (values * scale.double()[..., None]).flatten(-2).to(dtype)


def _old_decode_weight(weight, scale, *, fp4, dtype):
    if fp4:
        return _old_decode_e2m1_rows(weight, scale, dtype)
    values = weight.float().unflatten(0, (-1, 32)).unflatten(-1, (-1, 32))
    return (values * scale.float()[:, None, :, None]).reshape(weight.shape).to(dtype)


def _old_decode_mxfp8_rows(weight, scale, dtype):
    factors = scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    return (weight.float().unflatten(-1, (-1, 32)) * factors).flatten(-2).to(dtype)


def _old_nearest_e2m1(x):
    magnitude = x.abs().clamp(max=6.0)
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for boundary, code_value, ties_up in (
        (0.25, 1, False), (0.75, 2, True), (1.25, 3, False),
        (1.75, 4, True), (2.5, 5, False), (3.5, 6, True), (5.0, 7, False),
    ):
        code = torch.where(magnitude >= boundary if ties_up else magnitude > boundary, code_value, code)
    values = torch.tensor(E2M1_LEVELS, device=x.device)
    return values[code.long()].copysign(x)


def _fp64_nearest_e2m1(x):
    magnitude = x.double().abs().clamp(max=6.0)
    result = torch.zeros_like(magnitude, dtype=torch.float64)
    for boundary, value, ties_up in (
        (0.25, 0.5, False), (0.75, 1.0, True), (1.25, 1.5, False),
        (1.75, 2.0, True), (2.5, 3.0, False), (3.5, 4.0, True), (5.0, 6.0, False),
    ):
        mask = magnitude >= boundary if ties_up else magnitude > boundary
        result.masked_fill_(mask, value)
    return result.copysign_(x.double()).to(torch.promote_types(x.dtype, torch.float32))


def _old_ternary_weights(weight):
    scale = weight.float().abs().mean().clamp_min(1e-5).reciprocal()
    return ((weight.float() * scale).round().clamp(-1, 1) / scale).to(weight.dtype)


def _fp64_ternary_weights(weight):
    value = weight.float().double()
    scale = value.abs().mean().float().clamp_min(1e-5).double()
    return ((value / scale).round().clamp(-1, 1) * scale).to(weight.dtype)


def _old_bitnet_input(x, online):
    if not online:
        return x
    value = x.float()
    scale = 127 / value.abs().amax(-1, keepdim=True).clamp_min(1e-5)
    rounded = ((value * scale).round().clamp(-128, 127) / scale).to(x.dtype)
    return x + (rounded - x).detach() if torch.is_grad_enabled() and x.requires_grad else rounded


def _old_e8m0_forward(linear, x):
    rows = max(1, 2**19 // linear.in_features)
    wide = x.to(linear.accumulation_dtype)
    parts = []
    blocks = linear.blocks.split(rows)
    biases = (None,) * len(blocks) if linear.bias is None else linear.bias.to(linear.accumulation_dtype).split(rows)
    with torch.autocast(x.device.type, enabled=False):
        for part, scales, bias in zip(blocks, linear.scales.split(rows), biases, strict=True):
            weight = _old_decode_e2m1_rows(
                part.flatten(-2), scales.view(torch.float8_e8m0fnu), linear.accumulation_dtype
            )
            parts.append(F.linear(wide, weight, bias).to(x.dtype))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def _old_gptq_forward(layer, x):
    from gptqmodel_torch.gptq import _gptq_linear

    tile = max(8, 8 * ((2**20 // layer.in_features) // 8))
    groups = layer.g_idx.long()
    bound = layer._weight_bound()
    decode_dtype = torch.float64 if bound > torch.finfo(torch.float32).max or x.dtype == torch.float64 else torch.float32
    operand_dtype = decode_dtype if bound > torch.finfo(x.dtype).max else x.dtype
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=layer.qweight.device)
    outputs = []
    for start in range(0, layer.out_features, tile):
        end = min(start + tile, layer.out_features)
        codes = _unpack_last(layer.qweight[:, start:end].T, shifts)
        zeros = _unpack_last(layer.qzeros[:, start // 8 : end // 8], shifts)
        if layer.checkpoint_format == "gptq":
            zeros.add_(1).bitwise_and_(15)
        codes.sub_(zeros[groups].T)
        weight = codes.to(decode_dtype).mul_(layer.scales[:, start:end][groups].T)
        weight = weight.to(operand_dtype)
        bias = layer.bias[start:end] if layer.bias is not None else None
        project = partial(_gptq_linear, weight=weight, bias=bias)
        outputs.append(fixed_row_projection(x, project, layer.row_tile_size))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)


def _old_fixed_row_projection(x, project, rows):
    if not rows or x.device.type != "cuda" or x.dtype not in (torch.float16, torch.bfloat16) or not x.numel():
        return project(x)
    flat = x.reshape(-1, x.size(-1))
    outputs = []
    for block in flat.split(rows):
        count = block.size(0)
        if count < rows:
            block = F.pad(block, (0, 0, 0, rows - count))
        outputs.append(project(block)[:count])
    output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    return output.reshape(*x.shape[:-1], output.size(-1))


def _bitwise_equal_allow_grad(actual, expected):
    return _bitwise_equal(actual.detach(), expected.detach())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64], ids=["bf16", "fp32", "fp64"])
@pytest.mark.parametrize("block_size", [16, 32])
def test_decode_e2m1_rows_chunk_boundaries_match_fp64_and_old_formula(device, dtype, block_size):
    generator = torch.Generator(device=device).manual_seed(1701)
    # More than 4 Mi elements crosses the decoder's bounded row-tile budget.
    rows, packed_cols = 1100, 2048
    raw = torch.randint(0, 256, (rows, packed_cols), generator=generator, device=device, dtype=torch.int32)
    weight = raw.to(torch.uint8)
    scale_cols = packed_cols * 2 // block_size
    scale = torch.exp2(
        torch.randint(-4, 5, (rows, scale_cols), generator=generator, device=device).float()
    )
    actual = decode_e2m1_rows(weight, scale, dtype, block_size=block_size)
    assert _bitwise_equal(actual, _old_decode_e2m1_rows(weight, scale, dtype, block_size=block_size))
    assert _bitwise_equal(actual, _fp64_decode_e2m1_rows(weight, scale, dtype, block_size=block_size))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"])
def test_decode_weight_and_mxfp8_chunk_boundaries_match_old_formula(device, dtype):
    generator = torch.Generator(device=device).manual_seed(1702)
    rows, cols = 2304, 4096
    raw_weight = torch.randint(0, 127, (rows, cols), generator=generator, device=device, dtype=torch.int32)
    weight = raw_weight.to(torch.uint8).view(torch.float8_e4m3fn)
    scale = torch.exp2(
        torch.randint(-4, 5, (rows // 32, cols // 32), generator=generator, device=device).float()
    )
    actual = decode_weight(weight, scale, fp4=False, dtype=dtype)
    expected = _old_decode_weight(weight, scale, fp4=False, dtype=dtype)
    assert _bitwise_equal(actual, expected)
    values = weight.double().unflatten(0, (-1, 32)).unflatten(-1, (-1, 32))
    oracle = (values * scale.double()[:, None, :, None]).reshape(weight.shape).to(dtype)
    assert _bitwise_equal(actual, oracle)

    raw_mx = torch.randint(0, 127, (rows, cols), generator=generator, device=device, dtype=torch.int32)
    negative = torch.randint(0, 2, (rows, cols), generator=generator, device=device, dtype=torch.int32).bool()
    raw_mx = torch.where(negative, raw_mx | 128, raw_mx)
    mx_weight = raw_mx.to(torch.uint8).view(torch.float8_e4m3fn)
    exponents = torch.randint(120, 135, (rows, cols // 32), generator=generator, device=torch.device(device), dtype=torch.uint8)
    mx_actual = decode_mxfp8_rows(mx_weight, exponents, dtype)
    mx_expected = _old_decode_mxfp8_rows(mx_weight, exponents, dtype)
    assert _bitwise_equal(mx_actual, mx_expected)
    factors = exponents.view(torch.float8_e8m0fnu).double().unsqueeze(-1)
    mx_oracle = (mx_weight.double().unflatten(-1, (-1, 32)) * factors).flatten(-2).to(dtype)
    assert _bitwise_equal(mx_actual, mx_oracle)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_nearest_e2m1_chunk_boundaries_match_fp64_oracle(device, dtype):
    generator = torch.Generator(device=device).manual_seed(1703)
    columns = 2_100_000
    values = torch.randn((2, columns), generator=generator, device=torch.device(device), dtype=dtype) * 4
    special = torch.tensor(
        [-float("inf"), float("inf"), float("nan"), -0.0, 0.0, -0.25, 0.25, -0.75, 0.75,
         -1.25, 1.25, -1.75, 1.75, -2.5, 2.5, -3.5, 3.5, -5.0, 5.0, -6.0, 6.0, -7.0, 7.0],
        dtype=dtype, device=torch.device(device),
    )
    values[0, : special.numel()] = special
    actual = nearest_e2m1(values)
    assert _bitwise_equal(actual, _fp64_nearest_e2m1(values))
    assert _bitwise_equal(actual, _old_nearest_e2m1(values))
    scalar = torch.tensor(-0.75, dtype=dtype, device=torch.device(device))
    assert _bitwise_equal(nearest_e2m1(scalar), _old_nearest_e2m1(scalar))
    empty = torch.empty((0, 17), dtype=dtype, device=torch.device(device))
    assert _bitwise_equal(nearest_e2m1(empty), _old_nearest_e2m1(empty))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64],
    ids=["bf16", "fp16", "fp32", "fp64"],
)
def test_ternary_weights_chunk_boundaries_match_fp64_oracle(device, dtype):
    generator = torch.Generator(device=device).manual_seed(1704)
    source = torch.randn((1100, 4096), generator=generator, device=device, dtype=dtype)
    weight = source[:, ::2]  # non-contiguous view crossing the 2 Mi-element tile
    before = weight.clone()
    actual = ternary_weights(weight)
    assert torch.equal(weight, before)
    expected = _fp64_ternary_weights(weight)
    previous = _old_ternary_weights(weight)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual, previous, atol=1e-6, rtol=1e-6)
    scalar = torch.tensor(-0.3, dtype=dtype)
    torch.testing.assert_close(ternary_weights(scalar), _fp64_ternary_weights(scalar), atol=0, rtol=0)
    empty = torch.empty((0, 32), dtype=dtype)
    assert ternary_weights(empty).shape == empty.shape
    assert ternary_weights(empty).dtype == dtype


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64],
    ids=["bf16", "fp16", "fp32", "fp64"],
)
def test_ternary_weights_special_values_match_fp64_oracle(device, dtype):
    device = torch.device(device)
    special = torch.tensor(
        [-float("inf"), float("inf"), float("nan"), -0.0, 0.0, -1e-7, 1e-7, -1.0, 1.0],
        dtype=dtype, device=device,
    )
    cases = (
        torch.zeros((4, 16), dtype=dtype, device=device),
        torch.tensor([-0.0, 0.0] * 8, dtype=dtype, device=device),
        special,
        special.repeat(4, 1),
        torch.tensor([-1.0, -0.5000001, -0.5, 0.5, 0.5000001, 1.0], dtype=dtype, device=device),
    )
    for weight in cases:
        actual = ternary_weights(weight)
        expected = _fp64_ternary_weights(weight)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float32, torch.float64],
    ids=["bf16", "fp32", "fp64"],
)
def test_ternary_weights_extreme_finite_exponents_match_fp64_oracle(device, dtype):
    from gptqmodel.models.ports.differential import bitnet_linear

    device = torch.device(device)
    for power in (115, 116, 126, 127):
        weight = torch.full((64, 64), 2.0**power, dtype=dtype, device=device)
        actual = ternary_weights(weight)
        assert not actual.isnan().any()
        assert torch.equal(actual, _fp64_ternary_weights(weight))

    mixed = torch.full((64, 64), 2.0**116, dtype=dtype, device=device)
    mixed[32:] = -(2.0**116)
    actual_mixed = ternary_weights(mixed)
    assert not actual_mixed.isnan().any()
    assert torch.equal(actual_mixed, _fp64_ternary_weights(mixed))

    if dtype in (torch.bfloat16, torch.float32):
        for power in (115, 116, 126, 127):
            layer = torch.nn.Linear(64, 64, bias=False, device=device, dtype=dtype)
            with torch.no_grad():
                layer.weight.fill_(2.0**power)
            x = torch.eye(64, device=device, dtype=dtype)[:1]
            y = bitnet_linear(layer, x, True)
            assert not y.isnan().any()
            assert y.requires_grad
            with torch.no_grad():
                assert torch.equal(y, layer(x))


@pytest.mark.parametrize("device", DEVICES)
def test_ternary_weights_extreme_exponents_across_scale_tiles(device):
    device = torch.device(device)
    weight = torch.full((2049, 2048), 2.0**116, dtype=torch.bfloat16, device=device)
    weight[2048:] = -(2.0**115)
    actual = ternary_weights(weight)
    assert not actual.isnan().any()
    assert torch.equal(actual, _fp64_ternary_weights(weight))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(), (64, 64)], ids=["scalar", "matrix"])
def test_ternary_weights_preserve_maximum_finite_fp32(device, shape):
    weight = torch.full(shape, torch.finfo(torch.float32).max, device=device, dtype=torch.float32)
    assert torch.equal(ternary_weights(weight), weight)


@pytest.mark.parametrize("device", DEVICES)
def test_ternary_weights_scale_gradient(device):
    weight = torch.tensor([[-1.0, 7.0]], device=device, requires_grad=True)
    rounded = ternary_weights(weight)
    assert torch.equal(rounded, weight.new_tensor([[0.0, 4.0]]))
    rounded.sum().backward()
    # Only the second code contributes, through the mean absolute weight.
    assert torch.equal(weight.grad, weight.new_tensor([[-0.5, 0.5]]))


@pytest.mark.parametrize("device", DEVICES)
def test_bitnet_linear_preserves_small_quantized_weight_with_grad(device):
    from gptqmodel.models.ports.differential import bitnet_linear

    layer = torch.nn.Linear(1024, 1, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[0, 0] = 1024
    x = torch.zeros_like(layer.weight)
    x[0, 0] = 1
    x.requires_grad_()
    expected_weight = x.detach()  # The mean absolute latent weight is 1.
    with torch.no_grad():
        reference = bitnet_linear(layer, x, True)
    actual = bitnet_linear(layer, x, True)
    assert torch.equal(reference, torch.ones_like(reference))
    assert torch.equal(actual, reference)
    actual.sum().backward()
    assert torch.equal(x.grad, expected_weight)
    assert torch.equal(layer.weight.grad, x)


@pytest.mark.parametrize("device", [*DEVICES, pytest.param(
    "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable"),
)])
def test_ternary_weights_exact_scale_at_rounding_boundary(device):
    for exponent in (0, 124):
        # The last value is exactly half the mean. Normalizing by the peak
        # before an FP32 sum can move it above that tie and select code 1.
        weight = torch.tensor([9.0, 11.0, 4.0], dtype=torch.float32) * 2.0**exponent
        actual = ternary_weights(weight.to(device))
        assert actual.dtype == weight.dtype and actual.device.type == device
        assert torch.equal(actual.cpu(), _fp64_ternary_weights(weight))


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64],
    ids=["bf16", "fp16", "fp32", "fp64"],
)
@pytest.mark.parametrize(
    ("device", "online"),
    [(device, online) for device in DEVICES for online in (False, True)],
)
def test_bitnet_input_matches_old_formula_and_gradient(device, dtype, online):
    generator = torch.Generator(device=device).manual_seed(1705)
    base = torch.randn((2, 17, 64), generator=generator, device=torch.device(device), dtype=dtype)
    x = base[..., ::2]
    if online:
        x = x.detach().requires_grad_(True)
    actual = bitnet_input(x, online)
    expected = _old_bitnet_input(x, online)
    assert _bitwise_equal_allow_grad(actual, expected)
    if online:
        actual.sum().backward()
        assert torch.equal(x.grad, torch.ones_like(x))
    else:
        assert actual is x


@pytest.mark.parametrize("device", DEVICES)
def test_bitnet_input_large_chunk_boundaries_match_old_formula(device):
    generator = torch.Generator(device=device).manual_seed(1722)
    shape = (2, 5, 900, 1024)  # 9.2 Mi elements: crosses the 8 Mi tile boundary
    x = torch.randn(shape, generator=generator, device=torch.device(device), dtype=torch.bfloat16)
    rows = x.view(-1, x.shape[-1])
    special = torch.tensor(
        [-float("inf"), float("inf"), float("nan"), -0.0, 0.0, -127.0, 127.0, -1e-7, 1e-7],
        dtype=x.dtype, device=x.device,
    )
    rows[0, : special.numel()] = special
    rows[-1, : special.numel()] = special
    x.requires_grad_(True)
    actual = bitnet_input(x, True)
    expected = _old_bitnet_input(x, True)
    assert _bitwise_equal(actual, expected)
    actual.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float32, torch.float64], ids=["bf16", "fp32", "fp64"]
)
def test_e8m0_linear_multitile_matches_old_forward(dtype):
    torch.manual_seed(1706)
    in_features, out_features = 4096, 256  # rows = 128, so two output tiles
    linear = E8M0Linear(in_features, out_features, bias=True).to(dtype=dtype)
    linear.blocks.copy_(torch.randint(0, 256, linear.blocks.shape, dtype=torch.int32).to(torch.uint8))
    with torch.no_grad():
        linear.bias.copy_(torch.randn(out_features).to(dtype))
    scales = torch.randint(120, 135, (out_features, in_features // 32), dtype=torch.int32).to(torch.uint8)
    linear.set_scales(scales, device=torch.device("cpu"))
    x = torch.randn((3, 7, in_features)).to(dtype)
    actual = linear(x)
    expected = _old_e8m0_forward(linear, x)
    assert _bitwise_equal_allow_grad(actual, expected)


def test_e8m0_linear_fp64_accumulation_multitile_matches_old_forward():
    torch.manual_seed(1707)
    in_features, out_features = 4096, 256
    linear = E8M0Linear(in_features, out_features, bias=True)
    linear.blocks.zero_()
    linear.blocks[..., 0] = 0xE7  # +6.0
    with torch.no_grad():
        linear.bias.zero_()
    scales = torch.full((out_features, in_features // 32), 120, dtype=torch.uint8)
    scales[0, 0] = 254  # forces FP64 accumulation
    linear.set_scales(scales, device=torch.device("cpu"))
    x = torch.zeros((2, in_features), dtype=torch.float32)
    x[:, 0] = 2.0**-128
    actual = linear(x)
    expected = _old_e8m0_forward(linear, x)
    assert _bitwise_equal_allow_grad(actual, expected)


def test_e8m0_linear_multitile_grad_matches_old_forward():
    torch.manual_seed(1708)
    linear = E8M0Linear(4096, 1088, bias=True)  # 9 output tiles crosses the 4-tile staging group
    linear.blocks.copy_(torch.randint(0, 256, linear.blocks.shape, dtype=torch.int32).to(torch.uint8))
    with torch.no_grad():
        linear.bias.copy_(torch.randn(1088))
    scales = torch.randint(120, 135, (1088, 128), dtype=torch.int32).to(torch.uint8)
    linear.set_scales(scales, device=torch.device("cpu"))
    x = torch.randn((2, 4096), requires_grad=True)
    actual = linear(x)
    expected = _old_e8m0_forward(linear, x)
    actual.square().sum().backward()
    actual_x_grad = x.grad.clone()
    actual_bias_grad = linear.bias.grad.clone()
    x.grad = None
    linear.bias.grad = None
    expected = _old_e8m0_forward(linear, x)
    expected.square().sum().backward()
    assert torch.equal(actual_x_grad, x.grad)
    assert torch.equal(actual_bias_grad, linear.bias.grad)


@pytest.mark.parametrize(("device", "dtype"), [(d, t) for d in DEVICES for t in (torch.float32, torch.bfloat16)])
@pytest.mark.parametrize(
    "fmt", ["gptq", "gptq_v2"],
)
def test_gptq_linear_chunked_and_grouped_forward_matches_old(device, dtype, fmt):
    torch.manual_seed(1708)
    in_features, out_features, group_size = 4096, 2304, 128  # 9 output tiles > 8-tile group
    layer = GPTQLinear(in_features, out_features, group_size, False, checkpoint_format=fmt).to(device)
    generator = torch.Generator(device=device).manual_seed(1708)
    layer.qweight.copy_(torch.randint(0, 2**31 - 1, layer.qweight.shape, generator=generator, device=device, dtype=torch.int32))
    layer.qzeros.copy_(torch.randint(0, 2**31 - 1, layer.qzeros.shape, generator=generator, device=device))
    layer.scales.copy_((torch.randn(layer.scales.shape, generator=generator, device=device) * 0.01).to(torch.float32))
    x = torch.randn((2, 3, in_features), generator=generator, device=torch.device(device), dtype=dtype)
    with torch.inference_mode():
        actual = layer(x)
        expected = _old_gptq_forward(layer, x)
    assert _bitwise_equal_allow_grad(actual, expected)


def test_gptq_linear_forward_and_grad_match_old_reference():
    torch.manual_seed(1709)
    layer = GPTQLinear(1024, 9216, 128, True, checkpoint_format="gptq_v2")  # 9 tiles > 8-tile group
    layer.qweight.copy_(torch.randint(0, 2**31 - 1, layer.qweight.shape, dtype=torch.int32))
    layer.qzeros.copy_(torch.randint(0, 2**31 - 1, layer.qzeros.shape, dtype=torch.int32))
    layer.scales.copy_(torch.randn(layer.scales.shape) * 0.05)
    with torch.no_grad():
        layer.bias.copy_(torch.randn(layer.bias.shape))
    x = torch.randn((2, 1024), dtype=torch.float32, requires_grad=True)
    actual = layer(x)
    expected = _old_gptq_forward(layer, x)
    assert _bitwise_equal_allow_grad(actual, expected)
    actual.square().sum().backward()
    actual_grad = x.grad.clone()
    actual_bias_grad = layer.bias.grad.clone()
    x.grad = None
    layer.bias.grad = None
    expected = _old_gptq_forward(layer, x)
    expected.square().sum().backward()
    assert torch.equal(actual_grad, x.grad)
    assert torch.equal(actual_bias_grad, layer.bias.grad)


@pytest.mark.parametrize(
    ("shape", "width"),
    [((1, 8), 8), ((3, 16), 16), ((2, 3, 40), 40), ((0, 16), 16)],
)
def test_pack_last_matches_old_formula_without_mutating_codes(shape, width):
    torch.manual_seed(1710)
    codes = torch.randint(0, 16, (*shape[:-1], width), dtype=torch.int64)
    before = codes.clone()
    actual = _pack_last(codes)
    expected = _old_pack_last(codes)
    assert torch.equal(actual, expected)
    assert torch.equal(codes, before)
    assert torch.equal(_unpack_last(actual), codes.to(torch.int32))
    with pytest.raises(ValueError, match="divisible by eight"):
        _pack_last(torch.zeros((1, 12), dtype=torch.int32))


def test_quantize_gptq_weight_matches_packing_reference_and_rejects_nonfinite():
    torch.manual_seed(1711)
    weight = torch.randn((256, 512), dtype=torch.bfloat16)
    for fmt in ("gptq", "gptq_v2"):
        packed = quantize_gptq_weight(weight, group_size=128, checkpoint_format=fmt)
        for tensor in packed.values():
            assert tensor.is_contiguous()
        groups = weight.reshape(-1, 128)
        codes, scales, zeros = _quantize_affine_groups(groups, 4)
        assert torch.isfinite(groups).all() and torch.isfinite((codes - zeros) * scales).all()
        zeros_out = zeros.reshape(256, -1).T.int()
        if fmt == "gptq":
            zeros_out = (zeros_out - 1) & 15
        assert torch.equal(packed["qweight"], _old_pack_last(codes.reshape_as(weight)).T.contiguous())
        assert torch.equal(packed["qzeros"], _old_pack_last(zeros_out))
        assert torch.equal(packed["scales"], scales.reshape(256, -1).T.contiguous())
    bad = weight.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        quantize_gptq_weight(bad, group_size=128)
    overflow = torch.full((256, 512), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    overflow[0, 0] = -torch.finfo(torch.bfloat16).max
    overflow[0, 1] = torch.finfo(torch.bfloat16).max
    packed = quantize_gptq_weight(overflow, group_size=128, checkpoint_format="gptq_v2")
    assert packed["scales"].isfinite().all()


def test_fixed_row_projection_cuda_matches_old_and_gradient():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(1712)
    weight = torch.randn((16, 16), generator=generator, device=device, dtype=torch.bfloat16)
    x = torch.randn((2, 9, 16), generator=generator, device=device, dtype=torch.bfloat16).requires_grad_(True)
    def project(block):
        return block @ weight.T

    actual = fixed_row_projection(x, project, 8)
    expected = _old_fixed_row_projection(x, project, 8)
    assert _bitwise_equal_allow_grad(actual, expected)
    actual.square().sum().backward()
    actual_grad = x.grad.clone()
    x.grad = None
    expected = _old_fixed_row_projection(x, project, 8)
    expected.square().sum().backward()
    assert torch.equal(actual_grad, x.grad)


@pytest.mark.parametrize("device", DEVICES)
def test_decode_e2m1_rows_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1713)
    weight = torch.randint(
        0, 256, (4096, 2048), generator=generator, device=device, dtype=torch.int32
    ).to(torch.uint8)
    scale = torch.rand((4096, 128), generator=generator, device=device) + 0.1
    peak = _measure_peak_mib(
        torch.device(device),
        lambda: decode_e2m1_rows(weight, scale, torch.bfloat16),
        (weight, scale),
    )
    assert peak < 100, f"{device} decode_e2m1_rows peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_decode_weight_fp8_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1714)
    weight = torch.randn(
        (4096, 4096), generator=generator, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    scale = torch.rand((128, 128), generator=generator, device=device) + 0.1
    peak = _measure_peak_mib(
        torch.device(device),
        lambda: decode_weight(weight, scale, fp4=False, dtype=torch.bfloat16),
        (weight, scale),
    )
    assert peak < 100, f"{device} decode_weight fp8 peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_decode_mxfp8_rows_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1715)
    weight = torch.randn(
        (4096, 4096), generator=generator, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    scale = torch.randint(
        120, 135, (4096, 128), generator=generator, device=device, dtype=torch.int32
    ).to(torch.uint8)
    peak = _measure_peak_mib(
        torch.device(device),
        lambda: decode_mxfp8_rows(weight, scale, torch.bfloat16),
        (weight, scale),
    )
    assert peak < 80, f"{device} decode_mxfp8_rows peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_nearest_e2m1_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1716)
    values = torch.randn(
        (4096, 4096), generator=generator, device=device, dtype=torch.float32
    ) * 4
    peak = _measure_peak_mib(torch.device(device), lambda: nearest_e2m1(values), (values,))
    assert peak < 96, f"{device} nearest_e2m1 peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_ternary_weights_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1718)
    weight = torch.randn(
        (4096, 4096), generator=generator, device=torch.device(device), dtype=torch.bfloat16
    )
    peak = _measure_peak_mib(torch.device(device), lambda: ternary_weights(weight), (weight,))
    assert peak < 48, f"{device} ternary_weights peak {peak:.1f} MiB"
    if weight.is_cuda:
        torch.cuda.synchronize(weight.device)
        baseline = torch.cuda.memory_allocated(weight.device)
        torch.cuda.reset_peak_memory_stats(weight.device)
        result = ternary_weights(weight)
        torch.cuda.synchronize(weight.device)
        peak = (torch.cuda.max_memory_allocated(weight.device) - baseline) / MIB
        assert result.shape == weight.shape
        assert peak < 48, f"{device} ternary_weights allocator peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_bitnet_input_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1719)
    x = torch.randn(
        (1, 2048, 4096), generator=generator, device=torch.device(device), dtype=torch.bfloat16
    )
    peak = _measure_peak_mib(torch.device(device), lambda: bitnet_input(x, True), (x,))
    assert peak < 56, f"{device} bitnet_input peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_bitnet_input_prefill_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1719)
    x = torch.randn(
        (1, 8192, 2048), generator=generator, device=torch.device(device), dtype=torch.bfloat16
    )
    peak = _measure_peak_mib(torch.device(device), lambda: bitnet_input(x, True), (x,))
    assert peak < 80, f"{device} bitnet_input prefill peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_gptq_weight_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1721)
    weight = torch.randn(
        (2048, 4096), generator=generator, device=torch.device(device), dtype=torch.bfloat16
    )
    peak = _measure_peak_mib(
        torch.device(device),
        lambda: quantize_gptq_weight(weight, group_size=128, checkpoint_format="gptq_v2"),
        (weight,),
    )
    assert peak < 52, f"{device} quantize_gptq_weight peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_gptq_weight_wide_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1722)
    weight = torch.randn(
        (8192, 2048), generator=generator, device=torch.device(device), dtype=torch.bfloat16
    )
    peak = _measure_peak_mib(
        torch.device(device),
        lambda: quantize_gptq_weight(weight, group_size=128, checkpoint_format="gptq_v2"),
        (weight,),
    )
    assert peak < 70, f"{device} quantize_gptq_weight wide peak {peak:.1f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_gptq_weight_very_wide_bounds_scratch(device):
    generator = torch.Generator(device=device).manual_seed(1724)
    weight = torch.randn(
        (14336, 4096), generator=generator, device=torch.device(device), dtype=torch.bfloat16
    )
    peak = _measure_peak_mib(
        torch.device(device),
        lambda: quantize_gptq_weight(weight, group_size=128, checkpoint_format="gptq_v2"),
        (weight,),
    )
    assert peak < 135, f"{device} quantize_gptq_weight very wide peak {peak:.1f} MiB"


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"]
)
def test_quantize_gptq_weight_uint8_codes_match_float_codes(dtype):
    torch.manual_seed(1725)
    weight = torch.randn((512, 1024), dtype=dtype)
    packed = quantize_gptq_weight(weight, group_size=128, checkpoint_format="gptq_v2")
    codes, scales, zeros = _quantize_affine_groups(weight.reshape(-1, 128), 4)
    zeros = zeros.reshape(512, -1).T.int()
    assert torch.equal(packed["qweight"], _old_pack_last(codes.reshape_as(weight)).T.contiguous())
    assert torch.equal(packed["qzeros"], _old_pack_last(zeros))
    assert torch.equal(packed["scales"], scales.reshape(512, -1).T.contiguous())


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_gptq_weight_large_tiles_match_reference_and_reject_nonfinite(device):
    generator = torch.Generator(device=device).manual_seed(1723)
    weight = torch.randn(
        (8192, 2048), generator=generator, device=torch.device(device), dtype=torch.bfloat16
    )
    packed = quantize_gptq_weight(weight, group_size=128, checkpoint_format="gptq_v2")
    codes, scales, zeros = _quantize_affine_groups(weight.reshape(-1, 128), 4)
    zeros = zeros.reshape(8192, -1).T.int()
    assert torch.equal(packed["qweight"], _old_pack_last(codes.reshape_as(weight)).T.contiguous())
    assert torch.equal(packed["qzeros"], _old_pack_last(zeros))
    assert torch.equal(packed["scales"], scales.reshape(8192, -1).T.contiguous())
    for row, value in ((6000, float("nan")), (8191, float("inf")), (0, -float("inf"))):
        bad = weight.clone()
        bad[row, 7] = value
        with pytest.raises(ValueError, match="finite"):
            quantize_gptq_weight(bad, group_size=128, checkpoint_format="gptq_v2")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak-memory test")
def test_e8m0_linear_bounds_cuda_scratch():
    torch.manual_seed(1717)
    linear = E8M0Linear(4096, 4096, bias=True).to(device="cuda", dtype=torch.bfloat16)
    linear.blocks.copy_(
        torch.randint(0, 256, linear.blocks.shape, dtype=torch.int32, device="cuda").to(torch.uint8)
    )
    with torch.no_grad():
        linear.bias.copy_(torch.randn(4096, device="cuda", dtype=torch.bfloat16))
    scales = torch.randint(120, 135, (4096, 128), device="cuda", dtype=torch.int32).to(torch.uint8)
    linear.set_scales(scales, device=torch.device("cuda"))
    x = torch.randn((2048, 4096), device="cuda", dtype=torch.bfloat16)

    def run():
        with torch.inference_mode():
            return linear(x)

    peak = _measure_peak_mib(
        torch.device("cuda"), run, (linear.blocks, linear.scales, linear.bias, x)
    )
    assert peak < 60, f"E8M0Linear inference peak {peak:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak-memory test")
@pytest.mark.parametrize(
    ("rows", "limit"),
    [(2048, 67), (8192, 240)],
    ids=["m2048", "m8192"],
)
def test_gptq_linear_forward_bounds_cuda_scratch(rows, limit):
    torch.manual_seed(1720)
    layer = GPTQLinear(4096, 14336, 128, False, checkpoint_format="gptq_v2").to("cuda")
    layer.qweight.copy_(
        torch.randint(0, 2**31 - 1, layer.qweight.shape, dtype=torch.int32, device="cuda")
    )
    layer.qzeros.copy_(
        torch.randint(0, 2**31 - 1, layer.qzeros.shape, dtype=torch.int32, device="cuda")
    )
    layer.scales.copy_(torch.randn(layer.scales.shape, device="cuda") * 0.01)
    x = torch.randn((rows, 4096), device="cpu", dtype=torch.bfloat16).to("cuda")
    peak = _measure_peak_mib(
        torch.device("cuda"),
        lambda: layer(x),
        (layer.qweight, layer.qzeros, layer.scales, layer.g_idx, x),
    )
    assert peak < limit, f"GPTQLinear M={rows} peak {peak:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak-memory test")
def test_gptq_linear_row_tiled_forward_bounds_cuda_scratch():
    torch.manual_seed(1727)
    layer = GPTQLinear(
        1024, 9216, 128, False, checkpoint_format="gptq_v2", row_tile_size=8
    ).to("cuda")
    layer.qweight.copy_(
        torch.randint(0, 2**31 - 1, layer.qweight.shape, dtype=torch.int32, device="cuda")
    )
    layer.qzeros.copy_(
        torch.randint(0, 2**31 - 1, layer.qzeros.shape, dtype=torch.int32, device="cuda")
    )
    layer.scales.copy_(torch.randn(layer.scales.shape, device="cuda") * 0.01)
    x = torch.randn((512, 1024), device="cuda", dtype=torch.bfloat16)
    peak = _measure_peak_mib(
        torch.device("cuda"),
        lambda: layer(x),
        (layer.qweight, layer.qzeros, layer.scales, layer.g_idx, x),
    )
    assert peak < 20, f"GPTQLinear row-tile peak {peak:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA row-tiled projection")
def test_gptq_linear_row_tiled_forward_matches_old():
    torch.manual_seed(1726)
    layer = GPTQLinear(1024, 1088, 128, True, checkpoint_format="gptq_v2", row_tile_size=8).to("cuda")
    layer.qweight.copy_(
        torch.randint(0, 2**31 - 1, layer.qweight.shape, dtype=torch.int32, device="cuda")
    )
    layer.qzeros.copy_(
        torch.randint(0, 2**31 - 1, layer.qzeros.shape, dtype=torch.int32, device="cuda")
    )
    layer.scales.copy_(torch.randn(layer.scales.shape, device="cuda") * 0.01)
    with torch.no_grad():
        layer.bias.copy_(torch.randn(layer.bias.shape, device="cuda"))
    x = torch.randn((2, 9, 1024), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        actual = layer(x)
        expected = _old_gptq_forward(layer, x)
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_gptq_linear_empty_rows_and_columns(device):
    layer = GPTQLinear(64, 16, 32, False, checkpoint_format="gptq").to(device)
    x = torch.empty((0, 64), dtype=torch.float32, device=device)
    output = layer(x)
    assert output.shape == (0, 16) and output.dtype == x.dtype
    empty_layer = GPTQLinear(64, 0, 32, False).to(device)
    output = empty_layer(torch.zeros((2, 64), dtype=torch.float32, device=device))
    assert output.shape == (2, 0) and output.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad_shape", [(2, 63), (2, 65), ()])
def test_gptq_linear_zero_outputs_rejects_mismatched_input_width(device, bad_shape):
    layer = GPTQLinear(64, 0, 32, True).to(device)
    x = torch.ones(bad_shape, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="64"):
        layer(x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bias,bias_requires_grad", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("x_requires_grad", [False, True])
def test_gptq_linear_zero_outputs_preserves_autograd(device, bias, bias_requires_grad, x_requires_grad):
    layer = GPTQLinear(64, 0, 32, bias).to(device)
    if bias:
        layer.bias.requires_grad_(bias_requires_grad)
    x = torch.ones((2, 64), dtype=torch.float32, device=device, requires_grad=x_requires_grad)
    y = layer(x)
    assert y.shape == (2, 0) and y.dtype == x.dtype and y.device == x.device
    expects_grad = x_requires_grad or bias_requires_grad
    assert y.requires_grad is expects_grad
    if expects_grad:
        y.sum().backward()
    if x_requires_grad:
        assert x.grad is not None and x.grad.shape == x.shape and torch.equal(x.grad, torch.zeros_like(x))
    else:
        assert x.grad is None
    if bias_requires_grad:
        assert (
            layer.bias.grad is not None
            and layer.bias.grad.shape == (0,)
            and layer.bias.grad.dtype == layer.bias.dtype
            and layer.bias.grad.device == layer.bias.device
        )
    elif bias:
        assert layer.bias.grad is None

    with torch.no_grad():
        detached = layer(x)
    assert not detached.requires_grad and detached.shape == (2, 0)
    with torch.inference_mode():
        inferred = layer(x)
    assert not inferred.requires_grad and inferred.shape == (2, 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_gptq_linear_zero_outputs_edge_dtypes_and_zero_shapes(device, dtype):
    layer = GPTQLinear(64, 0, 32, True).to(device)
    x = torch.ones((0, 64), dtype=dtype, device=device, requires_grad=True)
    y = layer(x)
    assert y.shape == (0, 0) and y.dtype == dtype and y.requires_grad
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == (0, 64) and x.grad.dtype == dtype
    assert layer.bias.grad is not None and layer.bias.grad.shape == (0,) and layer.bias.grad.dtype == torch.float32

    zero_in = GPTQLinear(0, 0, 32, True).to(device)
    xz = torch.empty((2, 0), dtype=torch.float32, device=device, requires_grad=False)
    yz = zero_in(xz)
    assert yz.shape == (2, 0) and yz.requires_grad
    yz.sum().backward()
    assert zero_in.bias.grad is not None and zero_in.bias.grad.shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device mismatch check")
def test_gptq_linear_zero_outputs_rejects_device_mismatch():
    for bias in (False, True):
        layer = GPTQLinear(64, 0, 32, bias).cuda()
        x_cpu = torch.ones((2, 64), dtype=torch.float32, requires_grad=True)
        with pytest.raises(RuntimeError, match="same device"):
            layer(x_cpu)
        with torch.no_grad(), pytest.raises(RuntimeError, match="same device"):
            layer(x_cpu)


@pytest.mark.parametrize("device", DEVICES)
def test_gptq_linear_zero_outputs_under_autocast_needs_no_activation_scratch(device):
    layer = GPTQLinear(64, 0, 32, True).to(device)
    x = torch.ones((2, 128, 64), device=device, dtype=torch.float32).transpose(0, 1).requires_grad_()
    probe = _LiveBytesProbe(ignore=(x, layer.g_idx))
    with torch.autocast(device), probe:
        y = layer(x)

    assert y.shape == (128, 2, 0) and y.dtype == x.dtype and y.device == x.device
    assert y.untyped_storage().nbytes() == 0
    assert probe.peak == 0, f"Zero-output forward allocated {probe.peak} scratch bytes"
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x), atol=0, rtol=0)
    torch.testing.assert_close(layer.bias.grad, torch.zeros_like(layer.bias), atol=0, rtol=0)


@pytest.mark.parametrize("grad_enabled", [True, False])
@pytest.mark.parametrize("bias_requires_grad", [True, False])
def test_gptq_linear_zero_outputs_rejects_mismatched_bias_device(grad_enabled, bias_requires_grad):
    layer = GPTQLinear(64, 0, 32, True)
    layer.bias = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=bias_requires_grad)
    x = torch.ones(2, 64)
    with torch.set_grad_enabled(grad_enabled), pytest.raises(RuntimeError, match="same device"):
        layer(x)


def test_gptq_linear_zero_outputs_supports_meta_autograd():
    layer = GPTQLinear(64, 0, 32, True).to("meta")
    x = torch.empty((2, 3, 64), device="meta", dtype=torch.float16, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 3, 0) and y.dtype == x.dtype and y.device == x.device
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape and x.grad.is_meta
    assert layer.bias.grad is not None and layer.bias.grad.shape == (0,) and layer.bias.grad.is_meta


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 64), (2, 0, 64)], ids=["rows", "batched"])
@pytest.mark.parametrize(
    "trainable",
    [("x",), ("bias",), ("scales",), ("x", "bias", "scales")],
    ids=["input", "bias", "scales", "all"],
)
def test_gptq_linear_empty_rows_preserves_shape_and_autograd(device, shape, trainable, monkeypatch):
    layer = GPTQLinear(64, 16, 32, True, checkpoint_format="gptq_v2").to(device)
    layer.qweight.fill_(0x11111111)
    layer.qzeros.zero_()
    layer.scales.fill_(0.5).requires_grad_("scales" in trainable)
    layer.bias.requires_grad_("bias" in trainable)

    def reject_decode(*args, **kwargs):
        pytest.fail("empty GPTQ batch decoded weights")

    x = torch.empty(shape, dtype=torch.float16, device=device, requires_grad="x" in trainable)
    autocast_dtype = torch.float16 if device == "cuda" else torch.bfloat16
    with monkeypatch.context() as patch, torch.autocast(device, dtype=autocast_dtype):
        patch.setattr(layer, "_decode_tile", reject_decode)
        output = layer(x)
        with torch.no_grad():
            assert not layer(x).requires_grad
    assert output.shape == (*shape[:-1], 16)
    assert output.dtype == x.dtype and output.device == x.device
    assert output.requires_grad
    output.sum().backward()
    for name, operand in (("x", x), ("bias", layer.bias), ("scales", layer.scales)):
        if name in trainable:
            assert operand.grad is not None, f"missing gradient for {name}"
            torch.testing.assert_close(operand.grad, torch.zeros_like(operand), atol=0, rtol=0)
        else:
            assert operand.grad is None

    control = torch.ones((2, 64), dtype=x.dtype, device=device)
    control_output = layer(control)
    expected = torch.full((2, 16), 32.0, dtype=x.dtype, device=device)
    torch.testing.assert_close(control_output, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_gptq_linear_empty_rows_validates_input_width(device):
    layer = GPTQLinear(64, 16, 32, True, checkpoint_format="gptq_v2").to(device)
    x = torch.empty((0, 63), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="64"):
        layer(x)
    x = torch.empty((2, 0, 65), dtype=torch.float32, device=device, requires_grad=True)
    with pytest.raises(ValueError, match="64"):
        layer(x)


@pytest.mark.parametrize("device", DEVICES)
def test_gptq_linear_empty_rows_rejects_integer_activations(device):
    layer = GPTQLinear(64, 16, 32, False).to(device)
    with pytest.raises(TypeError, match="floating point"):
        layer(torch.empty((0, 64), dtype=torch.int64, device=device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [0, 2])
def test_gptq_linear_empty_rows_rejects_zero_input_width(device, rows):
    layer = GPTQLinear(0, 16, 32, False).to(device)
    with pytest.raises(ValueError, match="positive input width"):
        layer(torch.empty((rows, 0), device=device))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device mismatch check")
def test_gptq_linear_empty_rows_validates_device():
    layer = GPTQLinear(64, 16, 32, True, checkpoint_format="gptq_v2").cuda()
    x = torch.empty((0, 64), dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError, match="same device"):
        layer(x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, 512), (2, 0, 512)], ids=["rows", "batched"])
def test_gptq_linear_empty_rows_bounds_scratch(device, shape):
    layer = GPTQLinear(512, 4096, 128, True, checkpoint_format="gptq_v2").to(device)
    layer.qweight.zero_()
    layer.qzeros.zero_()
    layer.scales.fill_(1)
    x = torch.empty(shape, dtype=torch.float32, device=device)

    def run():
        with torch.no_grad():
            return layer(x)

    peak = _measure_peak_mib(
        torch.device(device),
        run,
        (layer.qweight, layer.qzeros, layer.scales, layer.g_idx, x),
    )
    assert peak < 0.1, f"{device} empty-row GPTQLinear peak {peak:.1f} MiB"
