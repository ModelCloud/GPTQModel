# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone and integrated AWQ decode dtypes agree on mixed precision.

The standalone ``awq_linear`` path used to choose its decode dtype from the
stored scale dtype alone. The integrated ``AwqTorchLinear`` path considered
the activation dtype and its range, but narrowed scales whose values did not
round-trip exactly. Both paths must make the same decision for a given packed
checkpoint and activation dtype.
"""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel_torch.awq import awq_decode_dtype, awq_linear
from gptqmodel_torch.llama import _AWQLinear


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def _pack_int4(codes: torch.Tensor) -> torch.Tensor:
    """Pack ``[rows, columns]`` INT4 codes in the classic AWQ lane order."""
    assert codes.shape[1] % 8 == 0
    packed = torch.zeros(
        (codes.shape[0], codes.shape[1] // 8), dtype=torch.int32, device=codes.device
    )
    for column in range(codes.shape[1] // 8):
        for lane, source in enumerate(_AWQ_ORDER):
            packed[:, column] |= (
                codes[:, column * 8 + source].to(torch.int32) & 15
            ) << (4 * lane)
    return packed


def _unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Independent INT4 unpacker used by the FP64 oracle."""
    rows, words = packed.shape
    codes = torch.empty((rows, words * 8), dtype=torch.int32, device=packed.device)
    for column in range(words):
        word = packed[:, column]
        for lane, source in enumerate(_AWQ_ORDER):
            codes[:, column * 8 + source] = (word >> (4 * lane)) & 15
    return codes


def _fixture(
    *, scale, scale_dtype, code=15, zero=0, in_features=32, out_features=16, group_size=32
):
    groups = in_features // group_size
    codes = torch.full((in_features, out_features), code, dtype=torch.int32)
    zeros = torch.full((groups, out_features), zero, dtype=torch.int32)
    scales = torch.full((groups, out_features), scale, dtype=scale_dtype)
    return _pack_int4(codes), _pack_int4(zeros), scales


def _exact_in(scales: torch.Tensor, dtype: torch.dtype) -> bool:
    return torch.equal(scales.to(dtype).to(scales.dtype), scales)


def _fits(scales: torch.Tensor, bits: int, dtype: torch.dtype) -> bool:
    span = (1 << bits) - 1
    converted = scales.to(dtype)
    return bool(
        (
            converted.isfinite()
            & (converted * span).isfinite()
            & ~((scales.abs() > 0) & (converted == 0))
        ).all()
    )


def _expected_decode_dtype(
    scales: torch.Tensor, bits: int, activation_dtype: torch.dtype
) -> torch.dtype:
    """Independent oracle for the mixed-precision decode-dtype rule."""
    if scales.dtype == torch.float64 or activation_dtype == torch.float64:
        return torch.float64
    if activation_dtype == torch.float32:
        candidate = torch.float32
    elif activation_dtype in (torch.float16, torch.bfloat16):
        candidate = activation_dtype if _exact_in(scales, activation_dtype) else torch.float32
    else:
        candidate = activation_dtype
    if candidate == torch.float64 or _fits(scales, bits, candidate):
        return candidate
    if candidate == torch.float32:
        return torch.float64
    return torch.float32 if _fits(scales, bits, torch.float32) else torch.float64


def _integrated(qweight, qzeros, scales, *, bits=4, group_size=32, in_features=32, out_features=16):
    module = AwqTorchLinear(
        bits=bits,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        dtype=torch.float16,
        register_buffers=True,
    )
    module.register_buffer("qweight", qweight.clone())
    module.register_buffer("qzeros", qzeros.clone())
    module.register_buffer("scales", scales.clone())
    module.bias = None
    module.post_init()
    return module.eval()


_CASES = [
    ("bf16-scale-fp16-activation-exact", 0.1, torch.bfloat16, torch.float16, torch.float16),
    (
        "bf16-scale-fp16-activation-inexact",
        2.0**-20 * (1.0 + 2.0**-7),
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ),
    ("fp16-scale-bf16-activation-inexact", 0.1, torch.float16, torch.bfloat16, torch.float32),
    ("fp16-scale-fp32-activation", 0.1, torch.float16, torch.float32, torch.float32),
    ("bf16-scale-fp32-activation", 0.1, torch.bfloat16, torch.float32, torch.float32),
    (
        "fp32-lossy-scale-fp16-activation",
        1.0 + 2.0**-12,
        torch.float32,
        torch.float16,
        torch.float32,
    ),
    (
        "fp32-exact-scale-fp16-activation",
        1.0 + 2.0**-10,
        torch.float32,
        torch.float16,
        torch.float16,
    ),
    (
        "fp32-lossy-scale-bf16-activation",
        1.0 + 2.0**-12,
        torch.float32,
        torch.bfloat16,
        torch.float32,
    ),
    ("fp32-exact-scale-bf16-activation", 0.5, torch.float32, torch.bfloat16, torch.bfloat16),
    ("fp16-scale-range-overflow", 8192.0, torch.float16, torch.float16, torch.float32),
    ("bf16-scale-past-fp32", 1e38, torch.bfloat16, torch.bfloat16, torch.float64),
]
_CASE_IDS = [case[0] for case in _CASES]


@pytest.mark.parametrize("device", _DEVICES, ids=str)
@pytest.mark.parametrize(
    "label,scale,scale_dtype,activation_dtype,expected", _CASES, ids=_CASE_IDS
)
def test_standalone_and_integrated_select_the_same_decode_dtype(
    device, label, scale, scale_dtype, activation_dtype, expected
):
    qweight, qzeros, scales = _fixture(scale=scale, scale_dtype=scale_dtype)
    scales = scales.to(device)
    assert _expected_decode_dtype(scales, 4, activation_dtype) is expected, label

    standalone = awq_decode_dtype(scales, 4, activation_dtype=activation_dtype)
    integrated = _integrated(
        qweight.to(device), qzeros.to(device), scales
    )._decode_dtype_for_activation(activation_dtype)
    assert standalone is expected, label
    assert integrated is expected, label


@pytest.mark.parametrize("device", _DEVICES, ids=str)
@pytest.mark.parametrize(
    "label,scale,scale_dtype,activation_dtype,expected", _CASES, ids=_CASE_IDS
)
def test_awq_linear_default_decode_uses_the_activation_aware_dtype(
    device, label, scale, scale_dtype, activation_dtype, expected
):
    qweight, qzeros, scales = _fixture(scale=scale, scale_dtype=scale_dtype)
    qweight, qzeros, scales = qweight.to(device), qzeros.to(device), scales.to(device)
    x = torch.ones((2, 32), dtype=activation_dtype, device=device)

    actual = awq_linear(x, qweight, qzeros, scales, bits=4, group_size=32)
    explicit = awq_linear(
        x, qweight, qzeros, scales, bits=4, group_size=32, decode_dtype=expected
    )
    torch.testing.assert_close(actual, explicit, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES, ids=str)
@pytest.mark.parametrize(
    "label,scale,scale_dtype,activation_dtype,expected",
    [
        ("fp16-scale-fp32-activation", 0.1, torch.float16, torch.float32, torch.float32),
        ("bf16-scale-fp16-activation", 0.1, torch.bfloat16, torch.float16, torch.float16),
    ],
)
def test_standalone_awq_linear_module_precomputes_the_activation_aware_decode(
    device, label, scale, scale_dtype, activation_dtype, expected
):
    qweight, qzeros, scales = _fixture(scale=scale, scale_dtype=scale_dtype)
    layer = _AWQLinear(32, 16, 32, False).to(device=device)
    layer.qweight.copy_(qweight.to(device))
    layer.qzeros.copy_(qzeros.to(device))
    layer.set_scales(scales, device=device)
    x = torch.ones((2, 32), dtype=activation_dtype, device=device)

    actual = layer(x)
    explicit = awq_linear(
        x,
        layer.qweight,
        layer.qzeros,
        layer.scales,
        bits=4,
        group_size=32,
        decode_dtype=expected,
    )
    torch.testing.assert_close(actual, explicit, rtol=0, atol=0)
    compiled = torch.compile(layer, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), explicit, rtol=0, atol=0)
    scale_only = awq_linear(
        x,
        layer.qweight,
        layer.qzeros,
        layer.scales,
        bits=4,
        group_size=32,
        decode_dtype=scales.dtype,
    )
    assert not torch.equal(actual, scale_only), label


@pytest.mark.parametrize("device", _DEVICES, ids=str)
def test_standalone_awq_linear_module_refreshes_on_state_dict_load(device):
    qweight, qzeros, scales = _fixture(scale=0.1, scale_dtype=torch.float16)
    layer = _AWQLinear(32, 16, 32, False).to(device=device)
    layer.load_state_dict(
        {
            "qweight": qweight.to(device),
            "qzeros": qzeros.to(device),
            "scales": scales.to(device),
        }
    )
    x = torch.ones((2, 32), dtype=torch.float32, device=device)

    actual = layer(x)
    explicit = awq_linear(
        x,
        layer.qweight,
        layer.qzeros,
        layer.scales,
        bits=4,
        group_size=32,
        decode_dtype=torch.float32,
    )
    torch.testing.assert_close(actual, explicit, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES, ids=str)
def test_standalone_awq_linear_module_refreshes_on_dtype_cast(device):
    qweight, qzeros, scales = _fixture(scale=0.1, scale_dtype=torch.float16)
    layer = _AWQLinear(32, 16, 32, False).to(device=device)
    layer.qweight.copy_(qweight.to(device))
    layer.qzeros.copy_(qzeros.to(device))
    layer.set_scales(scales, device=device)
    layer = layer.to(dtype=torch.bfloat16)
    x = torch.ones((2, 32), dtype=torch.float16, device=device)

    actual = layer(x)
    explicit = awq_linear(
        x,
        layer.qweight,
        layer.qzeros,
        layer.scales,
        bits=4,
        group_size=32,
        decode_dtype=torch.float16,
    )
    torch.testing.assert_close(actual, explicit, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES, ids=str)
@pytest.mark.parametrize(
    "scale,scale_dtype,activation_dtype",
    [
        (0.1, torch.float16, torch.float32),
        (0.1, torch.bfloat16, torch.float16),
        (1.0 + 2.0**-12, torch.float32, torch.float16),
    ],
)
def test_awq_linear_matches_the_independent_fp64_oracle(
    device, scale, scale_dtype, activation_dtype
):
    qweight, qzeros, scales = _fixture(scale=scale, scale_dtype=scale_dtype)
    qweight, qzeros, scales = qweight.to(device), qzeros.to(device), scales.to(device)
    torch.manual_seed(10465)
    x = torch.randn((3, 32), dtype=activation_dtype, device=device)

    codes = _unpack_int4(qweight).to(torch.float64)
    zeros = _unpack_int4(qzeros).to(torch.float64)
    group_scales = scales.to(torch.float64)
    groups = torch.arange(codes.shape[0], device=device) // 32
    weight = (codes - zeros[groups]) * group_scales[groups]
    expected = (x.to(torch.float64) @ weight).to(activation_dtype)

    actual = awq_linear(x, qweight, qzeros, scales, bits=4, group_size=32)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", _DEVICES, ids=str)
@pytest.mark.parametrize(
    "activation_dtype,ulp", [(torch.float32, 2.0**-12), (torch.float64, 2.0**-30)]
)
def test_integrated_awq_forward_keeps_wide_activations(device, activation_dtype, ulp):
    qweight, qzeros, scales = _fixture(scale=0.125, scale_dtype=torch.float16)
    qweight, qzeros, scales = qweight.to(device), qzeros.to(device), scales.to(device)
    module = _integrated(qweight, qzeros, scales)
    x = torch.tensor([[1.0] * 32, [1.0 + ulp] * 32], dtype=activation_dtype, device=device)
    expected = torch.tensor([[60.0] * 16, [60.0 * (1.0 + ulp)] * 16], dtype=x.dtype, device=device)

    standalone = awq_linear(x, qweight, qzeros, scales, bits=4, group_size=32)
    torch.testing.assert_close(standalone, expected, rtol=0, atol=0)
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
    with torch.autocast(device, dtype=torch.bfloat16):
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES, ids=str)
def test_standalone_awq_linear_rejects_post_forward_dtype_changes(device):
    qweight, qzeros, scales = _fixture(scale=0.125, scale_dtype=torch.bfloat16)
    layer = _AWQLinear(32, 16, 32, False).to(device=device)
    layer.qweight.copy_(qweight)
    layer.qzeros.copy_(qzeros)
    layer.set_scales(scales, device=device)
    x = torch.ones((1, 32), dtype=torch.float16, device=device)
    expected = torch.full((1, 16), 60.0, dtype=x.dtype, device=device)
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)

    with pytest.raises(RuntimeError, match="first called with"):
        layer(x.float())
    with pytest.raises(RuntimeError, match="Weight dtypes are frozen"):
        layer.float()
    with pytest.raises(RuntimeError, match="Weight dtypes are frozen"):
        layer.set_scales(scales.float(), device=device)
    with pytest.raises(RuntimeError, match="Weight dtypes are frozen"):
        layer.load_state_dict({"scales": scales.float()}, assign=True, strict=False)
    assert layer.scales.dtype is torch.bfloat16
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES, ids=str)
def test_standalone_awq_narrow_decode_keeps_fp64_bias(device):
    qweight, qzeros, scales = _fixture(scale=1.0, scale_dtype=torch.float32, code=1)
    qweight, qzeros, scales = qweight.to(device), qzeros.to(device), scales.to(device)
    x = torch.full((1, 32), 4096.0, dtype=torch.float16, device=device)
    bias = torch.full((16,), -(32 * 4096.0) + 2.0**-10, dtype=torch.float64, device=device)
    expected = torch.full((1, 16), 2.0**-10, dtype=x.dtype, device=device)

    assert awq_decode_dtype(scales, 4, activation_dtype=x.dtype) is torch.float16
    actual = awq_linear(x, qweight, qzeros, scales, bits=4, group_size=32, bias=bias)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
