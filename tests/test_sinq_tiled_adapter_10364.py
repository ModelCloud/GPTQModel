# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10364: tiled SINQ forwards must apply an attached adapter."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear


IN_FEATURES = 64
OUT_FEATURES = 32
DTYPE = torch.float16
COMPUTE_DTYPE = torch.float32


class CountingAddOne:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape), out.dtype, out.device))
        return out + 1


def _layer(
    *,
    codebook: str,
    tiling_mode: str,
    bias: bool,
    device: str,
    in_features: int = IN_FEATURES,
    out_features: int = OUT_FEATURES,
    code: int = 0,
    bias_dtype: torch.dtype = DTYPE,
) -> SinqLinear:
    layer = SinqLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        bias_dtype=bias_dtype,
        codebook=codebook,
        tiling_mode=tiling_mode,
        compile=False,
    ).to(device=device)
    with torch.no_grad():
        packed = torch.zeros_like(layer.qweight)
        for shift in range(0, 32, 4):
            packed |= code << shift
        layer.qweight.copy_(packed)
        layer.qzeros.zero_()
        layer.scales.fill_(1.0)
        if hasattr(layer, "sinq_zero"):
            layer.sinq_zero.zero_()
        layer.sinq_scale.fill_(1.0)
        if bias:
            layer.bias.fill_(0.25)
    layer.post_init()
    return layer.eval()


def _cancellation_adapter(
    *, in_features: int, out_features: int, device: str, weight: float = 2.0
) -> Lora:
    """Rank-1 LoRA that subtracts the scaled input column zero."""

    lora_a = torch.zeros((in_features, 1), dtype=DTYPE, device=device)
    lora_a[0, 0] = 1.0
    lora_b = torch.full((1, out_features), -weight, dtype=DTYPE, device=device)
    return Lora(rank=1, lora_A=lora_a, lora_B=lora_b)


DEVICE_PARAMS = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]


@pytest.mark.parametrize(
    "codebook,tiling_mode",
    [
        ("uniform", "1d"),
        ("nf4", "1d"),
        ("uniform", "2d"),
        ("nf4", "2d"),
    ],
)
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_forward_applies_attached_adapter_once(codebook, tiling_mode, device):
    layer = _layer(codebook=codebook, tiling_mode=tiling_mode, bias=True, device=device)
    x = torch.zeros((2, 3, IN_FEATURES), dtype=DTYPE, device=device)
    x[..., 0] = 2.0
    # Code zero is zero in the affine grid and -1 in NF4.
    expected_base = torch.full(
        (2, 3, OUT_FEATURES), 0.25 if codebook == "uniform" else -1.75, dtype=DTYPE, device=device
    )
    with torch.no_grad():
        base = layer(x)
    torch.testing.assert_close(base, expected_base, rtol=0, atol=0)

    adapter = CountingAddOne()
    layer.adapter = adapter
    out = layer(x)

    assert len(adapter.calls) == 1
    assert adapter.calls[0] == (
        (6, IN_FEATURES),
        (2, 3, OUT_FEATURES),
        COMPUTE_DTYPE,
        x.device,
    )
    torch.testing.assert_close(out, expected_base + 1, rtol=0, atol=0)


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
@pytest.mark.parametrize("first_column", [1024.0, 32768.0])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_tiled_adapter_preserves_bias_cancellation(device, tiling_mode, first_column):
    layer = _layer(
        codebook="uniform",
        tiling_mode=tiling_mode,
        bias=True,
        device=device,
        code=2,
    )
    layer.adapter = _cancellation_adapter(in_features=IN_FEATURES, out_features=OUT_FEATURES, device=device)
    x = torch.zeros((2, 3, IN_FEATURES), dtype=DTYPE, device=device, requires_grad=False)
    x[..., 0] = first_column
    with torch.no_grad():
        out = layer(x)

    expected = torch.full((2, 3, OUT_FEATURES), 0.25, dtype=DTYPE, device=x.device)
    assert out.dtype == DTYPE
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_requires_grad", [False, True])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tiled_adapter_preserves_bias_low_bits(device, dtype, bias_requires_grad, bias_dtype):
    layer = _layer(
        codebook="uniform", tiling_mode="2d", bias=True, device=device, code=2, bias_dtype=bias_dtype
    )
    layer.scales.fill_(256.0)
    layer.bias.requires_grad_(bias_requires_grad)
    layer.adapter = _cancellation_adapter(
        in_features=IN_FEATURES, out_features=OUT_FEATURES, device=device, weight=512.0
    )
    x = torch.zeros((2, 3, IN_FEATURES), dtype=dtype, device=device)
    x[..., 0] = 32768.0

    # The packed weight and LoRA terms are +2**24 and -2**24. Adding
    # bias in FP32 erases the 0.25 residual before those terms cancel.
    out = layer(x)
    expected = torch.full((2, 3, OUT_FEATURES), 0.25, dtype=dtype, device=device)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    if bias_requires_grad:
        out.sum().backward()
        torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, 6.0), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_tiled_adapter_handles_multiple_tiles_and_tail(device):
    in_features = 2048
    out_features = 640
    layer = _layer(
        codebook="uniform",
        tiling_mode="2d",
        bias=True,
        device=device,
        in_features=in_features,
        out_features=out_features,
        code=2,
    )
    tile = layer._decode_tile_cols()
    assert tile == 512
    assert out_features % tile != 0
    layer.adapter = _cancellation_adapter(in_features=in_features, out_features=out_features, device=device)
    x = torch.zeros((1, 2, in_features), dtype=DTYPE, device=device, requires_grad=False)
    x[..., 0] = 32768.0
    with torch.no_grad():
        out = layer(x)

    expected = torch.full((1, 2, out_features), 0.25, dtype=DTYPE, device=x.device)
    assert out.dtype == DTYPE
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_tiled_adapter_input_gradient(device):
    layer = _layer(
        codebook="uniform",
        tiling_mode="2d",
        bias=True,
        device=device,
        code=2,
    )
    layer.adapter = _cancellation_adapter(in_features=IN_FEATURES, out_features=OUT_FEATURES, device=device)
    x = torch.zeros((2, 3, IN_FEATURES), dtype=DTYPE, device=device, requires_grad=False)
    x[..., 0] = 1024.0
    x[..., 1] = 3.0
    x.requires_grad_(True)

    out = layer(x)
    assert out.dtype == DTYPE
    torch.testing.assert_close(
        out,
        torch.full((2, 3, OUT_FEATURES), 6.25, dtype=DTYPE, device=x.device),
        rtol=0,
        atol=0,
    )
    out.sum().backward()
    expected_grad = torch.zeros_like(x)
    expected_grad[..., 1:] = 2 * OUT_FEATURES
    torch.testing.assert_close(x.grad, expected_grad, rtol=0, atol=0)
