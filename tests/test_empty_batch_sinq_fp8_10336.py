# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10336: empty SINQ and FP8 batches must not decode the full weight."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.quantization import FORMAT


IN_FEATURES = 32
OUT_FEATURES = 32


def _layer(
    kind: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    bias: bool = False,
    in_features: int = IN_FEATURES,
    out_features: int = OUT_FEATURES,
    device: str | torch.device = "cpu",
    tiling_mode: str = "1d",
):
    if kind == "sinq":
        layer = SinqLinear(
            bits=4,
            group_size=32,
            desc_act=False,
            sym=False,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            format=FORMAT.SINQ,
            tiling_mode=tiling_mode,
            compile=False,
        ).to(device=device)
        layer.qweight.fill_(0x11111111)
        layer.qzeros.zero_()
        layer.scales.fill_(1.0)
        layer.sinq_scale.fill_(1.0)
        if bias:
            layer.bias.fill_(0.5)
        layer.post_init()
        return layer.eval()

    if kind == "fp8":
        layer = TorchFP8Linear(
            bits=8,
            group_size=-1,
            desc_act=False,
            sym=True,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            register_buffers=True,
            format="float8_e4m3fn",
            weight_scale_method="row",
        ).to(device=device)
        with torch.no_grad():
            layer.weight.fill_(1.0)
            layer.weight_scale_inv.fill_(1.0)
            if bias:
                layer.bias.fill_(0.5)
        layer.post_init()
        return layer.eval()

    raise AssertionError(f"unknown layer kind: {kind}")


def _assert_zero_grad(tensor: torch.Tensor) -> None:
    assert tensor.grad is not None
    assert tensor.grad.shape == tensor.shape
    assert torch.count_nonzero(tensor.grad.to(torch.float32)) == 0


@pytest.mark.parametrize("kind", ["sinq", "fp8"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [(0, IN_FEATURES), (2, 0, IN_FEATURES), (0, 3, IN_FEATURES), (2, 3, 0, IN_FEATURES)],
)
def test_empty_batch_skips_dense_decode(kind, dtype, shape):
    layer = _layer(kind, dtype=dtype)
    x = torch.empty(shape, dtype=dtype)

    with mock.patch.object(
        layer,
        "dequantize_weight",
        side_effect=AssertionError("decoded the full weight for an empty batch"),
    ) as decode:
        out = layer(x)

    assert decode.call_count == 0
    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == dtype
    assert out.device == x.device


def test_sinq_tiled_empty_batch_skips_decode():
    layer = _layer("sinq", tiling_mode="2d")
    x = torch.empty((0, IN_FEATURES), dtype=torch.bfloat16)

    with mock.patch.object(
        layer,
        "_decode_weight_tile",
        side_effect=AssertionError("decoded a weight tile for an empty batch"),
    ) as decode:
        out = layer(x)

    assert decode.call_count == 0
    assert out.shape == (0, OUT_FEATURES)
    assert out.dtype == torch.bfloat16


@pytest.mark.parametrize("kind", ["sinq", "fp8"])
@pytest.mark.parametrize("x_requires_grad", [True, False])
def test_empty_batch_keeps_operands_and_adapter_in_graph(kind, x_requires_grad):
    layer = _layer(kind, dtype=torch.float16, bias=True)
    if kind == "sinq":
        operands = [layer.scales, layer.sinq_scale, layer.bias]
    else:
        operands = [layer.weight, layer.weight_scale_inv, layer.bias]
    for operand in operands:
        operand.requires_grad_(True)

    lora_a = torch.ones(IN_FEATURES, 1, dtype=torch.float16, requires_grad=True)
    lora_b = torch.ones(1, OUT_FEATURES, dtype=torch.float16, requires_grad=True)
    layer.adapter = Lora(rank=1, lora_A=lora_a, lora_B=lora_b)
    x = torch.empty(
        (2, 0, IN_FEATURES),
        dtype=torch.float16,
        requires_grad=x_requires_grad,
    )

    with mock.patch.object(
        layer,
        "dequantize_weight",
        side_effect=AssertionError("decoded the full weight for an empty batch"),
    ) as decode:
        out = layer(x)

    assert decode.call_count == 0
    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.dtype == torch.float16
    assert out.requires_grad

    out.sum().backward()
    for operand in operands:
        _assert_zero_grad(operand)
    _assert_zero_grad(lora_a)
    _assert_zero_grad(lora_b)
    if x_requires_grad:
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.count_nonzero(x.grad) == 0
    else:
        assert x.grad is None


@pytest.mark.parametrize("kind", ["sinq", "fp8"])
def test_empty_batch_under_no_grad_has_no_graph(kind):
    layer = _layer(kind, dtype=torch.float16)
    if kind == "sinq":
        layer.scales.requires_grad_(True)
    else:
        layer.weight.requires_grad_(True)
    x = torch.empty((0, IN_FEATURES), dtype=torch.float16, requires_grad=True)

    with torch.no_grad():
        out = layer(x)

    assert out.shape == (0, OUT_FEATURES)
    assert not out.requires_grad


@pytest.mark.parametrize("kind", ["sinq", "fp8"])
@pytest.mark.parametrize("shape", [(0, IN_FEATURES + 1), (2, 0), (0, 0)])
def test_invalid_empty_shape_still_raises(kind, shape):
    layer = _layer(kind, dtype=torch.float16)

    with pytest.raises((RuntimeError, ValueError)):
        layer(torch.empty(shape, dtype=torch.float16))


@pytest.mark.parametrize("kind", ["sinq", "fp8"])
def test_nonempty_batch_still_decodes(kind):
    layer = _layer(kind, dtype=torch.bfloat16)
    x = torch.ones((2, IN_FEATURES), dtype=torch.bfloat16)

    with mock.patch.object(layer, "dequantize_weight", wraps=layer.dequantize_weight) as decode:
        out = layer(x)

    assert decode.call_count >= 1
    assert out.shape == (2, OUT_FEATURES)
    assert out.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("kind", ["sinq", "fp8"])
@pytest.mark.parametrize("in_features", [1024, 4096])
def test_empty_batch_allocates_no_weight_scratch(kind, in_features):
    device = torch.device("cuda", 0)
    layer = _layer(
        kind,
        in_features=in_features,
        out_features=in_features,
        device=device,
    )
    x = torch.empty((0, in_features), dtype=torch.bfloat16, device=device)

    with torch.no_grad():
        layer(x)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)

        out = layer(x)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - base

    assert out.shape == (0, in_features)
    assert peak < 1024 * 1024
