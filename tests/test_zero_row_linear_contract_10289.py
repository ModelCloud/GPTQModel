# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10289: zero-row quantized linears share width, allocation and gradient rules.

The empty-batch contract is owned by one shared helper: only zero leading rows
with the declared feature width skip the dense decode. A wrong width raises
before any decode or kernel launch, nonempty rows keep their normal dispatch,
and every trainable weight-side operand plus the adapter stays in the graph
with a shaped zero gradient.
"""

from __future__ import annotations

import contextlib
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear
from gptqmodel.quantization import FORMAT


IN_FEATURES = 32
OUT_FEATURES = 32

DTYPES = [torch.float16, torch.bfloat16]

BACKEND_DEVICES = [
    ("torch", "cpu"),
    pytest.param(
        "torch", "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
    ("awq", "cpu"),
    pytest.param(
        "awq", "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
    pytest.param(
        "triton", "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]


def _make_layer(
    kind: str,
    dtype: torch.dtype,
    device: str | torch.device,
    *,
    training: bool = True,
    in_features: int = IN_FEATURES,
    out_features: int = OUT_FEATURES,
):
    if kind == "torch":
        layer = TorchLinear(
            bits=4,
            group_size=32,
            sym=False,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=True,
            format=FORMAT.GPTQ_V2,
            compile=False,
        ).to(device=device, dtype=dtype)
        layer.qweight.fill_(0x11111111)
        layer.qzeros.zero_()
        layer.scales.fill_(1)
        layer.bias.fill_(0.5)
        layer.post_init()
        layer.train(training)
        return layer, "dequantize_weight"

    if kind == "awq":
        layer = AwqTorchLinear(
            bits=4,
            group_size=32,
            sym=False,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=True,
            dtype=dtype,
            register_buffers=True,
        ).to(device=device)
        layer.scales.fill_(1)
        layer.qweight.fill_(1)
        layer.qzeros.zero_()
        layer.bias.fill_(0.5)
        layer.post_init()
        layer.train(training)
        return layer, "_dequantize_weight_for_inference"

    if kind == "triton":
        pytest.importorskip("triton")
        layer = TritonV2Linear(
            bits=4,
            group_size=32,
            sym=False,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=True,
            format=FORMAT.GPTQ_V2,
            compile=False,
        ).to(device=device, dtype=dtype)
        layer.qweight.fill_(0x11111111)
        layer.qzeros.zero_()
        layer.scales.fill_(1)
        layer.bias.fill_(0.5)
        layer.post_init()
        layer.train(training)
        return layer, "dequantize_weight"

    raise AssertionError(f"unknown backend {kind}")


@pytest.mark.parametrize("kind,device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(0, IN_FEATURES), (2, 0, IN_FEATURES), (0, 3, IN_FEATURES)])
def test_valid_zero_rows_skip_decode_and_keep_shape(kind, device, dtype, shape):
    layer, decode_name = _make_layer(kind, dtype, device, training=False)
    x = torch.empty(shape, dtype=dtype, device=device)

    with mock.patch.object(
        layer,
        decode_name,
        side_effect=AssertionError("decoded a dense weight for zero rows"),
    ) as decode:
        out = layer(x)

    assert decode.call_count == 0
    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == dtype
    assert out.device.type == torch.device(device).type


class _CountingAdapter:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape), out.dtype, out.device))
        return out


@pytest.mark.parametrize("kind,device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(0, IN_FEATURES), (2, 0, IN_FEATURES)])
def test_zero_rows_apply_adapter_once(kind, device, dtype, shape):
    layer, decode_name = _make_layer(kind, dtype, device, training=False)
    adapter = _CountingAdapter()
    layer.adapter = adapter
    x = torch.empty(shape, dtype=dtype, device=device)

    with mock.patch.object(
        layer,
        decode_name,
        side_effect=AssertionError("decoded a dense weight for zero rows"),
    ):
        out = layer(x)

    assert len(adapter.calls) == 1
    flat_shape = (0, IN_FEATURES)
    out_shape = (0, OUT_FEATURES)
    assert adapter.calls[0] == (flat_shape, out_shape, dtype, x.device)
    assert out.shape == (*shape[:-1], OUT_FEATURES)


@pytest.mark.parametrize("kind,device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [(0, IN_FEATURES + 1), (2, 0), (0, 0), (2, 0, IN_FEATURES + 1)],
)
def test_zero_rows_wrong_width_raise_before_decode(kind, device, dtype, shape):
    layer, decode_name = _make_layer(kind, dtype, device, training=False)
    x = torch.empty(shape, dtype=dtype, device=device)

    with mock.patch.object(
        layer,
        decode_name,
        side_effect=AssertionError("decoded a dense weight for an invalid width"),
    ) as decode:
        with pytest.raises(RuntimeError, match="expected input width"):
            layer(x)

    assert decode.call_count == 0


@pytest.mark.parametrize("kind,device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_valid_row_keeps_normal_decode(kind, device, dtype):
    layer, decode_name = _make_layer(kind, dtype, device, training=True)
    x = torch.ones((1, IN_FEATURES), dtype=dtype, device=device)

    with mock.patch.object(
        layer, decode_name, wraps=getattr(layer, decode_name)
    ) as decode:
        out = layer(x)

    assert decode.call_count >= 1
    assert out.shape == (1, OUT_FEATURES)
    assert out.dtype == dtype
    assert out.device.type == torch.device(device).type


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tritonv2_eval_valid_row_keeps_normal_dispatch():
    pytest.importorskip("triton")
    layer, _ = _make_layer("triton", torch.float16, "cuda", training=False)
    x = torch.ones((1, IN_FEATURES), dtype=torch.float16, device="cuda")

    out = layer(x)

    assert out.shape == (1, OUT_FEATURES)
    assert out.dtype == torch.float16
    assert out.device.type == "cuda"
    assert torch.isfinite(out).all()


def _assert_matches_reference_grad(operand: torch.Tensor, reference: torch.Tensor) -> None:
    assert (operand.grad is not None) == (reference.grad is not None)
    if operand.grad is None:
        return
    assert operand.grad.shape == operand.shape
    assert reference.grad.shape == reference.shape
    assert torch.count_nonzero(operand.grad) == 0
    assert torch.count_nonzero(reference.grad) == 0


GRADIENT_CASES = [
    "scales_only",
    "bias_only",
    "scales_and_bias",
    "all_frozen",
    "trainable_input",
    "trainable_input_adapter",
    "frozen_input_adapter",
    "no_grad",
]


@pytest.mark.parametrize("case", GRADIENT_CASES)
@pytest.mark.parametrize("kind,device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_zero_row_gradient_contract(kind, device, dtype, case):
    layer, _ = _make_layer(
        kind, dtype, device, training=(kind != "triton") and case != "no_grad"
    )
    x_requires_grad = case in ("trainable_input", "trainable_input_adapter", "no_grad")
    scales_requires_grad = case in (
        "scales_only",
        "scales_and_bias",
        "trainable_input_adapter",
        "frozen_input_adapter",
        "no_grad",
    )
    bias_requires_grad = case in (
        "bias_only",
        "scales_and_bias",
        "trainable_input_adapter",
        "frozen_input_adapter",
        "no_grad",
    )
    with_adapter = case in (
        "trainable_input_adapter",
        "frozen_input_adapter",
        "no_grad",
    )

    layer.scales.requires_grad_(scales_requires_grad)
    layer.bias.requires_grad_(bias_requires_grad)
    x = torch.empty(
        (2, 0, IN_FEATURES),
        dtype=dtype,
        device=device,
        requires_grad=x_requires_grad,
    )
    lora_a = lora_b = None
    if with_adapter:
        lora_a = torch.ones(
            IN_FEATURES, 1, dtype=dtype, device=device, requires_grad=True
        )
        lora_b = torch.ones(
            1, OUT_FEATURES, dtype=dtype, device=device, requires_grad=True
        )
        layer.adapter = Lora(rank=1, lora_A=lora_a, lora_B=lora_b)

    reference_weight = torch.empty(
        (OUT_FEATURES, IN_FEATURES),
        dtype=dtype,
        device=device,
        requires_grad=scales_requires_grad,
    )
    reference_bias = torch.empty(
        OUT_FEATURES, dtype=dtype, device=device, requires_grad=bias_requires_grad
    )
    reference_x = torch.empty(
        (2, 0, IN_FEATURES),
        dtype=dtype,
        device=device,
        requires_grad=x_requires_grad,
    )
    ref_lora_a = ref_lora_b = None
    if with_adapter:
        ref_lora_a = torch.empty(
            IN_FEATURES, 1, dtype=dtype, device=device, requires_grad=True
        )
        ref_lora_b = torch.empty(
            1, OUT_FEATURES, dtype=dtype, device=device,
            requires_grad=True,
        )

    ctx = torch.no_grad() if case == "no_grad" else contextlib.nullcontext()
    with ctx:
        out = layer(x)
        reference = F.linear(reference_x, reference_weight, reference_bias)
        if with_adapter:
            update = (reference_x.reshape(-1, IN_FEATURES) @ ref_lora_a) @ ref_lora_b
            reference = reference + update.reshape(reference.shape)

    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.dtype == dtype
    assert out.device.type == torch.device(device).type
    assert out.requires_grad == reference.requires_grad

    if case == "no_grad" or not reference.requires_grad:
        assert not out.requires_grad
        for operand in (x, layer.scales, layer.bias, lora_a, lora_b):
            if operand is not None:
                assert operand.grad is None
        return

    out.sum().backward()
    reference.sum().backward()
    _assert_matches_reference_grad(x, reference_x)
    _assert_matches_reference_grad(layer.scales, reference_weight)
    _assert_matches_reference_grad(layer.bias, reference_bias)
    if with_adapter:
        _assert_matches_reference_grad(lora_a, ref_lora_a)
        _assert_matches_reference_grad(lora_b, ref_lora_b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["torch", "awq", "triton"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_batch_scratch_independent_of_weight_size(kind, dtype):
    device = torch.device("cuda", 0)
    peaks = {}
    for in_features in (1024, 4096):
        layer, _ = _make_layer(
            kind,
            dtype,
            device,
            training=False,
            in_features=in_features,
            out_features=in_features,
        )
        x = torch.empty((0, in_features), dtype=dtype, device=device)

        with torch.no_grad():
            layer(x)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)

        with torch.no_grad():
            out = layer(x)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - base
        peaks[in_features] = peak

        assert out.shape == (0, in_features)
        assert out.dtype == dtype
        assert out.device.type == "cuda"
        assert peak < 1024 * 1024, f"empty batch allocated {peak} bytes"

    assert abs(peaks[4096] - peaks[1024]) < 1024 * 1024
