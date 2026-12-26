# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10641: GGUFCppKernel returns empty outputs without decoding zero rows."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel


IN_FEATURES = 64
OUT_FEATURES = 32


@pytest.fixture(autouse=True)
def _allow_construction_without_ggml(monkeypatch):
    # These tests exercise the Python guard and the exact Torch control.
    monkeypatch.setattr(GGUFCppKernel, "cached_validate_once", classmethod(lambda cls: (True, None)))


def _make_layer(in_features=IN_FEATURES, out_features=OUT_FEATURES, *, exact_matmul=True) -> GGUFCppKernel:
    layer = GGUFCppKernel(
        bits="q4_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        exact_matmul=exact_matmul,
    ).eval()
    layer.post_init()
    return layer


def _forbid_decode(layer):
    return mock.patch.multiple(
        layer,
        _forward_torch_cpu=mock.Mock(side_effect=AssertionError("decoded an empty output")),
        _forward_ggml_cpu=mock.Mock(side_effect=AssertionError("launched ggml for an empty output")),
    )


@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES),
        (2, 0, IN_FEATURES),
        (0, 3, IN_FEATURES),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("exact_matmul", [True, False])
def test_zero_rows_skip_decode_and_launch(shape, dtype, exact_matmul):
    layer = _make_layer(exact_matmul=exact_matmul)
    x = torch.empty(shape, dtype=dtype)

    with _forbid_decode(layer):
        out = layer(x)

    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == dtype
    assert out.device == x.device


class _CountingAdapter:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape)))
        return out


@pytest.mark.parametrize("shape", [(0, IN_FEATURES), (2, 0, IN_FEATURES)])
def test_zero_rows_apply_adapter_once(shape):
    layer = _make_layer()
    adapter = _CountingAdapter()
    layer.adapter = adapter
    x = torch.empty(shape, dtype=torch.float16)

    with _forbid_decode(layer):
        out = layer(x)

    assert adapter.calls == [((0, IN_FEATURES), (0, OUT_FEATURES))]
    assert out.shape == (*shape[:-1], OUT_FEATURES)


@pytest.mark.parametrize("shape", [(0, IN_FEATURES + 1), (2, 0), (2, 0, IN_FEATURES + 1)])
def test_zero_rows_wrong_width_raise_before_decode(shape):
    layer = _make_layer()
    x = torch.empty(shape, dtype=torch.float16)

    with _forbid_decode(layer):
        with pytest.raises(ValueError, match="Expected input with last dimension"):
            layer(x)


def test_zero_rows_on_non_cpu_device_still_raise():
    layer = _make_layer()
    x = torch.empty((0, IN_FEATURES), device="meta", dtype=torch.float32)

    with _forbid_decode(layer), pytest.raises(RuntimeError, match="only supports CPU inference"):
        layer(x)


@pytest.mark.parametrize(
    ("shape", "out_features"),
    [((0, 0), OUT_FEATURES), ((2, 0, 0), OUT_FEATURES), ((2, 3, 0), 0), ((2, IN_FEATURES), 0)],
)
def test_empty_output_with_zero_input_or_output_width(shape, out_features):
    layer = _make_layer(in_features=shape[-1], out_features=out_features)
    x = torch.empty(shape, dtype=torch.float32, requires_grad=True)

    with _forbid_decode(layer):
        out = layer(x)

    assert out.shape == (*shape[:-1], out_features)
    assert out.dtype == x.dtype
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("x_requires_grad", [False, True])
@pytest.mark.parametrize("operand", ["bias", "lora"])
def test_zero_rows_preserve_operand_gradients(x_requires_grad, operand):
    layer = _make_layer()
    x = torch.empty((2, 0, IN_FEATURES), dtype=torch.bfloat16, requires_grad=x_requires_grad)
    if operand == "bias":
        trainable = (layer.bias.requires_grad_(),)
    else:
        a = torch.ones((IN_FEATURES, 1), dtype=x.dtype, requires_grad=True)
        b = torch.ones((1, OUT_FEATURES), dtype=x.dtype, requires_grad=True)
        layer.adapter = Lora(rank=1, lora_A=a, lora_B=b)
        trainable = (a, b)

    with _forbid_decode(layer):
        out = layer(x)
        with torch.no_grad():
            assert not layer(x).requires_grad

    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.dtype == x.dtype
    out.sum().backward()
    for tensor in trainable:
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))
    if x_requires_grad:
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
    else:
        assert x.grad is None
    if operand != "bias":
        assert layer.bias.grad is None


def test_one_row_control_still_uses_normal_dispatch():
    layer = _make_layer()
    blocks = layer.qweight.view(OUT_FEATURES, -1, 18)
    blocks[..., :2] = torch.tensor([1.0], dtype=torch.float16).view(torch.uint8)
    blocks[..., 2:] = 0x99  # Q4_0 encodes +1 as a nibble with value 9.
    layer.bias.fill_(0.5)
    x = torch.ones((1, IN_FEATURES), dtype=torch.float16)

    with _forbid_decode(layer):
        layer(x[:0])

    with mock.patch.object(layer, "_forward_fused_k", wraps=layer._forward_fused_k) as fused:
        out = layer(x)

    assert fused.call_count == 1
    expected = torch.full((1, OUT_FEATURES), IN_FEATURES + 0.5, dtype=x.dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
