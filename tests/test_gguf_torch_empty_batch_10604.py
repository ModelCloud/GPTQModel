# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10604: GGUFTorchLinear skips weight decode for zero-row inputs.

Zero leading rows still validate the input width, apply the adapter once, and
keep trainable weight-side operands connected to autograd. A nonempty row must
still take the normal fused or dense dispatch.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear


IN_FEATURES = 64
OUT_FEATURES = 32

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required"),
    ),
]


def _make_layer(
    device: str,
    dtype: torch.dtype = torch.float16,
    *,
    training: bool = False,
    out_features: int = OUT_FEATURES,
) -> GGUFTorchLinear:
    source = torch.nn.Linear(IN_FEATURES, out_features, bias=True, dtype=torch.float32)
    with torch.no_grad():
        source.weight.fill_(1.0)
        source.bias.zero_()

    layer = GGUFTorchLinear(
        bits="q4_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=out_features,
        bias=True,
        register_buffers=False,
    )
    layer.pack_original(source, None, None)
    layer = layer.to(device=device, dtype=dtype)
    layer.post_init()
    layer.train(training)
    return layer


def _force_fused_candidate(layer: GGUFTorchLinear) -> None:
    # Both CPU and CUDA gate the fused path on static shape thresholds.
    # Lower them so a zero-row input would enter the fused path without the
    # zero-row shortcut.
    layer.gguf_fused_cpu_max_rows = 64
    layer.gguf_fused_cpu_min_matrix_elements = 0
    layer.gguf_fused_cuda_max_rows = 64
    layer.gguf_fused_cuda_min_matrix_elements = 0


def _forbid_decode():
    return (
        mock.patch.object(
            GGUFTorchLinear,
            "_forward_fused_k",
            side_effect=AssertionError("decoded a zero-row input through fused path"),
        ),
        mock.patch.object(
            GGUFTorchLinear,
            "_forward_dequant_matmul",
            side_effect=AssertionError("decoded a zero-row input through dense path"),
        ),
        mock.patch.object(
            GGUFTorchLinear,
            "dequantize_weight",
            side_effect=AssertionError("decoded a zero-row input weight"),
        ),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES),
        (2, 0, IN_FEATURES),
        (0, 3, IN_FEATURES),
    ],
)
def test_zero_rows_skip_all_weight_decode(device, dtype, shape):
    layer = _make_layer(device, dtype)
    _force_fused_candidate(layer)
    x = torch.empty(shape, dtype=dtype, device=device)

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2]:
        out = layer(x)

    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == dtype
    assert out.device.type == torch.device(device).type


class _CountingAdapter:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape), out.dtype, out.device))
        return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0, IN_FEATURES), (2, 0, IN_FEATURES)])
def test_zero_rows_apply_adapter_once(device, shape):
    layer = _make_layer(device)
    _force_fused_candidate(layer)
    adapter = _CountingAdapter()
    layer.adapter = adapter
    x = torch.empty(shape, dtype=torch.float16, device=device)

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2]:
        out = layer(x)

    assert len(adapter.calls) == 1
    assert adapter.calls[0] == (
        (0, IN_FEATURES),
        (0, OUT_FEATURES),
        torch.float16,
        x.device,
    )
    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == x.dtype
    assert out.device == x.device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("x_requires_grad", [False, True])
def test_zero_rows_keep_trainable_bias_in_graph(device, x_requires_grad):
    layer = _make_layer(device, training=True)
    _force_fused_candidate(layer)
    layer.bias.requires_grad_(True)
    x = torch.empty(
        (2, 0, IN_FEATURES),
        dtype=torch.float16,
        device=device,
        requires_grad=x_requires_grad,
    )

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2]:
        out = layer(x)

    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.requires_grad
    out.sum().backward()

    assert layer.bias.grad is not None
    assert layer.bias.grad.shape == layer.bias.shape
    assert torch.count_nonzero(layer.bias.grad) == 0
    if x_requires_grad:
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.count_nonzero(x.grad) == 0
    else:
        assert x.grad is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES + 1),
        (2, 0),
        (0, 0),
        (2, 0, IN_FEATURES + 1),
    ],
)
def test_zero_rows_wrong_width_raise_before_decode(device, shape):
    layer = _make_layer(device)
    _force_fused_candidate(layer)
    x = torch.empty(shape, dtype=torch.float16, device=device)

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2]:
        with pytest.raises(RuntimeError, match="expected input width"):
            layer(x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (2, 0), (2, 0, 0)])
def test_zero_input_width_does_not_return_a_nonempty_result(device, shape):
    layer = GGUFTorchLinear(
        bits="q4_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=0,
        out_features=OUT_FEATURES,
        bias=True,
    ).to(device).eval()
    layer.bias.fill_(2.0)
    x = torch.empty(shape, device=device)

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2]:
        if shape == (2, 0, 0):
            assert layer(x).shape == (2, 0, OUT_FEATURES)
        else:
            with pytest.raises(RuntimeError, match="positive input width when rows are present"):
                layer(x)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_output_width_skips_decode_with_nonempty_input(device):
    layer = _make_layer(device, out_features=0)
    layer.bias.requires_grad_(True)
    x = torch.ones((2, 3, IN_FEATURES), dtype=torch.float16, device=device, requires_grad=True)

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2]:
        out = layer(x)
    assert out.shape == (2, 3, 0)
    assert out.dtype == x.dtype
    assert out.device == x.device
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x), rtol=0, atol=0)
    torch.testing.assert_close(layer.bias.grad, torch.zeros_like(layer.bias), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_one_row_dense_control_still_decodes(device):
    layer = _make_layer(device)
    layer.gguf_fused_cpu_max_rows = 0
    layer.gguf_fused_cuda_max_rows = 0
    x = torch.ones((1, IN_FEATURES), dtype=torch.float16, device=device)

    with mock.patch.object(layer, "dequantize_weight", wraps=layer.dequantize_weight) as decode:
        out = layer(x)

    assert decode.call_count >= 1
    torch.testing.assert_close(out, x.new_full((1, OUT_FEATURES), IN_FEATURES), rtol=0, atol=0)
    assert out.dtype == x.dtype
    assert out.device == x.device


@pytest.mark.parametrize("device", DEVICES)
def test_one_row_fused_control_still_decodes(device):
    layer = _make_layer(device)
    _force_fused_candidate(layer)
    x = torch.ones((1, IN_FEATURES), dtype=torch.float16, device=device)

    with mock.patch.object(layer, "_forward_fused_k", wraps=layer._forward_fused_k) as fused:
        out = layer(x)

    assert fused.call_count == 1
    torch.testing.assert_close(out, x.new_full((1, OUT_FEATURES), IN_FEATURES), rtol=0, atol=0)
    assert out.dtype == x.dtype
    assert out.device == x.device
