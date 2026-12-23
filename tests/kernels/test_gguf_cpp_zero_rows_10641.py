# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10641: GGUFCppKernel returns empty outputs without decoding zero rows."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel


IN_FEATURES = 64
OUT_FEATURES = 32


def _make_layer() -> GGUFCppKernel:
    layer = GGUFCppKernel(
        bits="q4_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=True,
        register_buffers=True,
        exact_matmul=True,
    ).eval()
    layer.post_init()
    return layer


def _forbid_decode():
    return (
        mock.patch.object(
            GGUFCppKernel,
            "_forward_torch_cpu",
            side_effect=AssertionError("decoded a zero-row input through torch fallback"),
        ),
        mock.patch.object(
            GGUFCppKernel,
            "_forward_ggml_cpu",
            side_effect=AssertionError("launched ggml for a zero-row input"),
        ),
        mock.patch.object(
            GGUFCppKernel,
            "_forward_fused_k",
            side_effect=AssertionError("decoded zero-row chunks through fused path"),
        ),
        mock.patch.object(
            GGUFCppKernel,
            "_forward_dequant_matmul",
            side_effect=AssertionError("decoded a zero-row dense weight"),
        ),
        mock.patch.object(
            GGUFCppKernel,
            "dequantize_weight",
            side_effect=AssertionError("decoded a zero-row weight"),
        ),
    )


@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES),
        (2, 0, IN_FEATURES),
        (0, 3, IN_FEATURES),
    ],
)
def test_zero_rows_skip_decode_and_launch(shape):
    layer = _make_layer()
    x = torch.empty(shape, dtype=torch.float16)

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        out = layer(x)

    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == torch.float16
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

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        out = layer(x)

    assert adapter.calls == [((0, IN_FEATURES), (0, OUT_FEATURES))]
    assert out.shape == (*shape[:-1], OUT_FEATURES)


@pytest.mark.parametrize("shape", [(0, IN_FEATURES + 1), (2, 0), (2, 0, IN_FEATURES + 1)])
def test_zero_rows_wrong_width_raise_before_decode(shape):
    layer = _make_layer()
    x = torch.empty(shape, dtype=torch.float16)

    patches = _forbid_decode()
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        with pytest.raises(ValueError, match="Expected input with last dimension"):
            layer(x)


def test_one_row_control_still_uses_normal_dispatch():
    layer = _make_layer()
    x = torch.ones((1, IN_FEATURES), dtype=torch.float16)

    with mock.patch.object(layer, "_forward_fused_k", wraps=layer._forward_fused_k) as fused:
        out = layer(x)

    assert fused.call_count == 1
    assert out.shape == (1, OUT_FEATURES)
    assert out.dtype == torch.float16
