# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""#10639: CPU Torch/ATen/AWQ linears skip decode for zero-row inputs."""

from __future__ import annotations

import contextlib
from unittest import mock

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
from gptqmodel.quantization import FORMAT


IN_FEATURES = 32
OUT_FEATURES = 32

CLASSES = [
    (TorchAtenLinear, {}),
    (TorchFusedLinear, {}),
    (TorchAtenAwqLinear, {"checkpoint_format": FORMAT.GEMM}),
    (TorchFusedAwqLinear, {"checkpoint_format": FORMAT.GEMM}),
    (TorchCpuAvx512AwqLinear, {"checkpoint_format": FORMAT.GEMM}),
    (TorchCpuAvx512Linear, {}),
]

DECODE_METHODS = (
    "_dense_weight_for_activation",
    "_runtime_dense_weight",
    "_fused_op_forward",
    "awq_weight_dequantize",
)


def _make_layer(cls, extra, *, training: bool, in_features=IN_FEATURES) -> torch.nn.Module:
    kwargs = {
        "bits": 4,
        "group_size": 32,
        "sym": True,
        "desc_act": False,
        "in_features": in_features,
        "out_features": OUT_FEATURES,
        "bias": True,
        "register_buffers": True,
    }
    kwargs.update(extra)
    layer = cls(**kwargs)
    layer.post_init()
    layer.train(training)
    return layer


@contextlib.contextmanager
def _forbid_decode(cls):
    patches = []
    for name in DECODE_METHODS:
        if hasattr(cls, name):
            patches.append(
                mock.patch.object(
                    cls,
                    name,
                    side_effect=AssertionError(f"decoded a zero-row input through {name}"),
                )
            )
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        yield


@pytest.mark.parametrize("cls,extra", CLASSES)
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES),
        (2, 0, IN_FEATURES),
        (0, 3, IN_FEATURES),
    ],
)
def test_zero_rows_skip_decode_and_fused_dispatch(cls, extra, training, shape):
    layer = _make_layer(cls, extra, training=training)
    x = torch.empty(shape, dtype=torch.bfloat16)

    with _forbid_decode(cls):
        out = layer(x)

    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == x.dtype
    assert out.device == x.device


class _CountingAdapter:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape)))
        return out


@pytest.mark.parametrize("cls,extra", CLASSES)
@pytest.mark.parametrize("x_requires_grad", [False, True])
def test_zero_rows_apply_adapter_once_and_keep_gradients(cls, extra, x_requires_grad):
    layer = _make_layer(cls, extra, training=True)
    adapter = _CountingAdapter()
    layer.adapter = adapter
    layer.scales.requires_grad_(True)
    layer.bias.requires_grad_(True)
    x = torch.empty(
        (2, 0, IN_FEATURES),
        dtype=torch.bfloat16,
        requires_grad=x_requires_grad,
    )

    with _forbid_decode(cls):
        out = layer(x)

    assert adapter.calls == [((0, IN_FEATURES), (0, OUT_FEATURES))]
    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.requires_grad
    out.sum().backward()

    for operand in (layer.scales, layer.bias):
        assert operand.grad is not None
        assert operand.grad.shape == operand.shape
        assert torch.count_nonzero(operand.grad) == 0
    if x_requires_grad:
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.count_nonzero(x.grad) == 0
    else:
        assert x.grad is None


@pytest.mark.parametrize("cls,extra", CLASSES)
@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES + 1),
        (2, 0),
        (0, 0),
        (2, 0, IN_FEATURES + 1),
    ],
)
def test_zero_rows_wrong_width_raise_before_decode(cls, extra, shape):
    layer = _make_layer(cls, extra, training=False)
    x = torch.empty(shape, dtype=torch.bfloat16)

    with _forbid_decode(cls):
        with pytest.raises(RuntimeError, match="expected input width"):
            layer(x)


@pytest.mark.parametrize("cls,extra", CLASSES)
def test_zero_width_with_rows_cannot_return_an_empty_output(cls, extra):
    layer = _make_layer(cls, extra, training=True, in_features=0)

    with _forbid_decode(cls):
        with pytest.raises(RuntimeError, match="positive input width"):
            layer(torch.empty((2, 0), dtype=torch.bfloat16))


@pytest.mark.parametrize("rows", [0, 1])
def test_fused_awq_rejects_unsupported_dtype_before_dispatch(rows):
    layer = _make_layer(TorchFusedAwqLinear, {"checkpoint_format": FORMAT.GEMM}, training=True)

    with _forbid_decode(TorchFusedAwqLinear):
        with pytest.raises(TypeError, match="only supports input dtypes"):
            layer(torch.empty((rows, IN_FEATURES), dtype=torch.float64))


@pytest.mark.parametrize("cls,extra", CLASSES)
@torch.no_grad()
def test_empty_first_inference_forward_freezes_buffer_dtypes(cls, extra):
    ok, error = cls.cached_validate_once()
    if not ok:
        pytest.skip(str(error))
    layer = _make_layer(cls, extra, training=False)
    layer.qweight.zero_()
    layer.qzeros.zero_()
    layer.scales.fill_(1)
    layer.bias.fill_(0.5)

    with _forbid_decode(cls):
        out = layer(torch.empty((0, IN_FEATURES), dtype=torch.bfloat16))

    assert out.shape == (0, OUT_FEATURES)
    buffer_dtypes = {name: buf.dtype for name, buf in layer.named_buffers()}
    # All packed codes and zero points are zero, so the nonempty output is bias.
    with mock.patch.object(layer, "_fused_op_forward", wraps=layer._fused_op_forward) as fused:
        out = layer(torch.ones((1, IN_FEATURES), dtype=torch.bfloat16))
    fused.assert_called_once()
    torch.testing.assert_close(out, torch.full_like(out, 0.5), rtol=0, atol=0)
    assert {name: buf.dtype for name, buf in layer.named_buffers()} == buffer_dtypes


@pytest.mark.parametrize("cls,extra", CLASSES)
def test_one_row_control_still_decodes(cls, extra):
    layer = _make_layer(cls, extra, training=True)
    x = torch.ones((1, IN_FEATURES), dtype=torch.bfloat16)

    with mock.patch.object(
        layer,
        "_dense_weight_for_activation",
        wraps=layer._dense_weight_for_activation,
    ) as decode:
        out = layer(x)

    assert decode.call_count >= 1
    assert out.shape == (1, OUT_FEATURES)
    assert out.dtype == x.dtype
