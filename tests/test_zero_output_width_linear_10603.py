# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10603: zero-output-width quantized linears return empty (..., 0) outputs.

The shared empty-output path owns both zero-row inputs and zero-width
outputs. A zero-output projection must not enter tiled decode, unpack its
packed weight, or launch a kernel, and it must preserve dtype, device,
adapter application and autograd connectivity.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch

import gptqmodel.nn_modules.qlinear.qqq as qqq_module
from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, QQQTorchLinear
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.utils.backend import BACKEND
from tests.accelerator_gates import requires_nvidia_cuda


SINQ_IN = 64
QQQ_IN = 128
DTYPES = [torch.float16, torch.bfloat16]
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]
TILING_MODES = ["1d", "2d"]
CODEBOOKS = ["uniform", "nf4"]


class CountingAdapter:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape), out.dtype, out.device))
        return out


def _assert_zero_grad(tensor: torch.Tensor) -> None:
    assert tensor.grad is not None
    assert tensor.grad.shape == tensor.shape
    assert torch.count_nonzero(tensor.grad) == 0


def _sinq_layer(
    *,
    tiling_mode: str,
    codebook: str,
    out_features: int,
    bias: bool = False,
    device: str | torch.device = "cpu",
) -> SinqLinear:
    layer = SinqLinear(
        bits=4,
        group_size=64,
        desc_act=False,
        sym=False,
        in_features=SINQ_IN,
        out_features=out_features,
        bias=bias,
        register_buffers=True,
        codebook=codebook,
        tiling_mode=tiling_mode,
        compile=False,
    ).to(device=device)
    if out_features:
        layer.qweight.fill_(0x11111111)
        layer.qzeros.zero_()
        layer.scales.fill_(1.0)
        layer.sinq_scale.fill_(1.0)
        if getattr(layer, "sinq_zero", None) is not None:
            layer.sinq_zero.zero_()
        if bias:
            layer.bias.zero_()
    layer.post_init()
    return layer.eval()


def _qqq_layer(
    *,
    in_features: int = QQQ_IN,
    out_features: int,
    bias: bool = False,
    device: str | torch.device = "cpu",
) -> QQQTorchLinear:
    layer = QQQTorchLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=True,
        compile=False,
    ).to(device=device)
    if out_features:
        layer.B.zero_()
        layer.s_channel.fill_(1.0)
        layer.s_group.fill_(1.0)
        if bias:
            layer.bias.zero_()
    layer.post_init()
    return layer.eval()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tiling_mode", TILING_MODES)
@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_sinq_zero_output_width_skips_weight_decode(
    tiling_mode, codebook, dtype, device
):
    layer = _sinq_layer(
        tiling_mode=tiling_mode,
        codebook=codebook,
        out_features=0,
        device=device,
    )
    x = torch.randn(2, 3, SINQ_IN, dtype=dtype, device=device)

    with mock.patch.object(
        layer, "dequantize_weight", wraps=layer.dequantize_weight
    ) as decode, mock.patch.object(
        layer, "_decode_weight_tile", wraps=layer._decode_weight_tile
    ) as tiled:
        out = layer(x)

    assert out.shape == (2, 3, 0)
    assert out.dtype == dtype
    assert out.device == x.device
    assert decode.call_count == 0
    assert tiled.call_count == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tiling_mode", TILING_MODES)
@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_sinq_zero_output_width_adapter_and_grad(tiling_mode, codebook, device):
    layer = _sinq_layer(
        tiling_mode=tiling_mode,
        codebook=codebook,
        out_features=0,
        bias=True,
        device=device,
    )
    adapter = CountingAdapter()
    layer.adapter = adapter
    operands = [layer.scales, layer.sinq_scale]
    if getattr(layer, "sinq_zero", None) is not None:
        operands.append(layer.sinq_zero)
    if layer.bias is not None:
        operands.append(layer.bias)
    for operand in operands:
        operand.requires_grad_(True)

    x = torch.randn(
        2, 3, SINQ_IN, dtype=torch.float16, device=device, requires_grad=True
    )
    out = layer(x)

    assert out.shape == (2, 3, 0)
    assert out.dtype == torch.float16
    assert out.device == x.device
    assert len(adapter.calls) == 1
    assert adapter.calls[0] == ((6, SINQ_IN), (6, 0), torch.float16, x.device)
    assert out.requires_grad

    out.sum().backward()
    _assert_zero_grad(x)
    for operand in operands:
        _assert_zero_grad(operand)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_qqq_torch_zero_output_width_skips_weight_unpack(dtype, device):
    layer = _qqq_layer(out_features=0, device=device)
    x = torch.randn(2, 3, QQQ_IN, dtype=dtype, device=device)

    with mock.patch.object(
        layer, "_unpack_weight_codes", wraps=layer._unpack_weight_codes
    ) as unpack, mock.patch.object(
        layer, "_unpack_code_rows", wraps=layer._unpack_code_rows
    ) as rows:
        out = layer(x)

    assert out.shape == (2, 3, 0)
    assert out.dtype == dtype
    assert out.device == x.device
    assert unpack.call_count == 0
    assert rows.call_count == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_qqq_torch_zero_output_width_adapter_and_grad(dtype, device):
    layer = _qqq_layer(out_features=0, device=device)
    adapter = CountingAdapter()
    layer.adapter = adapter
    x = torch.randn(2, 3, QQQ_IN, dtype=dtype, device=device, requires_grad=True)

    out = layer(x)

    assert out.shape == (2, 3, 0)
    assert out.dtype == dtype
    assert out.device == x.device
    assert len(adapter.calls) == 1
    assert adapter.calls[0] == ((6, QQQ_IN), (6, 0), dtype, x.device)
    assert out.requires_grad

    out.sum().backward()
    _assert_zero_grad(x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(2, 3, 2 * QQQ_IN), (2, 0, 2 * QQQ_IN)])
@pytest.mark.parametrize("operand_name", ["bias", "s_channel", "adapter"])
def test_qqq_torch_empty_output_keeps_independent_gradients(device, shape, operand_name):
    in_features = 2 * QQQ_IN  # two 128-element quantization groups
    layer = _qqq_layer(in_features=in_features, out_features=0, bias=True, device=device)
    x = torch.randn(shape, dtype=torch.float16, device=device)
    if operand_name == "adapter":
        lora_a = torch.ones(in_features, 1, dtype=x.dtype, device=device, requires_grad=True)
        lora_b = torch.empty(1, 0, dtype=x.dtype, device=device, requires_grad=True)
        layer.adapter = Lora(rank=1, lora_A=lora_a, lora_B=lora_b)
        operands = (lora_a, lora_b)
    else:
        operands = (getattr(layer, operand_name).requires_grad_(True),)

    with torch.no_grad():
        assert not layer(x).requires_grad

    out = layer(x)
    reference = torch.nn.functional.linear(x, x.new_empty((0, in_features)))
    torch.testing.assert_close(out, reference)
    out.sum().backward()
    for operand in operands:
        _assert_zero_grad(operand)
    assert x.grad is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [0, 3])
def test_qqq_torch_zero_input_and_output_width_with_adapter(device, rows):
    layer = _qqq_layer(in_features=0, out_features=0, device=device)
    adapter = CountingAdapter()
    layer.adapter = adapter
    x = torch.empty(2, rows, 0, dtype=torch.float16, device=device, requires_grad=True)

    out = layer(x)

    assert out.shape == x.shape
    assert adapter.calls == [((2 * rows, 0), (2 * rows, 0), x.dtype, x.device)]
    out.sum().backward()
    _assert_zero_grad(x)


def test_qqq_torch_zero_output_width_rejects_integer_activations():
    layer = _qqq_layer(out_features=0)
    with pytest.raises(ValueError, match="requires a floating tensor"):
        layer(torch.zeros((1, QQQ_IN), dtype=torch.int32))


@pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="QQQ native kernel requires NVIDIA CUDA"
)
def test_qqq_native_zero_output_width_rejects_fp32_activations():
    if not qqq_module.qqq_runtime_available():
        pytest.skip("QQQ native runtime is unavailable")
    layer = QQQLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=QQQ_IN,
        out_features=0,
        bias=False,
        backend=BACKEND.QQQ,
    ).eval().cuda()
    layer.post_init()
    with pytest.raises(NotImplementedError, match="supports FP16 and BF16 activations"):
        layer(torch.zeros((1, QQQ_IN), dtype=torch.float32, device="cuda"))


@pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="QQQ native kernel requires NVIDIA CUDA"
)
def test_qqq_native_zero_output_width_skips_kernel_launch():
    if not qqq_module.qqq_runtime_available():
        pytest.skip("QQQ native runtime is unavailable")
    layer = QQQLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=QQQ_IN,
        out_features=0,
        bias=False,
        register_buffers=True,
        backend=BACKEND.QQQ,
        compile=False,
    ).eval().cuda()
    layer.post_init()
    x = torch.randn(2, 3, QQQ_IN, dtype=torch.float16, device="cuda")

    with mock.patch.object(
        qqq_module,
        "mul",
        side_effect=AssertionError("launched qqq_gemm for zero output width"),
    ):
        out = layer(x)

    assert out.shape == (2, 3, 0)
    assert out.dtype == torch.float16
    assert out.device == x.device


def test_zero_output_width_validates_input_width():
    sinq = _sinq_layer(tiling_mode="2d", codebook="nf4", out_features=0)
    with pytest.raises(ValueError, match="expected 64 input features"):
        sinq(torch.randn(2, SINQ_IN - 1, dtype=torch.float16))

    qqq = _qqq_layer(out_features=0)
    with pytest.raises(RuntimeError, match="expected input width"):
        qqq(torch.randn(2, QQQ_IN - 1, dtype=torch.float16))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tiling_mode", TILING_MODES)
@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_sinq_nonzero_output_width_still_decodes(tiling_mode, codebook, device):
    layer = _sinq_layer(
        tiling_mode=tiling_mode,
        codebook=codebook,
        out_features=32,
        device=device,
    )
    x = torch.randn(2, 3, SINQ_IN, dtype=torch.float16, device=device)

    with mock.patch.object(
        layer, "dequantize_weight", wraps=layer.dequantize_weight
    ) as decode, mock.patch.object(
        layer, "_decode_weight_tile", wraps=layer._decode_weight_tile
    ) as tiled:
        out = layer(x)

    assert out.shape == (2, 3, 32)
    assert out.dtype == torch.float16
    assert out.device == x.device
    assert decode.call_count + tiled.call_count > 0


@pytest.mark.parametrize("device", DEVICES)
def test_qqq_torch_nonzero_output_width_still_unpacks(device):
    layer = _qqq_layer(out_features=64, device=device)
    x = torch.randn(2, 3, QQQ_IN, dtype=torch.float16, device=device)

    with mock.patch.object(
        layer, "_unpack_weight_codes", wraps=layer._unpack_weight_codes
    ) as unpack:
        out = layer(x)

    assert out.shape == (2, 3, 64)
    assert out.dtype == torch.float16
    assert out.device == x.device
    assert unpack.call_count >= 1
