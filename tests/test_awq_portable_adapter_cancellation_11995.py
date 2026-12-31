# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVTorchLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastTorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_CASES = [
    (AwqGEMVTorchLinear, ["cpu"]),
    (AwqGEMVFastTorchLinear, _DEVICES),
    (AwqTorchLinear, _DEVICES),
]


def _make_layer(cls, device, *, in_features=128, out_features=128):
    layer = cls(
        bits=4,
        group_size=128,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    ).to(device).eval()
    if cls is AwqGEMVFastTorchLinear:
        layer.qweight.fill_(0x2222)
        getattr(layer, layer.zeros_name).fill_(-1)
    else:
        layer.qweight.fill_(0x22222222)
        layer.qzeros.fill_(0x11111111)
    layer.scales.fill_(1)
    layer.post_init()
    return layer


def _bind_cancelling_adapter(layer, device):
    layer.adapter = Lora(
        rank=1,
        lora_A=torch.ones(layer.in_features, 1, device=device, dtype=torch.float16),
        lora_B=torch.full(
            (1, layer.out_features), -1., device=device, dtype=torch.float16
        ),
    )


@pytest.mark.parametrize(
    "cls,device",
    [
        pytest.param(cls, device, id=f"{cls.__name__}-{device}")
        for cls, devices in _CASES
        for device in devices
    ],
)
@pytest.mark.parametrize("rows", [1, 129])
@pytest.mark.parametrize("magnitude", [1.0, 512.0])
def test_awq_portable_adapter_cancels_fp16_base(cls, device, rows, magnitude):
    layer = _make_layer(cls, device)
    _bind_cancelling_adapter(layer, device)
    x = torch.full((rows, 128), magnitude, dtype=torch.float16, device=device)
    with torch.inference_mode():
        output = layer(x)
    assert output.dtype == torch.float16
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_awq_torch_tiled_adapter_cancels_fp16_base(device, monkeypatch):
    from gptqmodel.nn_modules.qlinear import torch_awq

    monkeypatch.setattr(torch_awq, "_awq_torch_tile_columns", lambda *args, **kwargs: 64)
    layer = _make_layer(AwqTorchLinear, device)
    _bind_cancelling_adapter(layer, device)
    calls = []
    original = layer._forward_tiled

    def wrapped(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(layer, "_forward_tiled", wrapped)
    x = torch.full((1, 128), 512.0, dtype=torch.float16, device=device)
    with torch.inference_mode():
        output = layer(x)
    assert calls == [1]
    assert output.dtype == torch.float16
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("device", _DEVICES)
def test_awq_torch_adapter_preserves_fp64_decode(device, tiled, monkeypatch):
    from gptqmodel.nn_modules.qlinear import torch_awq

    if tiled:
        monkeypatch.setattr(torch_awq, "_awq_torch_tile_columns", lambda *args, **kwargs: 64)
    layer = _make_layer(AwqTorchLinear, device)
    # A unit input and 128 identical decoded weights give 128 + 2**-18.
    # FP32 rounds this to 128 before LoRA can reveal the residual.
    layer.scales = torch.full_like(layer.scales, 1 + 2.**-25, dtype=torch.float64)
    layer.clear_weight_cache()
    _bind_cancelling_adapter(layer, device)
    x = torch.ones((1, 128), dtype=torch.float16, device=device)

    with torch.inference_mode():
        output = layer(x)

    torch.testing.assert_close(output, torch.full_like(x, 2.**-18), atol=0, rtol=0)


def test_awq_gemv_tiled_adapter_uses_each_bias_slice(monkeypatch):
    from gptqmodel.nn_modules.qlinear import gemv_awq

    monkeypatch.setattr(gemv_awq, "_AWQ_GEMV_TILE_BYTES", 64 * 128 * 4)
    layer = _make_layer(AwqGEMVTorchLinear, "cpu")
    layer.bias = torch.tensor([2.**-17, -2.**-18], dtype=torch.float64).repeat_interleave(64)
    _bind_cancelling_adapter(layer, "cpu")
    x = torch.full((1, 128), 512., dtype=torch.float16)

    with torch.inference_mode():
        output = layer(x)

    # The product and adapter delta are +65536 and -65536 in every column.
    # The output must preserve each bias, including its bits below FP32.
    torch.testing.assert_close(output, layer.bias.to(x.dtype).unsqueeze(0), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_awq_torch_rocm_wide_prefill_keeps_cancellation(dtype, monkeypatch):
    from gptqmodel.nn_modules.qlinear import torch_awq
    from gptqmodel.utils.arch import rocm_arch

    if not torch.cuda.is_available() or rocm_arch(torch.device("cuda")) != "gfx1201":
        pytest.skip("Requires the tuned ROCm prefill path")

    layer = _make_layer(AwqTorchLinear, "cuda", in_features=4096, out_features=4096)
    layer.bias = torch.ones(4096, dtype=torch.float32, device="cuda")
    _bind_cancelling_adapter(layer, "cuda")
    x = torch.full((512, 4096), 16., dtype=dtype, device="cuda")
    matmul = torch_awq.matmul_fp32_reduce
    layouts = []

    def record_layout(inputs, weight, *, bias, out_dtype):
        layouts.append((inputs.stride(), out_dtype))
        return matmul(inputs, weight, bias=bias, out_dtype=out_dtype)

    monkeypatch.setattr(torch_awq, "matmul_fp32_reduce", record_layout)
    with torch.inference_mode():
        output = layer(x)

    assert layouts == [((1, 512), torch.float32)]
    # The base product and the LoRA delta cancel, exposing the bias.
    torch.testing.assert_close(output, torch.ones_like(x), atol=0, rtol=0)
