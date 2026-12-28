# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10892: FP16 LoRA projection and base cancellation must stay wide until rounding."""

import pytest
import torch
import torch.nn as nn

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
LINEAR_PATHS = [("cpu", "dequantized", 1)]
if "cuda" in DEVICES:
    LINEAR_PATHS += [
        ("cuda", "dequantized", 128),
        ("cuda", "streaming", 128),
        ("cuda", "gemv", 1),
        ("cuda", "gemm", 2),
    ]
INPUT_WIDTH = 32
OUTPUT_WIDTH = 96
INPUT_VALUE = 2048.0
LORA_B_VALUE = 0.5


def _torchlinear(
    weight: float, device: str, *, dtype=torch.float16, inputs=INPUT_WIDTH, outputs=OUTPUT_WIDTH
) -> TorchLinear:
    source = nn.Linear(inputs, outputs, bias=False, dtype=dtype)
    with torch.no_grad():
        source.weight.fill_(weight)

    module = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=inputs,
        out_features=outputs,
        bias=False,
        format=FORMAT.GPTQ_V2,
        compile=False,
    ).eval()
    module.pack_block(
        source,
        torch.full((outputs, inputs // 32), 1.0 / 15.0, dtype=dtype),
        torch.zeros((outputs, inputs // 32), dtype=dtype),
        torch.arange(inputs, dtype=torch.int32) // 32,
        workers=1,
    )
    if hasattr(module, "_init_wf_unsqueeze_buffers"):
        module._init_wf_unsqueeze_buffers()
    return module.to(device=device).eval()


def _lora(device: str, b_value: float, *, output_width: int = 1) -> Lora:
    return Lora(
        rank=1,
        lora_A=torch.ones((INPUT_WIDTH, 1), dtype=torch.float16, device=device),
        lora_B=torch.full(
            (1, output_width), b_value, dtype=torch.float16, device=device
        ),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize(
    ("b_value", "expected"),
    [
        (LORA_B_VALUE, 32768.0),
        (-LORA_B_VALUE, -32768.0),
    ],
)
def test_fp16_lora_zero_base_does_not_overflow_first_projection(
    device, rows, b_value, expected
):
    """The first projection reaches 65536, which overflows FP16 before B scales it."""

    adapter = _lora(device, b_value)
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)
    base = torch.zeros((rows, 1), dtype=torch.float16, device=device)

    result = adapter.apply(x, base)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    torch.testing.assert_close(
        result, torch.full_like(result, expected), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 128])
def test_fp16_lora_delta_cancels_a_finite_base(device, rows):
    """A finite 32768 base cancels a -32768 delta without an intermediate overflow."""

    adapter = _lora(device, -LORA_B_VALUE)
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)
    base = torch.full((rows, 1), 32768.0, dtype=torch.float16, device=device)

    result = adapter.apply(x, base)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 128])
def test_fp16_torchlinear_lora_delta_cancels_overflowing_base(device, rows):
    """TorchLinear must keep the base wide until the LoRA delta cancels it.

    The base projection is 2048 * 32 * 1 = 65536, outside FP16, while the
    LoRA delta is -32768 and the exact final output is 32768.
    """

    module = _torchlinear(1.0, device)
    module.adapter = _lora(device, -LORA_B_VALUE)
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)

    with torch.inference_mode():
        result = module(x)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    torch.testing.assert_close(
        result, torch.full_like(result, 32768.0), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 128])
def test_fp16_torchlinear_lora_zero_base_does_not_overflow(device, rows):
    """The base is zero; the LoRA delta itself must round once to +/-32768."""

    module = _torchlinear(0.0, device)
    module.adapter = _lora(device, LORA_B_VALUE)
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)

    with torch.inference_mode():
        result = module(x)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    torch.testing.assert_close(
        result, torch.full_like(result, 32768.0), rtol=0, atol=0
    )


@pytest.mark.parametrize(("device", "path", "rows"), LINEAR_PATHS)
@pytest.mark.parametrize(
    ("bias_dtype", "bias_value", "b_value", "expected"),
    [
        (torch.float32, -32767.0, -0.5, 1.0),
        (torch.float64, 1.0 - 2**25, 511.0, 1.0),
    ],
)
def test_torchlinear_keeps_base_and_bias_wide_through_lora(
    device, path, rows, bias_dtype, bias_value, b_value, expected
):
    module = _torchlinear(1.0, device)
    module.bias = torch.full((OUTPUT_WIDTH,), bias_value, dtype=bias_dtype, device=device)
    module.adapter = _lora(device, b_value, output_width=OUTPUT_WIDTH)
    module.enable_streaming(path == "streaming", tile_cols=64)
    module._rocm_gemv_enabled = path == "gemv"
    module._rocm_gemm_enabled = path == "gemm"
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)

    with torch.inference_mode():
        if path == "gemv" and not module._can_use_rocm_gemv(x):
            pytest.skip("Fused GPTQ GEMV is unavailable on this device")
        if path == "gemm" and not module._can_use_rocm_gemm(x):
            pytest.skip("Fused GPTQ GEMM is unavailable on this device")
        assert module._should_use_streaming(x) == (path == "streaming")
        result = module(x)

    # The base contributes 65536. For the FP64 bias case, the adapter
    # contributes 65536 * 511 and all terms cancel except the bias's last bit.
    assert result.dtype == x.dtype
    torch.testing.assert_close(result, torch.full_like(result, expected), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator GEMM")
@pytest.mark.parametrize("rows", [512, 2048])
def test_eager_lora_prefill_preserves_row_order_and_cancellation(rows):
    width = 4096
    module = _torchlinear(1.0, "cuda", inputs=width, outputs=width)
    module.enable_streaming(False)
    module.adapter = Lora(
        rank=1,
        lora_A=torch.ones((width, 1), dtype=torch.float16, device="cuda"),
        lora_B=torch.full((1, width), -0.5, dtype=torch.float16, device="cuda"),
    )
    # Distinct rows and columns expose accidental transposition. Each row
    # sums to 65536 + 2*i before cancellation, beyond the FP16 range.
    x = torch.full((rows, width), 16.0, dtype=torch.float16, device="cuda")
    offsets = torch.arange(rows, device="cuda", dtype=torch.float32)
    x[:, :2] = offsets[:, None]
    x[:, 2] = 48
    with torch.inference_mode():
        result = module(x)

    expected = (32768 + offsets).half()[:, None].expand_as(result)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
