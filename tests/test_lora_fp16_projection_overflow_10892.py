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
INPUT_WIDTH = 32
OUTPUT_WIDTH = 32
INPUT_VALUE = 2048.0
LORA_B_VALUE = 0.5


def _torchlinear(weight: float, device: str, *, dtype=torch.float16) -> TorchLinear:
    source = nn.Linear(INPUT_WIDTH, OUTPUT_WIDTH, bias=False, dtype=dtype)
    with torch.no_grad():
        source.weight.fill_(weight)

    module = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=INPUT_WIDTH,
        out_features=OUTPUT_WIDTH,
        bias=False,
        format=FORMAT.GPTQ_V2,
        compile=False,
    ).eval()
    module.pack_block(
        source,
        torch.full((OUTPUT_WIDTH, 1), 1.0 / 15.0, dtype=dtype),
        torch.zeros((OUTPUT_WIDTH, 1), dtype=dtype),
        torch.arange(INPUT_WIDTH, dtype=torch.int32) // 32,
        workers=1,
    )
    if hasattr(module, "_init_wf_unsqueeze_buffers"):
        module._init_wf_unsqueeze_buffers()
    return module.to(device=device).eval()


def _lora(device: str, b_value: float) -> Lora:
    return Lora(
        rank=1,
        lora_A=torch.ones((INPUT_WIDTH, 1), dtype=torch.float16, device=device),
        lora_B=torch.full(
            (1, 1), b_value, dtype=torch.float16, device=device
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
