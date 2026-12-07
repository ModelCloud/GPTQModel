# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""FP8 W8A16 block decode must not narrow an overflowing decoded weight.

BF16 keeps the FP32 exponent range but has only 8 significand bits, so a
finite FP32 decoded weight just above BF16's maximum rounds to ``inf`` when
narrowed. A block-scaled payload at that boundary used to be treated as
range-safe, and the fused (CUDA) or Torch block path then produced ``inf``
and ``NaN`` instead of the finite wide result.
"""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from tests.fp8_test_utils import install_fp8_payload


BLOCK = (32, 128)
IN_FEATURES = 128
OUT_FEATURES = 32

#: ``(2 - 2**-8) * 2**127``, the BF16 round-to-nearest overflow midpoint.
BF16_OVERFLOW_MIDPOINT = 511 * 2.0**119


def _block_module(scale: float) -> TorchFP8Linear:
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        format="float8_e4m3fn",
        weight_scale_method="block",
        weight_block_size=BLOCK,
        weight_scale_semantics="multiplier",
        register_buffers=False,
    )
    weight = torch.zeros((OUT_FEATURES, IN_FEATURES), dtype=torch.float8_e4m3fn)
    weight[:, 0] = 1.0
    install_fp8_payload(
        module,
        torch.nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False),
        weight,
        torch.full((1, 1), scale, dtype=torch.float32),
    )
    return module


def test_bf16_block_gate_rejects_the_overflow_midpoint():
    boundary = _block_module(BF16_OVERFLOW_MIDPOINT)
    assert not boundary._weights_fit_activation_dtype(torch.bfloat16)
    assert not boundary._decode_dtype_is_range_safe(torch.bfloat16)
    # The fused block product keys on the same dtype gate.
    assert not boundary._native_gemm_eligible_dtype(torch.bfloat16)

    # A representable in-range payload keeps the native path.
    control = _block_module(1e-3)
    assert control._weights_fit_activation_dtype(torch.bfloat16)
    assert control._decode_dtype_is_range_safe(torch.bfloat16)
    assert control._native_gemm_eligible_dtype(torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
@pytest.mark.parametrize(
    ("scale", "expected_first"),
    [
        # Previous FP32 value: decoded weight rounds to BF16's maximum.
        (BF16_OVERFLOW_MIDPOINT - 2.0**104, 255.0),
        # Overflow midpoint: decoded weight rounds to ``inf`` before the GEMM.
        (BF16_OVERFLOW_MIDPOINT, 256.0),
    ],
)
def test_fp8_block_bf16_boundary_output_stays_finite(scale, expected_first):
    device = torch.device("cuda")
    module = _block_module(scale).to(device).eval()
    module.post_init()

    x_cpu = torch.zeros((2, IN_FEATURES), dtype=torch.bfloat16)
    x_cpu[0, 0] = 2.0**-120
    x = x_cpu.to(device)

    decoded = torch.zeros((OUT_FEATURES, IN_FEATURES), dtype=torch.float64)
    decoded[:, 0] = scale
    expected = (x_cpu.double() @ decoded.T).to(torch.bfloat16)

    with torch.inference_mode():
        actual = module(x).cpu()

    # The payload is not range-safe, so it must take the wide FP32 decode.
    assert not module._native_gemm_eligible(x)
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    assert actual[0, 0].item() == expected_first
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
def test_fp8_block_bf16_in_range_payload_keeps_native_path():
    device = torch.device("cuda")
    module = _block_module(1e-3).to(device).eval()
    module.post_init()
    x = torch.randn((2, IN_FEATURES), dtype=torch.bfloat16, device=device)

    assert module._native_gemm_eligible(x)
    with torch.inference_mode():
        actual = module(x)

    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
