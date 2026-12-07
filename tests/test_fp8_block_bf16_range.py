# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""FP8 W8A16 block decode must not narrow an overflowing decoded weight.

BF16 keeps the FP32 exponent range but has only 8 significand bits, so a
finite FP32 decoded weight just above BF16's maximum rounds to ``inf`` when
narrowed. A block-scaled payload at that boundary used to be treated as
range-safe, and the fused (CUDA) or Torch block path then produced ``inf``
and ``NaN`` instead of the finite wide result.
"""

from functools import partial

import pytest
import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_impl
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from tests.fp8_test_utils import install_fp8_payload


BLOCK = (32, 128)
IN_FEATURES = 128
OUT_FEATURES = 32

#: ``(2 - 2**-8) * 2**127``, the BF16 round-to-nearest overflow midpoint.
BF16_OVERFLOW_MIDPOINT = 511 * 2.0**119

_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm runtime required")
_DEVICES = ("cpu", pytest.param("cuda", marks=_GPU))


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


@pytest.mark.parametrize("device_type", _DEVICES)
@pytest.mark.parametrize(
    ("scale", "expected_first"),
    [
        # Previous FP32 value: decoded weight rounds to BF16's maximum.
        (BF16_OVERFLOW_MIDPOINT - 2.0**104, 255.0),
        # Overflow midpoint: decoded weight rounds to ``inf`` before the GEMM.
        (BF16_OVERFLOW_MIDPOINT, 256.0),
    ],
)
def test_fp8_block_bf16_boundary_output_stays_finite(scale, expected_first, device_type):
    device = torch.device(device_type)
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


@_GPU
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


@pytest.mark.parametrize("device_type", _DEVICES)
def test_fp8_block_matmul_preserves_fp32_under_bf16_autocast(monkeypatch, device_type):
    device = torch.device(device_type)
    module = _block_module(BF16_OVERFLOW_MIDPOINT).to(device).eval()
    module.post_init()
    x = torch.zeros((2, IN_FEATURES), dtype=torch.float32, device=device)
    x[0, 0] = 2.0**-120
    if device_type == "cpu":
        # Substitute for the CUDA-only decode launch. Both dispatch and the
        # following Torch matmul still run through the regular forward.
        monkeypatch.setattr(module, "_block_decode_plan", lambda *_: (True, False))
        monkeypatch.setattr(
            fp8_impl, "fp8_block_decode",
            lambda weight, scale, *, block_size, inverse, dtype: (weight.float() * scale).to(dtype),
        )
    elif not module._block_decode_eligible(x, fused=False):
        pytest.skip("native single-pass FP8 block decode unavailable")

    expected = torch.zeros((2, OUT_FEATURES), dtype=torch.float32, device=device)
    expected[0, :] = 255.5
    with torch.inference_mode():
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
        with torch.autocast(device_type, dtype=torch.bfloat16):
            actual = module(x)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("execution", "scale_changed"),
    [
        pytest.param("capture", False, id="capture-warm"),
        pytest.param("capture", True, id="capture-stale"),
        pytest.param("compile", False, id="compile-warm"),
        pytest.param("compile", True, id="compile-stale"),
        pytest.param("export", True, id="export-stale"),
    ],
)
def test_bf16_block_range_bound_matches_scale_in_graph(monkeypatch, execution, scale_changed):
    module = _block_module(1.003).eval()
    module.post_init()
    # Exercise the GPU range decision with a real CPU decode and matmul.
    eligible = partial(module._native_gemm_eligible, device_type="cuda")
    monkeypatch.setattr(module, "_native_gemm_eligible", eligible)
    assert eligible(torch.empty(0, dtype=torch.bfloat16))

    # A scale change after warmup invalidates the bound before the first forward.
    if scale_changed:
        module.weight_scale_inv.fill_(BF16_OVERFLOW_MIDPOINT)
    x = torch.zeros((2, IN_FEATURES), dtype=torch.bfloat16)
    x[0, 0] = 1.5 * 2.0**-120
    expected = torch.zeros((2, OUT_FEATURES), dtype=x.dtype)
    # A warm bound lets the decoded weight round to 1.0. The stale bound
    # needs FP32, where the product is 383.25 and rounds to 384 in BF16.
    expected[0, :] = 384.0 if scale_changed else x[0, 0]

    if execution == "capture":
        monkeypatch.setattr(fp8_impl, "_probe_must_wait", lambda: True)
        forward = module
    elif execution == "compile":
        forward = torch.compile(module, backend="eager", fullgraph=True)
    else:
        forward = torch.export.export(module, (x,), strict=False).module()
    with torch.inference_mode():
        actual = forward(x)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
