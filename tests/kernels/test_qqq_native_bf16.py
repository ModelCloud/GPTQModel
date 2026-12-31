# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native QQQ W4A8 BF16 output epilogue.

``QQQLinear.CONSTRAINTS.dtypes`` used to be FP16-only, so a BF16 model either fell
back to the portable ``QQQTorchLinear`` (AUTO) or raised in the first forward
(explicit ``BACKEND.QQQ``). The native kernel now writes the activation dtype:
the same INT32 reduction and FP32 scales feed either a FP16 or a BF16 output
epilogue. These tests drive the real native forward and compare it with the
independent portable kernel and with a closed-form FP32 oracle.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, QQQTorchLinear
from gptqmodel.utils.qqq import qqq_gemm, qqq_runtime_available, qqq_runtime_error
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = pytest.mark.cuda

IN_FEATURES = 512
OUT_FEATURES = 256
GROUP_SIZE = 128
DTYPES = (torch.float16, torch.bfloat16)
GROUP_SIZES = (GROUP_SIZE, IN_FEATURES)  # grouped g128 and per-channel
ROWS = (1, 2, 16, 17, 64, 65, 128)


def _require_qqq():
    if not requires_nvidia_cuda():
        pytest.skip("NVIDIA CUDA required")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_runtime_available():
        pytest.skip(qqq_runtime_error() or "QQQ CUDA runtime unavailable")


def _build(cls, dtype, *, group_size=GROUP_SIZE, bias=False, seed=20261127):
    torch.manual_seed(seed)
    linear = torch.nn.Linear(
        IN_FEATURES, OUT_FEATURES, bias=bias, dtype=dtype
    )
    with torch.no_grad():
        linear.weight.normal_(0, 0.03)
        if bias:
            linear.bias.normal_(0, 0.05)
    module = cls(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=bias,
    )
    if group_size == IN_FEATURES:
        # Per-channel: the module stores one scale per output row.
        scales = torch.rand(OUT_FEATURES, 1, dtype=torch.float16) * 0.02 + 0.01
        module.pack(linear, scales)
    else:
        groups = IN_FEATURES // group_size
        scales = torch.rand(OUT_FEATURES, groups, dtype=torch.float16) * 0.02 + 0.01
        channels = torch.rand(OUT_FEATURES, dtype=torch.float32) * 0.002 + 0.001
        module.pack(linear, scales, channels)
    module.post_init()
    return module


def _assert_close_to_portable(native, portable, x, *, rtol=2e-2, atol=2e-2):
    with torch.inference_mode():
        actual = native(x.cuda()).cpu()
        expected = portable(x)

    assert actual.dtype == x.dtype
    assert expected.dtype == x.dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol)
    rel = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
    assert rel < 1e-2, f"native QQQ diverged from QQQ_TORCH (rel={rel.item():.3e})"
    return actual


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("rows", ROWS)
def test_native_forward_matches_the_portable_kernel(dtype, group_size, rows):
    """Decode and prefill rows, both quantized scale layouts, both 16-bit dtypes."""

    _require_qqq()
    native = _build(QQQLinear, dtype, group_size=group_size).cuda().eval()
    portable = _build(QQQTorchLinear, dtype, group_size=group_size).eval()
    x = torch.randn(rows, IN_FEATURES, dtype=dtype) * 0.5

    _assert_close_to_portable(native, portable, x)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", GROUP_SIZES)
def test_native_bias_joins_the_wide_epilogue(dtype, group_size):
    """The bias is added in FP32 before the only output cast."""

    _require_qqq()
    native = _build(QQQLinear, dtype, group_size=group_size, bias=True).cuda().eval()
    portable = _build(QQQTorchLinear, dtype, group_size=group_size, bias=True).eval()
    x = torch.randn(17, IN_FEATURES, dtype=dtype) * 0.5

    actual = _assert_close_to_portable(native, portable, x)
    assert torch.isfinite(actual).all()


def _build_constant(dtype, weight, scale, bias, *, in_features=128, group_size=-1):
    out_features = 128
    linear = torch.nn.Linear(
        in_features, out_features, bias=bias is not None, dtype=dtype
    )
    with torch.no_grad():
        linear.weight.fill_(weight)
        if bias is not None:
            linear.bias.fill_(bias)
    module = QQQLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias is not None,
    )
    scales = torch.full((out_features, in_features // module.group_size), scale, dtype=torch.float32)
    channels = None
    if module.group_size != in_features:
        channels = torch.full((out_features,), scale / 16, dtype=torch.float32)
    module.pack(linear, scales, channels)
    module.post_init()
    return module.cuda().eval()


def _constant_oracle(x, weight, bias):
    matrix = torch.full(
        (128, 128), weight, dtype=torch.float32, device=x.device
    )
    acc = x.float() @ matrix.t()
    if bias is not None:
        acc = acc + bias
    return acc.to(x.dtype)


@pytest.mark.parametrize("bias", [None, -20480.0])
def test_native_bf16_wide_epilogue_stays_finite(bias):
    """71680 is outside the FP16 range but a finite BF16 value.

    A BF16 output epilogue must keep the pre-bias reduction in FP32 and round
    once; an FP16 narrow would have produced ``inf`` before the bias ran.
    """

    _require_qqq()
    module = _build_constant(torch.bfloat16, weight=70.0, scale=10.0, bias=bias)
    x = torch.full((8, 128), 8.0, dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        out = module(x)

    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert torch.equal(out, _constant_oracle(x, 70.0, bias))
    if bias is None:
        assert out[0, 0].item() == 71680.0
        assert out[0, 0].item() > torch.finfo(torch.float16).max


@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize("bias", [None, -(2.0**125)])
def test_native_bf16_recovers_finite_scaled_accumulation(group_size, bias):
    _require_qqq()
    in_features = 256
    weight = 2.0**119
    module = _build_constant(
        torch.bfloat16, weight, weight, bias, in_features=in_features, group_size=group_size
    )
    x = torch.full((2, in_features), 0.5, dtype=torch.bfloat16, device="cuda")
    x[1].neg_()

    # Each weight decodes to INT8 code 16 with a channel scale of 2**115.
    # The 256 products with activation code 127 overflow when scaled by the
    # channel scale first. The exact dot products are finite: +/-2**126.
    dot = in_features * 0.5 * weight
    expected = torch.tensor(
        [dot + (bias or 0), -dot + (bias or 0)], dtype=x.dtype, device=x.device
    ).unsqueeze(1).expand(-1, module.out_features)

    with torch.inference_mode():
        actual = module(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_native_strided_activation_matches_the_contiguous_call(dtype):
    """A transposed prefill view must be packed before the native GEMM (#4740)."""

    _require_qqq()
    module = _build(QQQLinear, dtype).cuda().eval()
    base = torch.randn(IN_FEATURES, 17, dtype=dtype, device="cuda")
    x = base.t()
    assert not x.is_contiguous()

    with torch.inference_mode():
        strided = module(x)
        contiguous = module(x.contiguous())

    torch.testing.assert_close(strided, contiguous, rtol=0, atol=0)


def test_native_bf16_keeps_the_packed_weight_storage():
    """The BF16 epilogue reads the INT32 INT4 payload; it never expands it."""

    _require_qqq()
    module = _build(QQQLinear, torch.bfloat16).cuda().eval()
    packed = module.B.clone()
    assert module.B.dtype == torch.int32

    module(torch.randn(4, IN_FEATURES, dtype=torch.bfloat16, device="cuda"))

    assert module.B.dtype == torch.int32
    assert torch.equal(module.B, packed)


def test_native_rejects_fp32_activations():
    """Only the 16-bit epilogues exist; FP32 must fail before the launch."""

    _require_qqq()
    module = _build(QQQLinear, torch.float16).cuda().eval()
    x = torch.randn(2, IN_FEATURES, dtype=torch.float32, device="cuda")

    with pytest.raises(NotImplementedError, match="FP16 and BF16"):
        module(x)


def test_native_op_rejects_an_unsupported_output_dtype():
    """The C++ entry point must not write through a non-16-bit ``D``."""

    _require_qqq()
    module = _build(QQQLinear, torch.float16).cuda().eval()
    x = torch.randn(2, IN_FEATURES, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        quant_a, s1 = module.dynamic_quant(x)
        D = torch.empty(2, OUT_FEATURES, dtype=torch.float32, device="cuda")
        with pytest.raises(RuntimeError, match="float16 or bfloat16"):
            qqq_gemm(
                quant_a,
                module.B,
                module._reduce_scratch(x.device),
                D,
                s1,
                module.s_channel,
                module.s_group,
                module._split_k_locks(x.device),
                bias=module._kernel_bias(x.device),
            )


def _expected_scratch_rows(rows: int, max_par: int) -> int:
    if rows <= 64:
        return rows
    return 64 * min(max_par, rows // 64)


def _native_gemm_with_scratch_rows(module, x, scratch_rows):
    quant_a, s1 = module.dynamic_quant(x)
    out = torch.empty(
        (x.shape[0], OUT_FEATURES), dtype=x.dtype, device=x.device
    )
    scratch = torch.empty(
        (scratch_rows, OUT_FEATURES), dtype=torch.int32, device=x.device
    )
    qqq_gemm(
        quant_a,
        module.B,
        scratch,
        out,
        s1,
        module.s_channel,
        module.s_group,
        module._split_k_locks(x.device),
        max_par=module.max_par,
    )
    return out


@pytest.mark.parametrize("rows", (1, 17, 49, 65))
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_native_minimal_reduce_scratch_matches_portable_oracle(
    dtype, group_size, rows
):
    """Minimal ``C`` rows must be accepted and match the portable oracle."""

    _require_qqq()
    native = _build(QQQLinear, dtype, group_size=group_size).cuda().eval()
    portable = _build(QQQTorchLinear, dtype, group_size=group_size).eval()
    x = torch.randn(rows, IN_FEATURES, dtype=dtype, device="cuda") * 0.5
    scratch_rows = _expected_scratch_rows(rows, native.max_par)

    with torch.inference_mode():
        actual = _native_gemm_with_scratch_rows(native, x, scratch_rows)
        expected = portable(x)

    assert actual.dtype == x.dtype
    assert expected.dtype == x.dtype
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=2e-2, atol=2e-2
    )
    rel = (
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-6)
    )
    assert rel < 1e-2, f"native QQQ diverged from QQQ_TORCH (rel={rel.item():.3e})"


@pytest.mark.parametrize("rows", (1, 17, 49, 65))
@pytest.mark.parametrize("group_size", GROUP_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_native_minimal_and_full_reduce_scratch_are_bitwise_equal(
    dtype, group_size, rows
):
    """The exact-row ``C`` allocation must not change any output bits."""

    _require_qqq()
    module = _build(QQQLinear, dtype, group_size=group_size).cuda().eval()
    x = torch.randn(rows, IN_FEATURES, dtype=dtype, device="cuda") * 0.5
    minimal_rows = _expected_scratch_rows(rows, module.max_par)

    with torch.inference_mode():
        minimal = _native_gemm_with_scratch_rows(module, x, minimal_rows)
        full = _native_gemm_with_scratch_rows(module, x, module.max_par * 64)

    assert torch.equal(minimal, full)
