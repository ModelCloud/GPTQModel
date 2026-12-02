# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Full-format GGUF coverage: pack -> dequantize -> linear forward.

Every alias in ``_GGUF_BITS_ALIAS_TO_TENSOR_QTYPE`` must quantize a weight
matrix, dequantize back to float, and run through both the torch and the
native ggml CPU kernels without leaving the quantized representation.
"""

from __future__ import annotations

import ctypes
import functools
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

import gptqmodel.nn_modules.qlinear.gguf_cpp as gguf_cpp
from gptqmodel.nn_modules.qlinear.gguf import (
    _GGUF_AVAILABLE,
    _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE,
    _GGUF_FP16_HEADER_FIELDS,
    _GGUF_QUANT_QTYPES,
    _GGUF_TYPE_INFO,
    GGUFTorchLinear,
    _check_packed_fp16_fields,
    _clamp_fp16_scale,
    _dequantize_gguf_tensor_numpy,
    _pack_gguf_tensor_numpy,
    _quantize_gguf_tensor_numpy,
    _repair_simple_scale_underflow,
)
from gptqmodel.nn_modules.qlinear.gguf_cpp import (
    GGUFCppKernel,
    _get_ggml_bridge,
    _require_llama_cpp,
)
from gptqmodel.quantization.config import (
    FORMAT,
    GGUFBits,
    GGUFConfig,
    QuantizeConfig,
    _gguf_bits_from_components,
    _normalize_gguf_public_format,
)
from gptqmodel.utils import internal_gguf as ig
from gptqmodel.utils.kernel import KernelConfig, configure_kernel


# llama-cpp-python is imported on demand by the kernel now, so load it here
# before the module-level skip guards below read `_llama_cpp_lib`.
_require_llama_cpp()
from gptqmodel.nn_modules.qlinear.gguf_cpp import _llama_cpp_lib  # noqa: E402


if _GGUF_AVAILABLE:
    import gguf as gguf_lib
else:
    gguf_lib = None


ALL_ALIASES = sorted(_GGUF_BITS_ALIAS_TO_TENSOR_QTYPE)
# KV-cache/auxiliary types have no upstream mul_mat kernel; the torch path is
# the reference implementation for them.
_GGML_MATMUL_SKIP_QTYPES = {"Q8_1", "Q8_K"}
# Formats whose dequantizer is only in our internal table (gguf_lib lacks them).
_GGUF_LIB_SKIP_QTYPES = {"Q1_0", "Q1_0_g128", "Q2_0", "Q8_1", "Q8_K"}
# Forward tolerance vs a native fp32 Linear, keyed on effective bits/weight.
# <=2bpw formats (1-bit, ternary, iq1/iq2, q2_0) quantize aggressively.
def _forward_rel_bound(alias: str) -> float:
    if alias.startswith(("iq1", "q1_0", "tq")) or alias == "q2_0":
        return 1.5
    if alias.startswith(("iq2", "iq3", "q2_k", "q3_k")):
        return 1.0
    return 0.5


def _visible_one_ulp(dtype: torch.dtype, expected: torch.Tensor) -> float:
    """Largest one-step rounding error of ``expected`` at ``dtype``.

    ``expected`` is already the once-rounded visible result, so the kernel is
    allowed at most the adjacent representable step (which also covers the
    FP16/BF16 subnormal range). Kernels may not accumulate in the activation
    dtype and then round again.
    """
    upper = torch.nextafter(expected, torch.full_like(expected, float("inf")))
    # ``nextafter`` runs in ``dtype``, so the step is that dtype's ulp (it also
    # reports the fixed step of zero and subnormal values).
    step = (upper.float() - expected.float()).abs()
    return float(max(step.max().item(), torch.finfo(dtype).tiny))


@functools.lru_cache(maxsize=None)
def _cpp_kernel_unavailable_reason() -> str:
    """Why the llama.cpp-backed CPU kernel cannot run on this host, if it cannot.

    ``llama_cpp`` can import while its shared library still fails to load (for
    example a wheel built against a different CUDA runtime). The bridge probe is
    the honest check: a kernel that cannot construct is unavailable, not broken.
    """

    try:
        _get_ggml_bridge()
        GGUFCppKernel(
            bits="q4_0", group_size=-1, sym=True, desc_act=False,
            in_features=32, out_features=16,
        )
    except Exception as exc:  # noqa: BLE001 - optional native dependency
        return f"{type(exc).__name__}: {exc}"
    return ""


@functools.lru_cache(maxsize=None)
def _quantizer_available(qtype: str) -> bool:
    """Whether this host can *produce* ``qtype`` (not merely decode it).

    ``_quantize_gguf_tensor_numpy`` prefers ``gguf``'s reference quantizer, then
    the internal numpy fallback, then llama.cpp's ggml runtime. Formats outside
    that coverage would otherwise fail with a dependency ``NotImplementedError``
    instead of skipping, which hides real regressions behind an unrelated
    environment gap.
    """

    block = _GGUF_TYPE_INFO[qtype]["block_size"]
    probe = np.zeros((1, block), dtype=np.float32)
    probe[0, 0] = 1.0
    try:
        _quantize_gguf_tensor_numpy(probe, qtype)
    except NotImplementedError:
        return False
    return True


def _dequantizer_unavailable(qtype: str) -> bool:
    """Whether this host cannot decode ``qtype`` at all."""

    type_size = _GGUF_TYPE_INFO[qtype]["type_size"]
    try:
        _dequantize_gguf_tensor_numpy(np.zeros((1, type_size), np.uint8), qtype)
    except NotImplementedError:
        return True
    return False


def _skip_without_quantizer(qtype: str) -> None:
    if not _quantizer_available(qtype):
        pytest.skip(
            f"no quantizer for {qtype} on this host: the `gguf` reference package "
            f"is {'installed' if _GGUF_AVAILABLE else 'missing'}, the numpy fallback "
            "does not implement it, and llama.cpp's ggml runtime is "
            f"{'available' if _llama_cpp_lib is not None else 'unavailable'}"
        )


def _weight_rows(qtype: str) -> int:
    return max(1, _GGUF_TYPE_INFO[qtype]["block_size"] // 64)


def _lin_and_x(in_features):
    torch.manual_seed(0)
    lin = torch.nn.Linear(in_features, 16, bias=False)
    lin.weight.data = torch.randn(16, in_features) * 0.05
    x = torch.randn(4, in_features)
    return lin, x


def _reference_dequantize(packed, qtype):
    if qtype not in _GGUF_LIB_SKIP_QTYPES:
        if gguf_lib is None:
            pytest.skip("gguf package required for the independent oracle")
        return torch.from_numpy(gguf_lib.dequantize(packed, gguf_lib.GGMLQuantizationType[qtype]))
    blocks = torch.from_numpy(packed.copy()).reshape(-1, _GGUF_TYPE_INFO[qtype]["type_size"])
    if qtype in {"Q8_1", "Q8_K"}:
        scale_bytes = 2 if qtype == "Q8_1" else 4
        scale_dtype = torch.float16 if qtype == "Q8_1" else torch.float32
        scale = blocks[:, :scale_bytes].contiguous().view(scale_dtype).float()
        width = _GGUF_TYPE_INFO[qtype]["block_size"]
        codes = blocks[:, 4:4 + width].contiguous().view(torch.int8).float()
    else:
        # Sign-only and Q2_0 pack consecutive codes into each byte, low bits first.
        scale = blocks[:, :2].contiguous().view(torch.float16).float()
        shifts = torch.arange(8) if qtype.startswith("Q1_0") else torch.arange(0, 8, 2)
        mask = 1 if qtype.startswith("Q1_0") else 3
        codes = ((blocks[:, 2:, None].int() >> shifts[None, None, :]) & mask).flatten(1).float()
        codes = codes * 2 - 1 if mask == 1 else codes - 1
    return (scale * codes).reshape(packed.shape[0], -1)


def _cpp_from_torch(module):
    cpp = GGUFCppKernel(
        bits=module.bits, group_size=-1, sym=True, desc_act=False,
        in_features=module.in_features, out_features=module.out_features,
        bias=module.bias is not None,
    )
    cpp.load_state_dict(module.state_dict())
    return cpp.eval()


_Q8_1_HEADER_BYTES = 4
_Q8_1_OVERFLOW_BLOCKS = [
    # 32 x 3000: d = 23.62 is finite in FP16, but s = 96000 is not.
    pytest.param(np.full(32, 3000.0, dtype=np.float32), "auxiliary scale-sum s", id="scale-sum-3000"),
    # FP16 rounds 65536 up to inf, while its neighbouring 65504 is still finite.
    pytest.param(np.full(32, 2048.0, dtype=np.float32), "auxiliary scale-sum s", id="scale-sum-2048"),
    pytest.param(np.full(32, -2048.0, dtype=np.float32), "auxiliary scale-sum s", id="scale-sum-neg-2048"),
    # 1e7 makes the block scale itself leave the FP16 range.
    pytest.param(np.full(32, 1e7, dtype=np.float32), "block scale d", id="block-scale-1e7"),
]
_Q8_1_ACCEPTED_BLOCKS = [
    # 2047 * 32 = 65504 exactly: the largest finite FP16 scale-sum.
    pytest.param(np.full(32, 2047.0, dtype=np.float32), id="scale-sum-max-finite"),
    pytest.param(np.full(32, -2047.0, dtype=np.float32), id="scale-sum-max-finite-negative"),
    pytest.param(np.zeros(32, dtype=np.float32), id="zero-block"),
    pytest.param(np.linspace(-1.0, 1.0, 32, dtype=np.float32), id="ordinary-block"),
]


def _q8_1_fields(packed: np.ndarray):
    blocks = np.asarray(packed, dtype=np.uint8).reshape(-1, _GGUF_TYPE_INFO["Q8_1"]["type_size"])
    scale = blocks[:, :2].copy().view(np.float16).reshape(-1)
    scale_sum = blocks[:, 2:4].copy().view(np.float16).reshape(-1)
    codes = blocks[:, _Q8_1_HEADER_BYTES:].copy().view(np.int8).reshape(-1, 32)
    return scale, scale_sum, codes


@pytest.mark.parametrize("block,reason", _Q8_1_OVERFLOW_BLOCKS)
def test_q8_1_rejects_auxiliary_fields_that_overflow_fp16(block, reason):
    """Q8_1 must not publish an FP16 ``d``/``s`` header that rounds to infinity.

    ``d = max|x| / 127`` is finite for all of these blocks, so checking only the
    decoded weight or ``d`` accepts them. The auxiliary ``s = d * sum(qs)`` is
    what leaves FP16 range, and any reader that folds ``s`` into its dot product
    then produces a non-finite result. The format's header dtype is fixed, so
    the packer fails closed with the offending field named instead of emitting
    an unreadable block.
    """

    _skip_without_quantizer("Q8_1")
    weight = block.reshape(1, -1)

    with pytest.raises(ValueError) as excinfo:
        _quantize_gguf_tensor_numpy(weight, "Q8_1")

    message = str(excinfo.value)
    assert "Q8_1" in message
    assert reason in message
    assert "block 0 of 1" in message
    with np.errstate(over="ignore", invalid="ignore"):
        expected_scale = np.abs(block).max() / np.float32(127.0)
        expected_sum = np.float32(sum(np.copysign(
            np.trunc(np.abs(block / expected_scale))
            + (np.abs(block / expected_scale) - np.trunc(np.abs(block / expected_scale)) >= 0.5),
            block,
        ).astype(np.int32))) * expected_scale
    assert np.isfinite(expected_scale)
    if reason == "auxiliary scale-sum s":
        # The reported trigger is the auxiliary field: d stays finite while the
        # independently computed scale-sum does not.
        assert np.isfinite(np.float16(expected_scale))
        assert not np.isfinite(np.float16(expected_sum))
    else:
        assert not np.isfinite(np.float16(expected_scale))


def test_q8_1_reports_the_first_unrepresentable_block():
    """A mixed matrix must name the failing block, not the first accepted one."""

    _skip_without_quantizer("Q8_1")
    weight = np.zeros((1, 64), dtype=np.float32)
    weight[0, :32] = 1.0
    weight[0, 32:] = 3000.0

    with pytest.raises(ValueError) as excinfo:
        _quantize_gguf_tensor_numpy(weight, "Q8_1")

    message = str(excinfo.value)
    assert "block 1 of 2" in message
    assert "scale-sum s" in message


def test_q8_1_rejects_packed_bytes_with_a_nonfinite_header():
    """The shared entry point validates bytes from any packer, not just the fallback."""

    from gptqmodel.nn_modules.qlinear.gguf import _check_packed_q8_1_fields

    packed = np.zeros((1, _GGUF_TYPE_INFO["Q8_1"]["type_size"]), dtype=np.uint8)
    # block_q8_1 stores fp16 d first, then fp16 s; 0x7C00 is positive infinity.
    packed[0, :4] = np.array([0x0000, 0x7C00], dtype=np.uint16).view(np.uint8)
    with pytest.raises(ValueError, match=r"auxiliary scale-sum s.*block 0 of 1"):
        _check_packed_q8_1_fields(packed)

    packed[0, :4] = np.array([0x7C00, 0x0000], dtype=np.uint16).view(np.uint8)
    with pytest.raises(ValueError, match=r"block scale d.*block 0 of 1"):
        _check_packed_q8_1_fields(packed)

    _check_packed_q8_1_fields(
        _quantize_gguf_tensor_numpy(np.full((1, 32), 2047.0, dtype=np.float32), "Q8_1")
    )


@pytest.mark.parametrize("block", _Q8_1_ACCEPTED_BLOCKS)
def test_q8_1_in_range_fields_stay_bit_exact(block):
    """Blocks that fit FP16 must keep the existing ggml bit layout and values."""

    _skip_without_quantizer("Q8_1")
    weight = block.reshape(1, -1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        packed = _quantize_gguf_tensor_numpy(weight, "Q8_1")

    overflow_warnings = [
        str(item.message)
        for item in caught
        if issubclass(item.category, RuntimeWarning) and "overflow" in str(item.message)
    ]
    assert not overflow_warnings, overflow_warnings

    scale, scale_sum, codes = _q8_1_fields(packed)
    assert np.isfinite(scale).all()
    assert np.isfinite(scale_sum).all()
    float32_scale = np.float32(np.abs(block).max() / np.float32(127.0))
    assert scale[0] == np.float16(float32_scale)
    # ``s`` is accumulated in FP32 from the unrounded scale and rounded once to
    # FP16, so comparing against a product of the stored FP16 scale would hide
    # the rounding ``ggml`` performs.
    np.testing.assert_array_equal(
        scale_sum[0],
        np.float16(np.float32(codes[0].astype(np.float32).sum()) * float32_scale),
    )
    # The scale-sum is a stored field, so the dequantized weight alone cannot
    # prove it was written correctly.
    expected = (scale[0].astype(np.float64) * codes[0].astype(np.float64))
    np.testing.assert_allclose(
        _dequantize_gguf_tensor_numpy(packed, "Q8_1")[0],
        expected,
        rtol=1e-6,
        atol=1e-6,
    )


# ``(qtype, divisor)`` for the two simple block formats whose stored scale is a
# bare FP16 ``d``. ``divisor`` maps a block's peak magnitude to the scale the
# packer casts, so the fixtures derive their inputs from FP16 itself rather than
# hardcoding magnitudes per format.
_SIMPLE_FP16_SCALE_QTYPES = [("Q4_0", 8.0), ("Q8_0", 127.0)]
_FP16_MAX = float(np.finfo(np.float16).max)
# FP16's finite range ends at 65504 and the next representable magnitude would
# be 65536, so 65520 is the rounding midpoint above which the cast overflows.
_FP16_OVERFLOW_MIDPOINT = 65520.0


def _simple_fp16_scale(block: np.ndarray, divisor: float) -> np.float64:
    """Independently derive the FP32 scale the packer casts for a block."""

    return np.float64(np.abs(block).max()) / np.float64(divisor)


def _packed_fp16_scale(packed: np.ndarray, qtype: str) -> np.ndarray:
    type_size = _GGUF_TYPE_INFO[qtype]["type_size"]
    blocks = np.asarray(packed, dtype=np.uint8).reshape(-1, type_size)
    # Both simple formats store the block scale in the first two bytes.
    return blocks[:, :2].copy().view(np.float16).reshape(-1)


@pytest.mark.parametrize("qtype,divisor", _SIMPLE_FP16_SCALE_QTYPES)
def test_simple_formats_reject_nonfinite_fp16_scale(qtype, divisor):
    """Q4_0/Q8_0 must not publish an FP16 block scale that rounds to ``inf``.

    Both blocks store ``d`` by casting a finite FP32 value. Above the FP16
    range that cast publishes ``inf``, and decoding multiplies it by a code that
    should be zero, turning a zero weight into ``NaN``. The installed ``gguf``
    reference packer and the NumPy fallback emit identical bytes, so the guard
    belongs to the shared exit and is asserted here on the packed bytes.
    """

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    block = np.full(block_size, np.float32(_FP16_OVERFLOW_MIDPOINT * divisor), dtype=np.float32)
    block[0] = 0.0

    with pytest.raises(ValueError) as excinfo:
        _quantize_gguf_tensor_numpy(block.reshape(1, -1), qtype)

    message = str(excinfo.value)
    assert qtype in message
    assert "block scale d" in message
    assert "block 0 of 1" in message
    assert "FP16" in message
    # The scale is finite in FP32 and leaves range only in the required cast.
    scale = _simple_fp16_scale(block, divisor)
    assert np.isfinite(scale)
    with np.errstate(over="ignore"):
        assert not np.isfinite(np.float16(scale))
    # The published bytes are exactly what decoding turns into ``inf``/``NaN``,
    # so a guard on the packed header is the only place that can stop them.
    with np.errstate(over="ignore", invalid="ignore"):
        unguarded = _pack_gguf_tensor_numpy(block.reshape(1, -1), qtype)
    assert not np.isfinite(_packed_fp16_scale(unguarded, qtype)).all()
    assert not np.isfinite(_dequantize_gguf_tensor_numpy(unguarded, qtype)).all()


@pytest.mark.parametrize("qtype,divisor", _SIMPLE_FP16_SCALE_QTYPES)
def test_simple_formats_keep_finite_fp16_scale(qtype, divisor):
    """The largest finite FP16 scale must still pack and keep its exact layout."""

    _skip_without_quantizer(qtype)
    block = np.zeros(_GGUF_TYPE_INFO[qtype]["block_size"], dtype=np.float32)
    block[1:] = np.float32(_FP16_MAX * divisor)
    weight = block.reshape(1, -1)

    with np.errstate(over="ignore"):
        packed = _quantize_gguf_tensor_numpy(weight, qtype)
        scale = _packed_fp16_scale(packed, qtype)
    assert np.isfinite(scale).all(), scale
    # The pre-cast scale is at the largest finite FP16 value; Q4_0 negates its
    # signed extremum, so the magnitude is what both formats must preserve.
    assert abs(float(scale[0])) == np.float16(_FP16_MAX)

    # In-range blocks keep the existing ggml layout: the guard may not rewrite
    # the published bytes, including when the reference package is installed.
    if _GGUF_AVAILABLE:
        pristine = gguf_lib.quantize(weight, gguf_lib.GGMLQuantizationType[qtype])
        np.testing.assert_array_equal(packed, pristine)


@pytest.mark.parametrize("qtype,divisor", _SIMPLE_FP16_SCALE_QTYPES)
def test_simple_formats_report_the_failing_block(qtype, divisor):
    """A mixed matrix names the failing block and steers callers to a wider format."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.zeros((1, block_size * 2), dtype=np.float32)
    weight[0, :block_size] = 1.0
    weight[0, block_size:] = np.float32(_FP16_OVERFLOW_MIDPOINT * divisor)

    with pytest.raises(ValueError) as excinfo:
        _quantize_gguf_tensor_numpy(weight, qtype)

    message = str(excinfo.value)
    assert "block 1 of 2" in message
    assert "block scale d" in message
    # The message must point at a wider stored field instead of implying the
    # GGUF layout can be widened.
    assert "Q8_K" in message


@pytest.mark.parametrize("qtype,divisor", _SIMPLE_FP16_SCALE_QTYPES)
def test_simple_formats_guard_covers_every_packer(qtype, divisor):
    """The shared exit validates bytes from the `gguf` package and the fallback."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.full((1, block_size), np.float32(_FP16_OVERFLOW_MIDPOINT * divisor), dtype=np.float32)

    gguf_module = sys.modules["gptqmodel.nn_modules.qlinear.gguf"]
    original = gguf_module._GGUF_AVAILABLE
    try:
        if _GGUF_AVAILABLE:
            # The reference package writes ``inf`` here, so a guard that only
            # inspected the NumPy fallback's intermediates would miss it.
            gguf_module._GGUF_AVAILABLE = True
            with pytest.raises(ValueError, match="block scale d"):
                _quantize_gguf_tensor_numpy(weight, qtype)
        gguf_module._GGUF_AVAILABLE = False
        with pytest.raises(ValueError, match="block scale d"):
            _quantize_gguf_tensor_numpy(weight, qtype)
    finally:
        gguf_module._GGUF_AVAILABLE = original


@pytest.mark.parametrize("qtype,divisor", _SIMPLE_FP16_SCALE_QTYPES)
def test_simple_formats_guard_reads_torch_packed_bytes(qtype, divisor):
    """The MLX packer returns a torch tensor, so the exit check must read one."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.full((1, block_size), np.float32(_FP16_OVERFLOW_MIDPOINT * divisor), dtype=np.float32)

    with np.errstate(over="ignore", invalid="ignore"):
        packed = _pack_gguf_tensor_numpy(weight, qtype)
    as_tensor = torch.from_numpy(np.ascontiguousarray(packed)).to(torch.uint8)
    with pytest.raises(ValueError, match="block scale d"):
        _check_packed_fp16_fields(as_tensor, qtype)
    # An in-range payload stays accepted on the same tensor entry point.
    _check_packed_fp16_fields(
        torch.from_numpy(
            np.ascontiguousarray(_pack_gguf_tensor_numpy(weight * 0.0, qtype))
        ).to(torch.uint8),
        qtype,
    )


# Simple blocks that store a bare FP16 scale, plus the byte offset of that
# field. Q4_1/Q5_1 also carry an FP16 offset; TQ1_0/TQ2_0 keep the scale last.
_SIMPLE_UNDERFLOW_D_OFFSETS = {
    "Q1_0": 0,
    "Q1_0_g128": 0,
    "Q2_0": 0,
    "Q4_0": 0,
    "Q4_1": 0,
    "Q5_0": 0,
    "Q5_1": 0,
    "Q8_0": 0,
    "Q8_1": 0,
    "IQ4_NL": 0,
    "TQ1_0": 52,
    "TQ2_0": 64,
}
_SIMPLE_UNDERFLOW_QTYPES = [
    "Q1_0",
    "Q1_0_g128",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q8_1",
    "IQ4_NL",
]
_SIMPLE_UNDERFLOW_AMPLITUDES = (1e-6, 1e-7, 1e-8, float(np.finfo(np.float16).tiny))


def _simple_underflow_block(qtype: str, amplitude: float) -> np.ndarray:
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    block = np.full(block_size, np.float32(amplitude), dtype=np.float32)
    block[0] = np.float32(-amplitude)
    return block.reshape(1, -1)


def _packed_simple_scale(packed: np.ndarray, qtype: str) -> np.ndarray:
    type_size = _GGUF_TYPE_INFO[qtype]["type_size"]
    blocks = np.asarray(packed, dtype=np.uint8).reshape(-1, type_size)
    offset = _SIMPLE_UNDERFLOW_D_OFFSETS[qtype]
    return blocks[:, offset : offset + 2].copy().view(np.float16).reshape(-1)


def test_clamp_fp16_scale_preserves_sign_and_zero():
    minimum = np.float32(2.0**-24)
    values = np.array([1e-8, -1e-8, 0.0, 1.0, minimum, -minimum], dtype=np.float32)
    clamped = _clamp_fp16_scale(values)
    np.testing.assert_array_equal(
        clamped,
        np.array([minimum, -minimum, 0.0, 1.0, minimum, -minimum], dtype=np.float32),
    )


@pytest.mark.parametrize("qtype", sorted(_SIMPLE_UNDERFLOW_D_OFFSETS))
@pytest.mark.parametrize("amplitude", _SIMPLE_UNDERFLOW_AMPLITUDES)
def test_simple_formats_never_silently_zero_a_nonzero_block(qtype, amplitude):
    """A nonzero block decodes nonzero, or to zero only when that is nearest.

    A block whose peak is below half the smallest FP16 subnormal has no
    nearer representation than zero, so quantizing it to zero is correct.
    Anything larger must decode nonzero or fail closed, never publish ``d = 0``.
    """

    _skip_without_quantizer(qtype)
    weight = _simple_underflow_block(qtype, amplitude)

    try:
        packed = _quantize_gguf_tensor_numpy(weight, qtype)
    except ValueError as exc:
        message = str(exc)
        assert qtype in message
        assert "block 0 of 1" in message
        assert "FP16" in message
        assert "Q8_K" in message
        return

    stored = _packed_simple_scale(packed, qtype)
    assert stored[0] != 0, (qtype, amplitude, stored)
    decoded = _dequantize_gguf_tensor_numpy(packed, qtype)
    assert np.isfinite(decoded).all()
    if np.any(decoded != 0):
        return
    # Zero is the nearest representable block only below half the smallest
    # FP16 subnormal, the smallest nonzero magnitude any stored scale encodes.
    assert np.abs(weight).max() <= 2.0**-25, (qtype, amplitude, stored[0])


@pytest.mark.parametrize("qtype", _SIMPLE_UNDERFLOW_QTYPES)
@pytest.mark.parametrize("amplitude", (1e-6, 1e-7))
def test_simple_formats_repair_subnormal_scale(qtype, amplitude):
    """A representable tiny block keeps its sign instead of decoding to zero."""

    _skip_without_quantizer(qtype)
    weight = _simple_underflow_block(qtype, amplitude)
    packed = _quantize_gguf_tensor_numpy(weight, qtype)
    stored = _packed_simple_scale(packed, qtype)
    assert stored[0] != 0
    decoded = _dequantize_gguf_tensor_numpy(packed, qtype)
    assert np.any(decoded != 0)
    # The clamped scale is the smallest representable one, so the decoded peak
    # may round up or down but must stay in the same order of magnitude.
    peak = float(np.abs(decoded).max())
    assert 0.25 * amplitude <= peak <= 4.0 * amplitude


@pytest.mark.parametrize("qtype", _SIMPLE_UNDERFLOW_QTYPES)
def test_simple_underflow_repair_leaves_normal_blocks_byte_identical(qtype):
    """Only the underflowed block is rewritten; in-range bytes stay unchanged."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    normal = np.linspace(-1.0, 1.0, block_size, dtype=np.float32).reshape(1, -1)
    mixed = np.concatenate([normal, _simple_underflow_block(qtype, 1e-7)], axis=1)

    pristine = _pack_gguf_tensor_numpy(normal, qtype)
    packed = _quantize_gguf_tensor_numpy(mixed, qtype)
    type_size = _GGUF_TYPE_INFO[qtype]["type_size"]
    np.testing.assert_array_equal(packed[:, :type_size], pristine[:, :type_size])


@pytest.mark.parametrize("qtype", ["Q4_1", "Q5_1"])
def test_simple_offset_underflow_is_repaired(qtype):
    """An FP16 ``m`` below the subnormal range must not erase a small element."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.ones((1, block_size), dtype=np.float32)
    weight[0, 0] = 1e-8

    packed = _quantize_gguf_tensor_numpy(weight, qtype)
    decoded = _dequantize_gguf_tensor_numpy(packed, qtype)
    assert decoded[0, 0] != 0
    assert np.isfinite(decoded).all()


@pytest.mark.parametrize("qtype", ["Q2_0", "Q4_0", "Q5_0", "Q8_0"])
def test_simple_formats_accept_blocks_whose_nearest_value_is_zero(qtype):
    """A block far below the smallest code step quantizes to zero, not an error.

    OLMoE-1B-7B has a Q4_0 block with peak 3.838e-10 (dead-channel rounding).
    Its scale clamps to the smallest FP16 subnormal (5.96e-8), every code is
    the zero code, and zero is the nearest representable block: the max error
    is the source peak, while the nearest nonzero code would be ~155x worse.
    """

    _skip_without_quantizer(qtype)
    peak = 3.838e-10
    weight = _simple_underflow_block(qtype, peak)

    packed = _quantize_gguf_tensor_numpy(weight, qtype)

    stored = _packed_simple_scale(packed, qtype)
    assert stored[0] != 0
    decoded = _dequantize_gguf_tensor_numpy(packed, qtype)
    assert not np.any(decoded != 0)
    assert np.abs(decoded - weight).max() <= peak


@pytest.mark.parametrize("qtype", ["Q4_0", "Q8_0"])
def test_simple_in_range_blocks_stay_byte_identical(qtype):
    """The zero-nearest allowance must not touch a representable block."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.linspace(-1.0, 1.0, block_size, dtype=np.float32).reshape(1, -1)

    assert np.array_equal(
        _quantize_gguf_tensor_numpy(weight, qtype),
        _pack_gguf_tensor_numpy(weight, qtype),
    )


def _q8_0_reference_bytes(weight: np.ndarray) -> np.ndarray:
    """Pack Q8_0 through the path that served it before native-first."""

    if _GGUF_AVAILABLE:
        return gguf_lib.quantize(weight, gguf_lib.GGMLQuantizationType.Q8_0)
    from gptqmodel.nn_modules.qlinear.gguf import _fallback_gguf_quantize

    return _fallback_gguf_quantize(weight, "Q8_0")


def test_q8_0_native_pack_bytes_match_the_reference_packer():
    """The native Q8_0 packer must emit the reference packer's exact bytes."""

    unavailable = _cpp_kernel_unavailable_reason()
    if unavailable:
        pytest.skip(f"GGUF C++ kernel unavailable: {unavailable}")

    rng = np.random.default_rng(0)
    blocks = [
        (rng.standard_normal((6, 32)) * 0.02).astype(np.float32),
        # d = 1.0 exactly, so these products land on exact half steps.
        np.array([[127.0, 2.5, 3.5, 0.5, -2.5, -3.5] + [0.0] * 26], dtype=np.float32),
        # Zero, signed zero, and a scale below the smallest FP16 subnormal.
        np.zeros((1, 32), dtype=np.float32),
        np.full((1, 32), -0.0, dtype=np.float32),
        np.array([[127.0 * 2.0**-30] + [-127.0 * 2.0**-30] + [0.0] * 30], dtype=np.float32),
        # Largest finite FP16 scale.
        np.array([[65504.0 * 127.0] + [-1.0] + [0.0] * 30], dtype=np.float32),
    ]
    weight = np.concatenate(blocks, axis=0)

    native = gguf_cpp._get_ggml_bridge().quantize_chunk(weight, "Q8_0")
    np.testing.assert_array_equal(native, _q8_0_reference_bytes(weight))


def test_q8_0_pack_tries_the_native_bridge_first(monkeypatch):
    """Q8_0 must call the bridge before the reference package."""

    unavailable = _cpp_kernel_unavailable_reason()
    if unavailable:
        pytest.skip(f"GGUF C++ kernel unavailable: {unavailable}")

    import gptqmodel.nn_modules.qlinear.gguf as gguf_module

    weight = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(2, 32)
    calls = []
    real = gguf_module._ggml_native_quantize

    def record(weight_, qtype):
        calls.append(qtype)
        return real(weight_, qtype)

    monkeypatch.setattr(gguf_module, "_ggml_native_quantize", record)
    packed = _pack_gguf_tensor_numpy(weight, "Q8_0")

    assert calls == ["Q8_0"]
    np.testing.assert_array_equal(packed, _q8_0_reference_bytes(weight))


def test_q8_0_pack_keeps_the_reference_fallback(monkeypatch):
    """Without the bridge, Q8_0 keeps the old reference-package bytes."""

    import gptqmodel.nn_modules.qlinear.gguf as gguf_module

    weight = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(2, 32)
    monkeypatch.setattr(gguf_module, "_ggml_native_quantize", lambda weight_, qtype: None)

    np.testing.assert_array_equal(
        _pack_gguf_tensor_numpy(weight, "Q8_0"),
        _q8_0_reference_bytes(weight),
    )


def test_q8_0_dequantize_tries_the_native_bridge_first(monkeypatch):
    """The native dequantizer serves Q8_0 and matches the NumPy fallback."""

    unavailable = _cpp_kernel_unavailable_reason()
    if unavailable:
        pytest.skip(f"GGUF C++ kernel unavailable: {unavailable}")

    import gptqmodel.nn_modules.qlinear.gguf as gguf_module

    weight = (np.arange(64, dtype=np.float32).reshape(2, 32) - 32.0) * 0.25
    packed = _pack_gguf_tensor_numpy(weight, "Q8_0")
    calls = []
    real = gguf_module._ggml_native_dequantize

    def record(data, qtype):
        calls.append(qtype)
        return real(data, qtype)

    monkeypatch.setattr(gguf_module, "_ggml_native_dequantize", record)
    decoded = _dequantize_gguf_tensor_numpy(packed, "Q8_0")

    assert calls == ["Q8_0"]
    monkeypatch.setattr(gguf_module, "_ggml_native_dequantize", lambda data, qtype: None)
    np.testing.assert_array_equal(decoded, _dequantize_gguf_tensor_numpy(packed, "Q8_0"))


def test_simple_underflow_reports_the_failing_block(monkeypatch):
    """A representable block whose repair lost its codes still fails closed."""

    qtype = "Q8_0"
    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO["Q8_0"]["block_size"]
    type_size = _GGUF_TYPE_INFO["Q8_0"]["type_size"]
    weight = np.ones((1, block_size * 3), dtype=np.float32)
    packed = np.asarray(_quantize_gguf_tensor_numpy(weight, qtype), dtype=np.uint8).copy()
    blocks = packed.reshape(-1, type_size)
    # Simulate the old underflow (stored d = 0) and a repair that still emits
    # an all-zero block for a source block that has representable values.
    blocks[1] = 0

    import gptqmodel.nn_modules.qlinear.gguf as gguf_module

    real_repack = gguf_module._repack_simple_blocks

    def lose_codes(rows, qtype_):
        return np.zeros_like(real_repack(rows, qtype_))

    monkeypatch.setattr(gguf_module, "_repack_simple_blocks", lose_codes)

    with pytest.raises(ValueError) as excinfo:
        gguf_module._repair_simple_scale_underflow(weight, packed, qtype)

    message = str(excinfo.value)
    assert "block 1 of 3" in message
    assert qtype in message
    assert "Q8_K" in message


def test_simple_large_scale_zero_codes_still_fail_closed():
    """All-zero codes under a large stored scale are lost codes, not zero-nearest.

    A block is checked for zero codes because its peak is below half its stored
    scale, so the stored scale cannot also be the bound for accepting zero: a
    packer that stores ``d = 1`` and rounds a 0.3-peak block to the zero code
    must fail closed. Zero is nearest only below half the smallest FP16
    subnormal, the smallest nonzero magnitude any stored scale can encode.
    """

    qtype = "Q8_0"
    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    type_size = _GGUF_TYPE_INFO[qtype]["type_size"]
    weight = np.ones((1, block_size * 3), dtype=np.float32)
    weight[0, block_size : 2 * block_size] = 0.3
    packed = np.asarray(_quantize_gguf_tensor_numpy(weight, qtype), dtype=np.uint8).copy()
    blocks = packed.reshape(-1, type_size)
    blocks[1, :2] = np.array([1.0], dtype=np.float16).view(np.uint8)
    blocks[1, 2:] = 0

    import gptqmodel.nn_modules.qlinear.gguf as gguf_module

    with pytest.raises(ValueError, match="block 1 of 3"):
        gguf_module._repair_simple_scale_underflow(weight, packed, qtype)


@pytest.mark.parametrize("qtype", sorted(_SIMPLE_UNDERFLOW_D_OFFSETS))
def test_simple_zero_block_stays_zero(qtype):
    """An all-zero source block stays zero."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.zeros((1, block_size), dtype=np.float32)
    packed = _quantize_gguf_tensor_numpy(weight, qtype)
    decoded = _dequantize_gguf_tensor_numpy(packed, qtype)
    assert not np.any(decoded != 0)


@pytest.mark.parametrize("qtype", ["Q4_0", "Q8_0", "Q8_1"])
def test_simple_underflow_repairs_every_packer(qtype, monkeypatch):
    """The shared exit repairs bytes from the reference package and the fallback."""

    _skip_without_quantizer(qtype)
    weight = _simple_underflow_block(qtype, 1e-7)

    gguf_module = sys.modules["gptqmodel.nn_modules.qlinear.gguf"]
    original = gguf_module._GGUF_AVAILABLE
    try:
        if _GGUF_AVAILABLE:
            gguf_module._GGUF_AVAILABLE = True
            packed = _quantize_gguf_tensor_numpy(weight, qtype)
            assert np.any(_dequantize_gguf_tensor_numpy(packed, qtype) != 0)
        if qtype == "Q8_0":
            # Q8_0 now tries the native bridge first; disable it so this test
            # still covers the reference package and the NumPy fallback.
            monkeypatch.setattr(gguf_module, "_ggml_native_quantize", lambda weight_, qtype_: None)
            if _GGUF_AVAILABLE:
                gguf_module._GGUF_AVAILABLE = True
                packed = _quantize_gguf_tensor_numpy(weight, qtype)
                assert np.any(_dequantize_gguf_tensor_numpy(packed, qtype) != 0)
        gguf_module._GGUF_AVAILABLE = False
        packed = _quantize_gguf_tensor_numpy(weight, qtype)
        assert np.any(_dequantize_gguf_tensor_numpy(packed, qtype) != 0)
    finally:
        gguf_module._GGUF_AVAILABLE = original


def _unclamped_sign_only_bytes(weight: np.ndarray, qtype: str) -> np.ndarray:
    """Pack sign-only bytes the way a producer without the FP16 clamp does."""

    info = _GGUF_TYPE_INFO[qtype]
    block_size = info["block_size"]
    blocks = np.ascontiguousarray(weight, dtype=np.float32).reshape(-1, block_size)
    scales = np.mean(np.abs(blocks), axis=-1).astype(np.float16, copy=False)
    sign_bits = np.packbits((blocks >= 0).astype(np.uint8), axis=-1, bitorder="little")
    packed = np.empty((blocks.shape[0], info["type_size"]), dtype=np.uint8)
    packed[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    packed[:, 2:] = sign_bits
    return packed


@pytest.mark.parametrize("qtype", ["Q1_0", "Q1_0_g128"])
@pytest.mark.parametrize("amplitude", (1.28e-7, 1e-7))
def test_sign_only_sparse_block_never_decodes_to_zero(qtype, amplitude):
    """A sparse block whose mean magnitude underflows must keep its signs."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.zeros((1, block_size), dtype=np.float32)
    weight[0, 0] = np.float32(amplitude)
    weight[0, 1] = np.float32(-amplitude)
    # Trigger proof: the mean-magnitude scale is below the smallest FP16
    # subnormal, so an unclamped cast publishes d = 0.
    assert float(np.mean(np.abs(weight))) < float(np.float16(2.0**-24))

    packed = _quantize_gguf_tensor_numpy(weight, qtype)
    stored = _packed_simple_scale(packed, qtype)
    assert stored[0] == np.float16(2.0**-24)
    decoded = _dequantize_gguf_tensor_numpy(packed, qtype)
    assert np.any(decoded != 0)
    assert np.isfinite(decoded).all()
    assert decoded[0, 0] > 0
    assert decoded[0, 1] < 0
    peak = float(np.abs(decoded).max())
    assert 0.25 * amplitude <= peak <= 4.0 * amplitude


@pytest.mark.parametrize("qtype", ["Q1_0", "Q1_0_g128"])
def test_sign_only_repair_rebuilds_an_unclamped_packers_bytes(qtype):
    """The shared exit repairs bytes from a packer that casts without clamping."""

    _skip_without_quantizer(qtype)
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.zeros((1, block_size), dtype=np.float32)
    weight[0, 0] = np.float32(1.28e-7)
    weight[0, 1] = np.float32(-1.28e-7)

    unclamped = _unclamped_sign_only_bytes(weight, qtype)
    assert _packed_simple_scale(unclamped, qtype)[0] == 0

    repaired = _repair_simple_scale_underflow(weight, unclamped, qtype)
    assert _packed_simple_scale(repaired, qtype)[0] != 0
    decoded = _dequantize_gguf_tensor_numpy(repaired, qtype)
    assert np.any(decoded != 0)
    assert decoded[0, 0] > 0
    assert decoded[0, 1] < 0


@pytest.mark.parametrize("alias,divisor", [("q4_0", 8.0), ("q8_0", 127.0)])
def test_simple_export_fails_before_publishing_a_checkpoint(alias, divisor):
    """The export packer must fail closed, not store an unreadable qweight.

    ``GGUFTorchLinear.pack_original`` is what an export writes into the module
    buffer that is later serialized. An out-of-range source block must raise
    there, before any checkpoint can contain the non-finite header, and an
    in-range block must still pack with the same bytes it always had.
    """

    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    in_features = _GGUF_TYPE_INFO[qtype]["block_size"]

    def build(peak: float) -> torch.nn.Linear:
        lin = torch.nn.Linear(in_features, 2, bias=False)
        with torch.no_grad():
            lin.weight.fill_(float(np.float32(peak)))
        return lin

    def module() -> GGUFTorchLinear:
        return GGUFTorchLinear(
            bits=alias,
            group_size=-1,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=2,
            bias=False,
            register_buffers=False,
        )

    out_of_range = module()
    with pytest.raises(ValueError, match="block scale d"):
        out_of_range.pack_original(build(_FP16_OVERFLOW_MIDPOINT * divisor), None, None)
    # The rejected pack must not publish any packed buffer at all.
    assert "qweight" not in out_of_range._buffers

    in_range = module()
    in_range.pack_original(build(_FP16_MAX * divisor), None, None)
    stored = _packed_fp16_scale(in_range.qweight.numpy(), qtype)
    assert np.isfinite(stored).all(), stored
    # The narrow path keeps the exact reference bytes; only out-of-range input
    # changes behavior.
    if _GGUF_AVAILABLE:
        reference = gguf_lib.quantize(
            in_range._weight_to_matrix(build(_FP16_MAX * divisor)).numpy().copy(),
            gguf_lib.GGMLQuantizationType[qtype],
        )
        np.testing.assert_array_equal(in_range.qweight.numpy(), reference)


@pytest.mark.parametrize("alias,divisor", [("q4_0", 8.0), ("q8_0", 127.0)])
def test_simple_in_range_export_round_trips_through_safetensors(tmp_path, alias, divisor):
    """An accepted export must stay readable after a real save and reload."""

    from safetensors.torch import load_file, save_file

    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    in_features = _GGUF_TYPE_INFO[qtype]["block_size"]

    def build() -> GGUFTorchLinear:
        module = GGUFTorchLinear(
            bits=alias,
            group_size=-1,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=2,
            bias=True,
        )
        lin = torch.nn.Linear(in_features, 2, bias=True)
        with torch.no_grad():
            lin.weight.fill_(float(np.float32(_FP16_MAX * divisor)))
            lin.bias.copy_(torch.tensor([1.0, -2.0]))
        module.pack_original(lin, None, None)
        return module

    source = build()
    path = tmp_path / f"{alias}.safetensors"
    save_file({name: value.contiguous() for name, value in source.state_dict().items()}, str(path))

    reloaded = GGUFTorchLinear(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=2,
        bias=True,
    )
    reloaded.load_state_dict(load_file(str(path)), strict=True)

    torch.testing.assert_close(reloaded.qweight, source.qweight, rtol=0, atol=0)
    torch.testing.assert_close(reloaded.bias, source.bias, rtol=0, atol=0)
    stored = _packed_fp16_scale(reloaded.qweight.numpy(), qtype)
    assert np.isfinite(stored).all(), stored
    decoded = _dequantize_gguf_tensor_numpy(reloaded.qweight.numpy(), qtype)
    assert np.isfinite(decoded).all()


# ---------------------------------------------------------------------------
# FP16 header fields for every block format
# ---------------------------------------------------------------------------

# Independent of ``_GGUF_FP16_HEADER_FIELDS``: these are the byte offsets and
# field names of the ggml block layouts that the decoders read. ``IQ1_M`` has no
# contiguous FP16 field; its scale is split across the high nibbles of the four
# uint16 words at the end of the block.
_EXPECTED_FP16_HEADER_FIELDS = {
    "Q1_0": ((0, "block scale d"),),
    "Q1_0_g128": ((0, "block scale d"),),
    "Q2_0": ((0, "block scale d"),),
    "Q4_0": ((0, "block scale d"),),
    "Q4_1": ((0, "block scale d"), (2, "block min m")),
    "Q5_0": ((0, "block scale d"),),
    "Q5_1": ((0, "block scale d"), (2, "block min m")),
    "Q8_0": ((0, "block scale d"),),
    "Q8_1": ((0, "block scale d"), (2, "auxiliary scale-sum s")),
    "Q2_K": ((80, "block scale d"), (82, "block min dmin")),
    "Q3_K": ((108, "block scale d"),),
    "Q4_K": ((0, "block scale d"), (2, "block min dmin")),
    "Q5_K": ((0, "block scale d"), (2, "block min dmin")),
    "Q6_K": ((208, "block scale d"),),
    "IQ1_S": ((0, "block scale d"),),
    "IQ2_XXS": ((0, "block scale d"),),
    "IQ2_XS": ((0, "block scale d"),),
    "IQ2_S": ((0, "block scale d"),),
    "IQ3_XXS": ((0, "block scale d"),),
    "IQ3_S": ((0, "block scale d"),),
    "IQ4_NL": ((0, "block scale d"),),
    "IQ4_XS": ((0, "block scale d"),),
    "TQ1_0": ((52, "block scale d"),),
    "TQ2_0": ((64, "block scale d"),),
}
_IQ1_M_SPLIT_SCALE_OFFSETS = (48, 50, 52, 54)
_NO_FP16_HEADER_QTYPES = {"MXFP4", "NVFP4", "Q8_K"}
# llama.cpp's IQ3 packers abort inside ggml on a float32-max input before they
# return bytes, so that peak cannot be exercised end-to-end in this process.
# The packed-byte guard test still covers both formats.
_FP32_MAX_ABORTING_QTYPES = {"IQ3_S", "IQ3_XXS"}
_QTYPE_TO_ALIAS = {
    qtype: alias for alias, qtype in _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE.items()
}


def test_fp16_header_table_covers_every_format_with_a_stored_field():
    """Every format with an FP16 header field is in the shared validation table."""

    expected = set(_GGUF_QUANT_QTYPES) - _NO_FP16_HEADER_QTYPES
    assert set(_GGUF_FP16_HEADER_FIELDS) | {"IQ1_M"} == expected
    for qtype, fields in _EXPECTED_FP16_HEADER_FIELDS.items():
        assert _GGUF_FP16_HEADER_FIELDS[qtype] == fields


@pytest.mark.parametrize(
    "qtype,offset,label",
    [
        (qtype, offset, label)
        for qtype, fields in _EXPECTED_FP16_HEADER_FIELDS.items()
        for offset, label in fields
    ],
)
def test_fp16_header_guard_rejects_each_nonfinite_field(qtype, offset, label):
    """A non-finite ``d``, ``dmin``, ``m`` or Q8_1 ``s`` must be named."""

    import gptqmodel.nn_modules.qlinear.gguf as gguf_module

    type_size = _GGUF_TYPE_INFO[qtype]["type_size"]
    blocks = np.zeros((1, type_size), dtype=np.uint8)
    # 0x7C00 is positive infinity in little-endian FP16.
    blocks[0, offset : offset + 2] = np.array([0x00, 0x7C], dtype=np.uint8)

    with pytest.raises(ValueError) as excinfo:
        gguf_module._check_packed_fp16_fields(blocks, qtype)

    message = str(excinfo.value)
    assert qtype in message
    assert label in message
    assert "block 0 of 1" in message


def test_fp16_header_guard_reconstructs_iq1_m_split_scale():
    """IQ1_M's nibble-split FP16 scale is validated even though it is not contiguous."""

    import gptqmodel.nn_modules.qlinear.gguf as gguf_module

    type_size = _GGUF_TYPE_INFO["IQ1_M"]["type_size"]
    blocks = np.zeros((2, type_size), dtype=np.uint8)
    # 0x7C00 (inf) is the high nibbles 0, 0, C, 7 of the four scale words: the
    # first word supplies bits 3..0 and the last word bits 15..12.
    for offset, nibble in zip(_IQ1_M_SPLIT_SCALE_OFFSETS, (0x0, 0x0, 0xC, 0x7)):
        blocks[1, offset + 1] |= np.uint8(nibble << 4)

    with pytest.raises(ValueError) as excinfo:
        gguf_module._check_packed_fp16_fields(blocks, "IQ1_M")
    message = str(excinfo.value)
    assert "IQ1_M" in message
    assert "block scale d" in message
    assert "block 1 of 2" in message

    # The same block with a finite scale is accepted, so this is not a blanket
    # rejection of IQ1_M.
    blocks[1] = 0
    gguf_module._check_packed_fp16_fields(blocks, "IQ1_M")


@pytest.mark.parametrize("qtype", sorted(_GGUF_QUANT_QTYPES))
@pytest.mark.parametrize(
    "peak", [1e9, float(np.finfo(np.float32).max)], ids=["1e9", "fp32-max"]
)
def test_every_format_rejects_or_decodes_finite(qtype, peak):
    """Out-of-range blocks must fail closed instead of publishing ``inf``/``NaN``."""

    _skip_without_quantizer(qtype)
    fp32_max = float(np.finfo(np.float32).max)
    if peak == fp32_max and qtype in _FP32_MAX_ABORTING_QTYPES:
        pytest.skip(
            "native ggml IQ3 packer aborts on a float32-max input before returning "
            "bytes; the packed-byte guard test covers this format"
        )
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    weight = np.zeros((1, block_size), dtype=np.float32)
    weight[0, 0] = np.float32(peak)
    if block_size > 1:
        weight[0, 1] = np.float32(-peak)

    try:
        packed = _quantize_gguf_tensor_numpy(weight, qtype)
    except ValueError as exc:
        message = str(exc)
        assert qtype in message
        assert "block 0 of 1" in message
        assert "FP16" in message
        return

    if qtype == "Q8_K" and peak == fp32_max:
        # Q8_K stores an FP32 scale, so its header is always finite. The FP32
        # code product can still leave float32 at this extreme input, which is
        # an input-range limit, not an FP16 header defect.
        header = np.asarray(packed, dtype=np.uint8).reshape(
            -1, _GGUF_TYPE_INFO[qtype]["type_size"]
        )[:, :4].copy().view(np.float32)
        assert np.isfinite(header).all()
    else:
        assert np.isfinite(_dequantize_gguf_tensor_numpy(packed, qtype)).all()


@pytest.mark.parametrize("qtype", sorted(_GGUF_QUANT_QTYPES))
def test_every_format_keeps_in_range_bytes_and_decodes_finite(qtype):
    """The guard must not reject or rewrite blocks that fit their stored fields."""

    _skip_without_quantizer(qtype)
    import gptqmodel.nn_modules.qlinear.gguf as gguf_module

    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    rng = np.random.default_rng(0)
    weight = (rng.standard_normal((1, block_size)) * 0.05).astype(np.float32)

    guarded = _quantize_gguf_tensor_numpy(weight, qtype)
    raw = gguf_module._pack_gguf_tensor_numpy(weight, qtype)
    np.testing.assert_array_equal(np.asarray(guarded), np.asarray(raw))
    assert np.isfinite(_dequantize_gguf_tensor_numpy(guarded, qtype)).all()


@pytest.mark.parametrize("qtype", sorted(_GGUF_QUANT_QTYPES - _NO_FP16_HEADER_QTYPES))
def test_every_format_export_fails_before_publishing(qtype):
    """An export must raise before any unreadable ``qweight`` is stored."""

    _skip_without_quantizer(qtype)
    alias = _QTYPE_TO_ALIAS[qtype]
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]

    module = GGUFTorchLinear(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=block_size,
        out_features=1,
        bias=False,
        register_buffers=False,
    )
    linear = torch.nn.Linear(block_size, 1, bias=False)
    with torch.no_grad():
        linear.weight.fill_(1e9)

    with pytest.raises(ValueError, match="FP16"):
        module.pack_original(linear, None, None)
    assert "qweight" not in module._buffers


@pytest.mark.parametrize("alias", ALL_ALIASES)
def test_gguf_quantize_dequantize_roundtrip(alias):
    """Pack every alias and verify dequant stays inside its precision budget."""
    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    info = _GGUF_TYPE_INFO[qtype]
    rows = _weight_rows(qtype)
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((rows, info["block_size"])).astype(np.float32)

    packed = _quantize_gguf_tensor_numpy(weight, qtype)
    assert packed.dtype == np.uint8
    assert packed.shape == (
        rows,
        weight.shape[1] // info["block_size"] * info["type_size"],
    )

    restored = _dequantize_gguf_tensor_numpy(packed, qtype)
    np.testing.assert_array_equal(restored.shape, weight.shape)
    np.testing.assert_allclose(
        np.abs(restored - weight).max(),
        0.0,
        atol=max(0.05, 0.75 * np.abs(weight).max()),
    )


@pytest.mark.parametrize("alias", ["q4_0", "q8_0"])
def test_simple_export_repairs_subnormal_scale(alias):
    """An export with a subnormal block keeps nonzero weights in the checkpoint."""

    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    in_features = _GGUF_TYPE_INFO[qtype]["block_size"]
    lin = torch.nn.Linear(in_features, 2, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1e-7)
        lin.weight[0, 0] = -1e-7

    module = GGUFTorchLinear(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=2,
        bias=False,
        register_buffers=False,
    )
    module.pack_original(lin, None, None)

    stored = _packed_simple_scale(module.qweight.numpy(), qtype)
    assert stored[0] != 0
    decoded = _dequantize_gguf_tensor_numpy(module.qweight.numpy(), qtype)
    assert np.any(decoded != 0)
    assert np.isfinite(decoded).all()


@pytest.mark.parametrize("alias", ["q4_0", "q8_0"])
def test_simple_underflow_export_forward_stays_nonzero(alias):
    """The repaired checkpoint must still produce a nonzero projection."""

    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    in_features = _GGUF_TYPE_INFO[qtype]["block_size"]
    lin = torch.nn.Linear(in_features, 2, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1e-7)
        lin.weight[0, 0] = -1e-7

    module = GGUFTorchLinear(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=2,
        bias=False,
        register_buffers=False,
    )
    module.pack_original(lin, None, None)

    x = torch.ones(1, in_features, dtype=torch.float32)
    with torch.no_grad():
        out = module(x)
    assert torch.isfinite(out).all()
    assert torch.any(out != 0)


@pytest.mark.parametrize("alias", ["q1_0", "q1_0_g128"])
def test_sign_only_underflow_export_forward_stays_nonzero(alias):
    """A sparse underflowed block must survive export into the checkpoint buffer."""

    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    in_features = _GGUF_TYPE_INFO[qtype]["block_size"]
    lin = torch.nn.Linear(in_features, 2, bias=False)
    with torch.no_grad():
        lin.weight.zero_()
        lin.weight[0, 0] = 1.28e-7
        lin.weight[1, 1] = -1.28e-7

    module = GGUFTorchLinear(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=2,
        bias=False,
        register_buffers=False,
    )
    module.pack_original(lin, None, None)

    stored = _packed_simple_scale(module.qweight.numpy(), qtype)
    assert stored[0] != 0
    decoded = _dequantize_gguf_tensor_numpy(module.qweight.numpy(), qtype)
    assert np.any(decoded != 0)

    x = torch.ones(1, in_features, dtype=torch.float32)
    with torch.no_grad():
        out = module(x)
    assert torch.isfinite(out).all()
    assert torch.any(out != 0)


@pytest.mark.parametrize("alias", ALL_ALIASES)
def test_gguf_dequantize_matches_native_and_reference(alias):
    """Our dequantizer must agree bit-exactly with ggml and the `gguf` package."""
    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    info = _GGUF_TYPE_INFO[qtype]
    rng = np.random.default_rng(1)
    weight = rng.standard_normal((2, info["block_size"])).astype(np.float32)
    packed = _quantize_gguf_tensor_numpy(weight, qtype)
    ours = _dequantize_gguf_tensor_numpy(packed, qtype)

    expected = _reference_dequantize(packed, qtype).numpy()

    np.testing.assert_allclose(ours, expected, rtol=1e-6, atol=1e-6)

    bridge = None
    try:
        bridge = _get_ggml_bridge()
    except (ImportError, OSError, RuntimeError):
        # llama-cpp-python is optional: when absent, the ggml-native
        # assertions below are skipped and only the `gguf` oracle runs.
        pass
    if bridge is not None and qtype != "Q8_1":
        ggml_out = bridge.dequantize_rows(
            packed,
            qtype,
            (2, packed.shape[1] // info["type_size"] * info["block_size"]),
        )
        np.testing.assert_allclose(ggml_out, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("alias", ALL_ALIASES)
def test_gguf_torch_linear_forward(alias):
    """GGUFTorchLinear packs a Linear and stays close to the fp32 reference."""
    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    block = _GGUF_TYPE_INFO[qtype]["block_size"]
    lin, x = _lin_and_x(block)

    module = GGUFTorchLinear(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=block,
        out_features=16,
        bias=False,
        register_buffers=False,
    )
    module.pack_original(linear=lin, scales=None, zeros=None, g_idx=None)
    module.post_init()

    # Weights must stay quantized between forwards (AGENTS.md storage rule):
    # the buffer is uint8-packed, never a dense float weight.
    assert module.qweight.dtype == torch.uint8
    packed_bytes = module.qweight.numel()
    dense_bytes = 16 * block * 4
    assert packed_bytes < dense_bytes

    ref = lin(x)
    out = module(x)
    assert out.shape == ref.shape
    err = (out - ref).abs().mean()
    assert err <= max(0.02, _forward_rel_bound(alias) * ref.abs().mean())


@pytest.mark.parametrize("alias", ["q1_0", "q1_0_g128"])
def test_sign_only_padding_keeps_tail_block_scale(alias):
    """Zero padding must not shrink the final partial block's scale (#5842).

    The sign-only encoder stores one scale per block: the mean magnitude over
    its 128 columns. Padding the source with synthetic zeros therefore diluted
    the tail block by the real/padded ratio, even though the forward path
    always zero-pads activations and the wire format can hold the real mean.
    """
    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    _skip_without_quantizer(qtype)
    info = _GGUF_TYPE_INFO[qtype]
    block = info["block_size"]
    in_features = block + 8
    out_features = 4
    lin = torch.nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1.0)

    module = GGUFTorchLinear(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        register_buffers=False,
    )
    module.pack_original(linear=lin, scales=None, zeros=None, g_idx=None)
    module.post_init()
    assert module.padded_in_features == 2 * block

    for row in range(out_features):
        scales = [
            module.qweight[row, start:start + 2].contiguous().view(torch.float16).item()
            for start in (0, info["type_size"])
        ]
        assert scales == [1.0, 1.0]

    # Consumer: the last real column of the partial block still decodes to the
    # source magnitude, and padded activations contribute nothing.
    x = torch.eye(in_features)[[block - 1, in_features - 1]]
    torch.testing.assert_close(module(x)[:, 0], torch.ones(2), rtol=0, atol=0)


@pytest.mark.parametrize("alias", ALL_ALIASES)
def test_gguf_cpp_kernel_forward(alias):
    """GGUFCppKernel agrees with the torch path on the same packed weight."""
    if _llama_cpp_lib is None:
        pytest.skip("llama-cpp-python not installed")

    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    block = _GGUF_TYPE_INFO[qtype]["block_size"]
    lin, x = _lin_and_x(block)

    torch_mod = GGUFTorchLinear(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=block,
        out_features=16,
        bias=False,
        register_buffers=False,
    )
    torch_mod.pack_original(linear=lin, scales=None, zeros=None, g_idx=None)
    torch_mod.post_init()

    cpp_mod = GGUFCppKernel(
        bits=alias,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=block,
        out_features=16,
        bias=False,
        register_buffers=False,
    )
    cpp_mod._buffers.update(torch_mod._buffers)
    cpp_mod._parameters.update(torch_mod._parameters)
    for name in (
        "padded_in_features",
        "gguf_tensor_qtype",
        "gguf_block_size",
        "gguf_type_size",
        "scales",
        "qzeros",
        "g_idx",
        "bias",
    ):
        if hasattr(torch_mod, name):
            setattr(cpp_mod, name, getattr(torch_mod, name))

    torch_out = torch_mod(x)
    cpp_out = cpp_mod(x)
    assert cpp_out.shape == torch_out.shape
    # Native ggml also quantizes activations; this measures that extra loss,
    # separately from the exact-activation kernel oracle below.
    diff = (cpp_out - torch_out).abs().max().item()
    assert diff <= 0.05

    if qtype in _GGML_MATMUL_SKIP_QTYPES:
        # ggml mul_mat has no F32-source vec_dot for these types and would
        # segfault; the kernel must select the torch path instead.
        assert cpp_mod._use_ggml_cpu_matmul(x.reshape(-1, block)) is False


@pytest.mark.parametrize("alias", ALL_ALIASES)
def test_gguf_bits_alias_round_trip(alias):
    """Alias -> GGUFBits -> string/public-format is a closed loop."""
    bits = GGUFBits.from_alias(alias)
    assert bits.to_string() == alias

    if bits.version == "mxfp":
        assert bits.to_public_format() == "mxfp4"
    elif bits.version == "nvfp":
        assert bits.to_public_format() == "nvfp4"
    else:
        public = bits.to_public_format()
        assert public.startswith(f"{bits.version}_")
        resolved = _gguf_bits_from_components(bits.bits, public)
        assert resolved.to_string() == alias

    config = GGUFConfig(bits=alias)
    restored = QuantizeConfig.from_quant_config(config.to_dict())
    assert restored.runtime_bits == bits


def test_gguf_public_format_normalization():
    assert _normalize_gguf_public_format("q4_0") == "q_0"
    assert _normalize_gguf_public_format("iq2_xxs") == "iq_xxs"
    assert _normalize_gguf_public_format("mxfp4") == "mxfp4"
    assert _normalize_gguf_public_format(FORMAT.GGUF) is None
    assert _normalize_gguf_public_format(None) is None


@pytest.mark.parametrize("alias", ALL_ALIASES)
def test_internal_gguf_dequantize_and_torch(alias):
    """The shared internal_gguf helpers cover every alias in both numpy and torch."""
    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    # The decode table is independent of the quantizer, but ``internal_gguf``
    # delegates exotic types to the same llama.cpp/`gguf` chain.
    if _dequantizer_unavailable(qtype):
        pytest.skip(f"no dequantizer for {qtype} on this host")
    enum = getattr(ig.GGMLQuantizationType, qtype)
    block_size, type_size = ig.GGML_QUANT_SIZES[enum]
    data = np.zeros((2, type_size), dtype=np.uint8)

    out = ig.dequantize(data, enum)
    assert out.shape[-1] == block_size
    assert out.dtype == np.float32

    tensor = ig.dequantize_to_torch(data, enum)
    assert tensor.shape[-1] == block_size


def test_gguf_bits_default_alias_map():
    from gptqmodel.quantization.config import _GGUF_DEFAULT_BITS_ALIAS_BY_WIDTH

    assert _GGUF_DEFAULT_BITS_ALIAS_BY_WIDTH[3] == "q3_k"
    assert _GGUF_DEFAULT_BITS_ALIAS_BY_WIDTH[4] == "q4_0"


@pytest.mark.parametrize("qtype", ["Q8_1", "Q8_K"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_q8_pack_boundaries_match_torch_and_ggml(qtype, dtype):
    width = _GGUF_TYPE_INFO[qtype]["block_size"]
    ties = torch.tensor([-126.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 126.5], dtype=dtype)
    values = torch.cat((
        torch.tensor([127.0, -127.0, 0.0, -0.0], dtype=dtype),
        torch.nextafter(ties, torch.full_like(ties, -torch.inf)),
        ties,
        torch.nextafter(ties, torch.full_like(ties, torch.inf)),
    )).float()
    row = torch.zeros(width)
    row[:values.numel()] = values
    weight = torch.stack((row, -row, row * 0.003, row * 3.1, row * 0))
    if qtype == "Q8_1":
        scale = weight.abs().amax(1, keepdim=True) / 127
        inverse = torch.where(scale == 0, 0, scale.reciprocal())
        scaled = weight * inverse
        integral = scaled.abs().trunc()
        codes = ((integral + (scaled.abs() - integral >= 0.5)) * scaled.sign()).to(torch.int8)
        expected = torch.cat((
            scale.half().view(torch.uint8),
            (codes.float().sum(1, keepdim=True) * scale).half().view(torch.uint8),
            codes.view(torch.uint8),
        ), dim=1)
    else:
        peak = weight.gather(1, weight.abs().argmax(1, keepdim=True))
        inverse = torch.where(peak == 0, 0, torch.div(torch.full_like(peak, -127), peak))
        scale = torch.where(inverse == 0, 0, inverse.reciprocal())
        codes = (weight * inverse).round().clamp(-127, 127).to(torch.int8)
        sums = codes.reshape(-1, 16, 16).sum(2).to(torch.int16)
        expected = torch.cat((
            scale.view(torch.uint8), codes.view(torch.uint8), sums.view(torch.uint8),
        ), dim=1)
    packed = _quantize_gguf_tensor_numpy(weight.numpy(), qtype)
    np.testing.assert_array_equal(packed, expected.numpy())
    torch.testing.assert_close(
        torch.from_numpy(_dequantize_gguf_tensor_numpy(packed, qtype)),
        _reference_dequantize(packed, qtype), rtol=1e-6, atol=1e-6,
    )
    if _llama_cpp_lib is not None:
        name = "quantize_row_q8_1_ref" if qtype == "Q8_1" else "quantize_row_q8_K_ref"
        fn = getattr(_get_ggml_bridge()._ggml_base, name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = None
        native = np.zeros_like(packed)  # Q8_K leaves zero-block auxiliary sums unwritten.
        fn(weight.numpy().ctypes.data, native.ctypes.data, weight.numel())
        np.testing.assert_array_equal(packed, native)


def _q8_k_parts(packed: np.ndarray):
    blocks = np.asarray(packed, dtype=np.uint8).reshape(-1, _GGUF_TYPE_INFO["Q8_K"]["type_size"])
    scale = blocks[:, :4].copy().view(np.float32).reshape(-1)
    codes = blocks[:, 4:260].copy().view(np.int8).reshape(-1, 256)
    sums = blocks[:, 260:].copy().view(np.int16).reshape(-1, 16)
    return scale, codes, sums


_Q8_K_OVERFLOW_PEAKS = [
    pytest.param(np.float32(127.0) / np.finfo(np.float32).max, id="reciprocal-threshold"),
    pytest.param(
        np.nextafter(np.float32(127.0) / np.finfo(np.float32).max, np.float32(0)),
        id="reciprocal-overflows",
    ),
    pytest.param(np.float32(1e-36), id="subnormal-control"),
    pytest.param(np.float32(1e-37), id="positive-1e-37"),
    pytest.param(np.float32(-1e-37), id="negative-1e-37"),
    pytest.param(np.float32(1e-42), id="deep-subnormal"),
    pytest.param(np.float32(0.0), id="zero"),
    pytest.param(np.nextafter(np.float32(0.0), np.float32(1.0)), id="scale-unrepresentable"),
]


@pytest.mark.parametrize("peak", _Q8_K_OVERFLOW_PEAKS)
def test_q8_k_overflowing_reciprocal_keeps_representable_scale(peak):
    """A subnormal Q8_K scale must not become zero through a reciprocal overflow.

    This is the CPU NumPy packer, so the assertions pin IEEE-754 gradual
    underflow for the stored fp32 scale instead of assuming a device's
    flush-to-zero mode. The direct quotient ``-peak / 127`` is the independent
    FP64 oracle, rounded once to fp32.
    """

    ratios = np.array([1.0, -1.0, 0.5, -0.5, 0.9, -0.9, 0.75, -0.75], dtype=np.float32)
    block = (np.resize(ratios, 256) * peak).astype(np.float32)
    block[0] = peak  # Keep the requested peak even when a ratio underflows.
    weight = block.reshape(1, -1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        packed = _quantize_gguf_tensor_numpy(weight, "Q8_K")

    overflow_warnings = [
        str(item.message)
        for item in caught
        if issubclass(item.category, RuntimeWarning) and "overflow" in str(item.message)
    ]
    assert not overflow_warnings, overflow_warnings

    scale, codes, sums = _q8_k_parts(packed)
    np.testing.assert_array_equal(sums, codes.reshape(1, 16, 16).sum(axis=2).astype(np.int16))
    assert np.isfinite(scale).all()

    expected_scale = np.float32(-float(peak) / 127.0)
    uniform = np.full((1, 256), peak, dtype=np.float32)
    uniform_scale, uniform_codes, _ = _q8_k_parts(
        _quantize_gguf_tensor_numpy(uniform, "Q8_K")
    )
    assert uniform_scale[0] == expected_scale
    if expected_scale == 0:
        np.testing.assert_array_equal(uniform_codes, 0)
    else:
        np.testing.assert_allclose(
            uniform_scale[0] * uniform_codes[0].astype(np.float64),
            uniform[0],
            rtol=0.02,
            atol=0,
        )

    if peak == 0 or expected_scale == 0:
        # No nonzero fp32 scale represents this block. Pack the canonical zero
        # block instead of deriving codes from an Inf reciprocal.
        assert scale[0] == 0
        np.testing.assert_array_equal(codes, 0)
        np.testing.assert_array_equal(scale[0] * codes[0].astype(np.float64), np.zeros(256))
        return

    assert scale[0] == expected_scale
    if abs(float(expected_scale)) < np.finfo(np.float32).tiny:
        assert scale[0] != 0  # Stored as a subnormal, not flushed to zero.
    assert codes[0, 0] < 0  # The peak and its opposite-signed scale stay negative.
    assert np.unique(codes).size > 2  # Codes are not all saturated by an Inf reciprocal.
    np.testing.assert_allclose(
        scale[0] * codes[0].astype(np.float64),
        block,
        rtol=0.02,
        atol=0,
    )


@pytest.mark.parametrize("alias", ["q8_1", "q8_k"])
@pytest.mark.parametrize("override", ["1", "0", None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cpp_unsupported_native_types_always_fall_back(alias, override, dtype, monkeypatch):
    unavailable = _cpp_kernel_unavailable_reason()
    if unavailable:
        pytest.skip(f"GGUF C++ kernel unavailable: {unavailable}")
    configure_kernel(
        KernelConfig(
            gguf_cpp_native_matmul=None if override is None else override == "1"
        )
    )
    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    width = _GGUF_TYPE_INFO[qtype]["block_size"] + 3
    lin, x = _lin_and_x(width)
    module = GGUFTorchLinear(
        bits=alias, group_size=-1, sym=True, desc_act=False,
        in_features=width, out_features=16,
    )
    module.pack_original(lin, None, None)
    cpp = _cpp_from_torch(module)
    x = x.to(dtype).reshape(2, 2, width)
    weight = _reference_dequantize(module.qweight.numpy(), qtype)[:, :width].to(dtype)
    # CPU fused execution accumulates the full-precision reconstructed weight.
    monkeypatch.setattr(cpp, "_should_use_fused_k_forward", lambda _: False)
    expected = x @ weight.T
    # The fused reference rounds once at the output dtype. A bf16 output has a
    # one-ULP step of 2**-7 at unit magnitude, so fp16/fp32 keep the tighter
    # 2e-3 absolute bound while bf16 allows exactly one dtype ULP.
    atol = max(2e-3, torch.finfo(dtype).eps)
    for _ in range(2):
        torch.testing.assert_close(cpp(x), expected, rtol=2e-3, atol=atol)
        assert cpp._use_ggml_cpu_matmul(x.reshape(-1, width)) is False
        assert cpp.qweight.dtype == torch.uint8
        assert all(not isinstance(v, torch.Tensor) for v in vars(cpp).values())
        assert cpp._parameters == {}
        assert set(cpp._buffers) == {"qweight"}
    assert cpp(x[:0]).shape == (0, 2, 16)


@pytest.mark.parametrize("shape", [(2, 255), (2, 257), (1, 512)])
def test_native_dequant_rejects_wrong_output_shape(shape):
    if _llama_cpp_lib is None:
        pytest.skip("llama-cpp-python not installed")
    with pytest.raises(ValueError, match="dequantized shape"):
        _get_ggml_bridge().dequantize_rows(np.zeros((2, 66), np.uint8), "IQ2_XXS", shape)


def test_native_dequant_rejects_truncated_block():
    if _llama_cpp_lib is None:
        pytest.skip("llama-cpp-python not installed")
    with pytest.raises(ValueError, match="complete packed rows"):
        _get_ggml_bridge().dequantize_rows(np.zeros((2, 65), np.uint8), "IQ2_XXS", (2, 256))


def test_cpp_rejects_wrong_input_width_and_clears_autotune():
    unavailable = _cpp_kernel_unavailable_reason()
    if unavailable:
        pytest.skip(f"GGUF C++ kernel unavailable: {unavailable}")
    cpp = GGUFCppKernel(bits="q4_0", group_size=-1, sym=True, desc_act=False, in_features=33, out_features=16)
    with pytest.raises(ValueError, match="last dimension"):
        cpp(torch.zeros(1, 34))
    cpp._gguf_cpu_autotune_cache[(1, torch.float32, "Q4_0")] = True
    cpp.clear_autotune()
    assert not cpp._gguf_cpu_autotune_cache


def test_native_matmul_rejects_malformed_weight_and_handles_empty_rows():
    if _llama_cpp_lib is None:
        pytest.skip("llama-cpp-python not installed")
    kwargs = {"x": torch.zeros(0, 32), "gguf_tensor_qtype": "Q4_0", "padded_in_features": 32, "out_features": 2}
    bridge = _get_ggml_bridge()
    with pytest.raises(ValueError, match="packed uint8"):
        bridge.quantized_matmul_cpu(qweight=torch.zeros(2, 17, dtype=torch.uint8), **kwargs)
    assert bridge.quantized_matmul_cpu(qweight=torch.zeros(2, 18, dtype=torch.uint8), **kwargs).shape == (0, 2)


@pytest.mark.parametrize("alias", ALL_ALIASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("path", ["native", "dense", "fused"])
def test_gguf_kernel_independent_packed_oracle(alias, dtype, path, monkeypatch):
    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    if path == "native" and (qtype in _GGML_MATMUL_SKIP_QTYPES or _llama_cpp_lib is None):
        pytest.skip("native ggml matmul unavailable for this format")
    if not _quantizer_available(qtype):
        pytest.skip(
            f"no quantizer for {qtype} on this host: `gguf` is "
            f"{'installed' if _GGUF_AVAILABLE else 'missing'}, the numpy fallback "
            "does not implement it, and llama.cpp's ggml runtime is "
            f"{'available' if _llama_cpp_lib is not None else 'unavailable'}"
        )
    block = _GGUF_TYPE_INFO[qtype]["block_size"]
    width = block * 2 - 3
    lin, _ = _lin_and_x(width)
    module = GGUFTorchLinear(
        bits=alias, group_size=-1, sym=True, desc_act=False,
        in_features=width, out_features=16,
    ).eval()
    module.pack_original(lin, None, None)
    packed = module.qweight.numpy()
    weight = _reference_dequantize(packed, qtype)[:, :width]
    torch.testing.assert_close(module.dequantize_weight(dtype=dtype).T, weight.to(dtype), rtol=1e-6, atol=1e-6)
    # A power-of-two Q8 activation scale separates kernel arithmetic from
    # ggml's additional activation-quantization error (tested above).
    generator = torch.Generator().manual_seed(72)
    x = torch.randint(-126, 127, (4, width), generator=generator).float()
    x[:, ::32] = 127
    x = (x / 128).to(dtype)
    # Every path computes the exact FP32 product and rounds once, so compare
    # against that single rounding. Rounding the reference weight to the
    # activation dtype first (the old ``dense`` expectation) double-rounds:
    # for wide block formats it differs from the kernel by more than the
    # 2e-3 tolerance even though both are exact.
    expected = (x.float() @ weight.T).to(dtype)
    if path == "native":
        module = _cpp_from_torch(module)
        configure_kernel(KernelConfig(gguf_cpp_native_matmul=True))
    elif path == "dense":
        monkeypatch.setattr(module, "_should_use_fused_k_forward", lambda _: False)
    else:
        monkeypatch.setattr(module, "_should_use_fused_k_forward", lambda _: True)
    for _ in range(2):
        result = module(x)
        assert result.dtype == dtype
        # A single visible rounding step of the exact product is the tightest
        # device-independent bound: the fused BF16/FP16 intermediate the dense
        # path used before this assertion cost up to one extra output ulp. FP32
        # output has no such cast, so it keeps the strict kernel tolerance.
        if dtype == torch.float32:
            torch.testing.assert_close(result, expected, rtol=2e-3, atol=2e-3)
        else:
            torch.testing.assert_close(
                result.float(),
                expected.float(),
                rtol=0,
                atol=_visible_one_ulp(dtype, expected),
            )
        assert module.qweight.dtype == torch.uint8
        assert set(module._buffers) == {"qweight"}
        assert module._parameters == {}
        # The K-quant dequantizers keep one 2-8 byte `uint8` shift table per
        # distinct shift tuple and device, allocated once per module lifetime
        # so a CUDA-graph capture never rebuilds a pageable H2D copy (#5014).
        # Those constants are derived from the packed codes, not checkpoint
        # tensors: they must stay out of the module's persistent state, and
        # the walk below skips them by identity so every other tensor is still
        # required to be the packed `qweight`.
        shift_tables = {
            id(table): table
            for tables in getattr(module, "_u8_shift_tables", {}).values()
            for table in tables.values()
        }
        for table in shift_tables.values():
            assert table.dtype == torch.uint8
            assert table.numel() <= 8
            assert all(table is not buffer for buffer in module._buffers.values())
        assert all("_u8_shift_tables" not in key for key in module.state_dict())
        pending = list(vars(module).values())
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                pending.extend(item.values())
            elif isinstance(item, (tuple, list)):
                pending.extend(item)
            elif isinstance(item, (torch.Tensor, np.ndarray)):
                assert item is module.qweight or id(item) in shift_tables


def test_native_bridge_initialized_once_across_threads(monkeypatch):
    calls = []
    sentinel = object()
    barrier = threading.Barrier(4)

    def initialize():
        calls.append(1)
        time.sleep(0.01)
        return sentinel

    def get_bridge(_):
        barrier.wait(timeout=5)
        return gguf_cpp._get_ggml_bridge()

    monkeypatch.setattr(gguf_cpp, "_GGML_BRIDGE", None)
    monkeypatch.setattr(gguf_cpp, "_GGMLBridge", initialize)
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert all(result is sentinel for result in executor.map(get_bridge, range(4)))
    assert len(calls) == 1


@pytest.mark.parametrize("alias", ALL_ALIASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_native_random_activations_match_independent_a8_oracle(alias, dtype):
    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE[alias]
    if qtype in _GGML_MATMUL_SKIP_QTYPES or _llama_cpp_lib is None:
        pytest.skip("native ggml matmul unavailable for this format")
    block = _GGUF_TYPE_INFO[qtype]["block_size"]
    lin, x = _lin_and_x(block)
    x = x.to(dtype)
    module = GGUFTorchLinear(
        bits=alias, group_size=-1, sym=True, desc_act=False,
        in_features=block, out_features=16,
    )
    module.pack_original(lin, None, None)
    weight = _reference_dequantize(module.qweight.numpy(), qtype)
    # ggml pairs K/IQ/TQ weights with Q8_K activations, other formats with
    # Q8_0 or Q8_1. The latter store an FP16 activation scale.
    activation_block = 256 if block == 256 else 32
    blocks = x.float().reshape(-1, activation_block)
    if activation_block == 256:
        peak = blocks.gather(1, blocks.abs().argmax(1, keepdim=True))
        inverse = torch.where(peak == 0, 0, torch.div(torch.full_like(peak, -127), peak))
        scale = torch.where(inverse == 0, 0, inverse.reciprocal())
    else:
        scale = blocks.abs().amax(1, keepdim=True) / 127
        inverse = torch.where(scale == 0, 0, scale.reciprocal())
    codes = (blocks * inverse).round().clamp(-127, 127)
    if activation_block == 32:
        scale = scale.half().float()
    activation = (codes * scale).reshape_as(x)
    expected = activation @ weight.T
    result = _cpp_from_torch(module)._forward_ggml_cpu(x)
    torch.testing.assert_close(result, expected, rtol=2e-3, atol=2e-3)


def test_native_cpu_backend_serializes_shared_scratch(monkeypatch):
    if _llama_cpp_lib is None:
        pytest.skip("llama-cpp-python not installed")
    bridge = _get_ggml_bridge()
    original = bridge._run_quantized_matmul
    active = 0
    max_active = 0
    lock = threading.Lock()
    barrier = threading.Barrier(4)
    packed = _quantize_gguf_tensor_numpy(np.ones((16, 32), np.float32), "Q4_0")
    weight = _reference_dequantize(packed, "Q4_0")
    qweight = torch.from_numpy(packed)

    def run(**kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.01)
            return original(**kwargs)
        finally:
            with lock:
                active -= 1

    def forward(i):
        x = torch.full((1, 32), 127 / 128 * (i + 1))
        barrier.wait(timeout=5)
        output = bridge.quantized_matmul_cpu(
            qweight=qweight, x=x, gguf_tensor_qtype="Q4_0",
            padded_in_features=32, out_features=16,
        )
        torch.testing.assert_close(output, x @ weight.T, rtol=2e-3, atol=2e-3)

    monkeypatch.setattr(bridge, "_run_quantized_matmul", run)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(forward, range(4)))
    assert max_active == 1
