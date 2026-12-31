# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transient memory bounds for portable CPU int4pack quantized linears.

The CPU GPTQ/AWQ linears share one ATen int4pack kernel and two AVX512-BF16
kernels. These tests pin the transient allocation of their hot paths:

* the biased epilogue adds the stored bias on the wide product plane instead of
  materializing a second full FP32 output plane;
* the dense runtime decode used by grad fallbacks decodes bounded row tiles
  instead of expanding scales and zero points to full ``[in, out]`` planes;
* the casting int4pack custom op releases its widened operands before casting
  the result to the activation dtype.

Each bound is paired with a bitwise comparison against the formulation the
kernel replaced, so a lower peak cannot hide a changed value.
"""

from __future__ import annotations

import ctypes
import gc
import sys
import threading
import time

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear import PackableQuantLinear
from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import (
    bounded_checkpoint_gptq_weight,
    int4pack_decode_dtype,
    int4pack_to_codes,
)
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import (
    TorchAtenLinear,
    _has_local_int4pack_cpu_ops,
)
from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import (
    TorchCpuAvx512Linear,
    unpack_hf_int4,
)
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.torch import TORCH_HAS_FUSED_OPS


pytestmark = pytest.mark.cpu

MIB = 1024 * 1024
BITS = 4
GROUP_SIZE = 128
PACK_FACTOR = 32 // BITS
AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)

FUSED_GPTQ = TorchFusedLinear
ATEN_GPTQ = TorchAtenLinear
AVX_GPTQ = TorchCpuAvx512Linear
FUSED_AWQ = TorchFusedAwqLinear
ATEN_AWQ = TorchAtenAwqLinear
AVX_AWQ = TorchCpuAvx512AwqLinear

GPTQ_CLASSES = [FUSED_GPTQ, ATEN_GPTQ, AVX_GPTQ]
AWQ_CLASSES = [FUSED_AWQ, ATEN_AWQ, AVX_AWQ]
ALL_CLASSES = GPTQ_CLASSES + AWQ_CLASSES
BIAS_CLASSES = [FUSED_GPTQ, ATEN_GPTQ, FUSED_AWQ, ATEN_AWQ]


def _class_id(cls) -> str:
    return cls.__name__


def _require_available(cls):
    if cls in (AVX_GPTQ, AVX_AWQ):
        ok, err = cls.cached_validate_once()
        if not ok:
            pytest.skip(str(err))
        return
    if not TORCH_HAS_FUSED_OPS:
        pytest.skip("Torch fused ops require PyTorch >= 2.8")
    if not _has_local_int4pack_cpu_ops():
        pytest.skip("ATen CPU int4pack ops are unavailable")


def _peak_bytes(prof) -> int:
    """Peak live CPU bytes from the profiler event tree.

    The flat ``events()`` order lists a parent op's frees before its children's
    allocations, so summing in that order undercounts nested ops. Walk the
    call tree instead: each op's own memory delta is applied after its
    children, which is where a custom op releases its temporary operands.
    """

    live = 0
    peak = 0

    def walk(event):
        nonlocal live, peak
        for child in getattr(event, "cpu_children", ()):
            walk(child)
        delta = getattr(event, "self_cpu_memory_usage", 0) or 0
        live += delta
        if live > peak:
            peak = live

    for event in prof.events():
        if getattr(event, "cpu_parent", None) is None:
            walk(event)
    return peak


def _profile_peak(fn):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = fn()
    return _peak_bytes(prof), result


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _rss_peak(fn):
    """Return the sampled RSS delta (bytes) across one call and its result.

    The profiler's event tree cannot tell when a custom op releases an
    intermediate before its final cast, because the release is aggregated on
    the parent event. Sampling the process RSS while the call runs observes
    the real overlap directly.
    """

    if not sys.platform.startswith("linux"):
        pytest.skip("RSS sampling requires Linux /proc")
    libc = ctypes.CDLL("libc.so.6")
    gc.collect()
    libc.malloc_trim(0)

    stop = threading.Event()
    start = threading.Event()
    peak = [0]

    def sample():
        start.wait()
        while not stop.is_set():
            value = _rss_bytes()
            if value > peak[0]:
                peak[0] = value
            time.sleep(0.0002)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    time.sleep(0.01)
    baseline = _rss_bytes()
    peak[0] = baseline
    start.set()
    try:
        result = fn()
    finally:
        stop.set()
        sampler.join(timeout=2)
    return max(0, peak[0] - baseline), result


def _pack_gptq(codes: torch.Tensor, zeros: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    in_features, out_features = codes.shape
    groups = zeros.shape[0]
    shifts = torch.arange(PACK_FACTOR, dtype=torch.int64) * BITS
    words = codes.reshape(in_features // PACK_FACTOR, PACK_FACTOR, out_features)
    qweight = (words << shifts.view(1, PACK_FACTOR, 1)).sum(dim=1).to(torch.int32)
    zero_words = zeros.reshape(groups, out_features // PACK_FACTOR, PACK_FACTOR)
    qzeros = (zero_words << shifts.view(1, 1, PACK_FACTOR)).sum(dim=2).to(torch.int32)
    return qweight, qzeros


def _pack_awq(codes: torch.Tensor, zeros: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    def pack_words(values: torch.Tensor) -> torch.Tensor:
        rows, columns = values.shape
        words = columns // PACK_FACTOR
        grouped = values.reshape(rows, words, PACK_FACTOR)[:, :, AWQ_ORDER]
        shifts = torch.arange(PACK_FACTOR, dtype=torch.int64) * BITS
        return (grouped << shifts.view(1, 1, PACK_FACTOR)).sum(dim=2).to(torch.int32)

    return pack_words(codes), pack_words(zeros)


def _g_idx(in_features: int, group_size: int, desc_act: bool) -> torch.Tensor:
    if not desc_act:
        return torch.zeros(in_features, dtype=torch.int32)
    # Interleave the groups so ``_build_ret_idx`` is a non-identity permutation
    # while every group keeps its full row count.
    groups = in_features // group_size
    return (torch.arange(in_features, dtype=torch.int32) % groups).to(torch.int32)


def _build_gptq(
    cls,
    *,
    in_features: int,
    out_features: int,
    group_size: int,
    bias: bool = False,
    desc_act: bool = False,
    scales_dtype: torch.dtype = torch.float16,
    seed: int = 11,
):
    groups = in_features // group_size
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(
        0, 1 << BITS, (in_features, out_features), generator=generator, dtype=torch.int64
    )
    zeros = torch.randint(
        0, 1 << BITS, (groups, out_features), generator=generator, dtype=torch.int64
    )
    scales = (
        (torch.rand((groups, out_features), generator=generator) * 0.25) + 0.5
    ).to(scales_dtype)
    qweight, qzeros = _pack_gptq(codes, zeros)
    g_idx = _g_idx(in_features, group_size, desc_act)
    module = cls(
        bits=BITS,
        group_size=group_size,
        sym=True,
        desc_act=desc_act,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        pack_dtype=torch.int32,
        register_buffers=True,
        format=FORMAT.GPTQ_V2,
    )
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros)
    module.scales.copy_(scales)
    module.g_idx.copy_(g_idx)
    if bias:
        bias_values = (
            torch.randn(out_features, generator=generator) * 0.1
        ).to(module.bias.dtype)
        module.bias.copy_(bias_values)
    module.post_init()
    module.eval()
    return module


def _build_awq(
    cls,
    *,
    in_features: int,
    out_features: int,
    group_size: int,
    bias: bool = False,
    scales_dtype: torch.dtype = torch.float16,
    seed: int = 23,
):
    groups = (in_features + group_size - 1) // group_size
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(
        0, 1 << BITS, (in_features, out_features), generator=generator, dtype=torch.int64
    )
    zeros = torch.randint(
        0, 1 << BITS, (groups, out_features), generator=generator, dtype=torch.int64
    )
    scales = (
        (torch.rand((groups, out_features), generator=generator) * 0.25) + 0.5
    ).to(scales_dtype)
    qweight, qzeros = _pack_awq(codes, zeros)
    module = cls(
        bits=BITS,
        group_size=group_size,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros)
    module.scales.copy_(scales)
    if bias:
        bias_values = (
            torch.randn(out_features, generator=generator) * 0.1
        ).to(module.bias.dtype)
        module.bias.copy_(bias_values)
    module.post_init()
    module.eval()
    return module


def _is_awq(cls) -> bool:
    return cls in AWQ_CLASSES


def _warm_inference(module, activation_dtype=torch.bfloat16):
    x = torch.randn(4, module.in_features, dtype=activation_dtype)
    with torch.no_grad():
        module(x)
    return x


def _old_runtime_decode(module, activation_dtype, *, use_zero_codes: bool):
    """The removed full-plane runtime decode, used as the bitwise reference."""

    decode_dtype = int4pack_decode_dtype(module, activation_dtype)
    codes = int4pack_to_codes(module.qweight, block_size=module._cpu_int4pack_block_size)
    groups = module.scales.shape[0]
    group_size = codes.shape[1] // groups
    scale = module.scales.repeat_interleave(group_size, dim=0).to(decode_dtype)
    if use_zero_codes:
        zero = module._cpu_zero_codes.repeat_interleave(group_size, dim=0).to(decode_dtype)
        return (codes.t().to(decode_dtype) - zero) * scale
    zero = module.qzeros.repeat_interleave(group_size, dim=0).to(decode_dtype)
    center = 1 << (module.bits - 1)
    return scale * (codes.t().to(decode_dtype) - center) + zero


def _old_avx512_gptq_decode(module, dtype):
    """The removed AVX512 GPTQ decode, used as the bitwise reference."""

    codes = unpack_hf_int4(
        module.qweight,
        out_features=module.out_features,
        in_features=module.in_features,
    )
    group_size = max(int(module.group_size), 1)
    groups = torch.arange(module.in_features, device=codes.device) // group_size
    zeros = module.qzeros.index_select(0, groups).t()
    scales = module.scales.index_select(0, groups).t()
    compute_dtype = torch.float32 if dtype is None else dtype
    weight = (codes.to(compute_dtype) - zeros.to(compute_dtype)) * scales.to(compute_dtype)
    if not module._ret_idx_is_identity():
        ret_idx = module._build_ret_idx().to(device=weight.device, dtype=torch.long)
        restored = torch.empty_like(weight)
        restored[:, ret_idx] = weight
        weight = restored
    out_dtype = module._dequant_scales_dtype if dtype is None else dtype
    return weight.t().contiguous().to(out_dtype)


def _old_avx512_awq_decode(module, dtype):
    """The removed AVX512 AWQ decode, used as the bitwise reference."""

    codes = unpack_hf_int4(
        module.qweight,
        out_features=module.out_features,
        in_features=module.in_features,
    )
    group_size = max(int(module.group_size), 1)
    groups = torch.arange(module.in_features, device=codes.device) // group_size
    zeros = module.qzeros.index_select(0, groups)
    scales = module.scales.index_select(0, groups)
    weight = (codes.t().float() - zeros.float()) * scales.float()
    out_dtype = module._dequant_scales_dtype if dtype is None else dtype
    return weight.to(out_dtype)


@pytest.mark.parametrize("cls", BIAS_CLASSES, ids=_class_id)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bias_epilogue_half_peak_and_bitwise(cls, dtype):
    _require_available(cls)
    in_features, out_features, rows = 1024, 4096, 2048
    if _is_awq(cls):
        module = _build_awq(
            cls, in_features=in_features, out_features=out_features,
            group_size=GROUP_SIZE, bias=True,
        )
    else:
        module = _build_gptq(
            cls, in_features=in_features, out_features=out_features,
            group_size=GROUP_SIZE, bias=True,
        )
    x = torch.randn(rows, in_features, dtype=dtype)
    with torch.no_grad():
        module(x)

    def run():
        with torch.no_grad():
            return module(x)

    peak, actual = _profile_peak(run)
    # The removed expression kept the FP32 product, a second FP32 sum plane
    # and the rounded half output alive together: 80 MiB at this shape.
    assert peak <= 64 * MIB, f"biased half forward peaked {peak / MIB:.1f} MiB"

    flat = x.reshape(-1, in_features)
    with torch.no_grad():
        product = module._fused_op_forward(flat)
    expected = (product.float() + module.bias).to(dtype).reshape(rows, out_features)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "cls", [FUSED_GPTQ, FUSED_AWQ], ids=_class_id
)
def test_bias_epilogue_fp32_peak_and_bitwise(cls):
    _require_available(cls)
    in_features, out_features, rows = 1024, 4096, 2048
    if _is_awq(cls):
        module = _build_awq(
            cls, in_features=in_features, out_features=out_features,
            group_size=GROUP_SIZE, bias=True,
        )
    else:
        module = _build_gptq(
            cls, in_features=in_features, out_features=out_features,
            group_size=GROUP_SIZE, bias=True,
        )
    x = torch.randn(rows, in_features, dtype=torch.float32)
    with torch.no_grad():
        module(x)

    def run():
        with torch.no_grad():
            return module(x)

    peak, actual = _profile_peak(run)
    # The removed expression kept two full FP32 output planes alive: 64 MiB.
    assert peak <= 44 * MIB, f"biased FP32 forward peaked {peak / MIB:.1f} MiB"

    flat = x.reshape(-1, in_features)
    with torch.no_grad():
        product = module._fused_op_forward(flat)
    expected = (product.float() + module.bias).to(torch.float32).reshape(rows, out_features)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("cls", BIAS_CLASSES, ids=_class_id)
def test_bias_epilogue_preserves_fp64_bias_promotion(cls):
    _require_available(cls)
    in_features, out_features, rows, group_size = 64, 64, 3, 32
    if _is_awq(cls):
        module = _build_awq(
            cls, in_features=in_features, out_features=out_features,
            group_size=group_size, bias=True,
        )
    else:
        module = _build_gptq(
            cls, in_features=in_features, out_features=out_features,
            group_size=group_size, bias=True,
        )
    # A bias wider than the FP32 product must still promote the sum.
    module.bias = torch.linspace(-1, 1, out_features, dtype=torch.float64)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    with torch.no_grad():
        actual = module(x)
        flat = x.reshape(-1, in_features)
        product = module._fused_op_forward(flat)
    expected = (product.float() + module.bias).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual.reshape(rows, out_features), expected)


@pytest.mark.parametrize("cls", ALL_CLASSES, ids=_class_id)
def test_runtime_decode_peak_and_bitwise(cls):
    _require_available(cls)
    in_features, out_features, group_size = 2048, 4096, GROUP_SIZE
    if _is_awq(cls):
        module = _build_awq(
            cls, in_features=in_features, out_features=out_features,
            group_size=group_size,
        )
    else:
        module = _build_gptq(
            cls, in_features=(in_features // group_size) * group_size,
            out_features=out_features, group_size=group_size,
        )
    _warm_inference(module)
    activation_dtype = torch.bfloat16

    def decode_call():
        if cls is AVX_GPTQ:
            dtype = int4pack_decode_dtype(module, activation_dtype)
            return module.dequantize_weight(dtype=dtype)
        if cls is AVX_AWQ:
            dtype = module._decode_dtype_for_activation(module._dequant_scales_dtype)
            return module.dequantize_weight(dtype=dtype)
        return module._runtime_dense_weight(activation_dtype, use_zero_codes=False)

    peak, actual = _profile_peak(decode_call)
    # Full-plane decode peaked at 80 (fused/aten GPTQ), 144 (AVX512) or
    # 160 MiB (fused/aten AWQ) on this shape; the tiled decode stays under 64.
    assert peak <= 64 * MIB, f"runtime decode peaked {peak / MIB:.1f} MiB"

    if cls is AVX_GPTQ:
        expected = _old_avx512_gptq_decode(module, int4pack_decode_dtype(module, activation_dtype))
    elif cls is AVX_AWQ:
        dtype = module._decode_dtype_for_activation(module._dequant_scales_dtype)
        expected = _old_avx512_awq_decode(module, dtype)
    else:
        expected = _old_runtime_decode(
            module, activation_dtype, use_zero_codes=False
        )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "cls",
    [FUSED_GPTQ, ATEN_GPTQ, FUSED_AWQ, ATEN_AWQ],
    ids=_class_id,
)
def test_runtime_decode_matches_old_formulation_for_both_zero_sources(cls):
    _require_available(cls)
    in_features, out_features, group_size = 256, 64, 64
    if _is_awq(cls):
        module = _build_awq(
            cls, in_features=(in_features // group_size) * group_size,
            out_features=out_features, group_size=group_size,
        )
    else:
        module = _build_gptq(
            cls, in_features=(in_features // group_size) * group_size,
            out_features=out_features, group_size=group_size,
        )
    _warm_inference(module)
    for use_zero_codes in (False, True):
        actual = module._runtime_dense_weight(
            torch.bfloat16, use_zero_codes=use_zero_codes
        )
        expected = _old_runtime_decode(
            module, torch.bfloat16, use_zero_codes=use_zero_codes
        )
        assert torch.equal(actual, expected)




@pytest.mark.parametrize("cls", GPTQ_CLASSES, ids=_class_id)
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("desc_act", [False, True])
def test_runtime_decode_parity_across_groups_and_desc_act(cls, group_size, desc_act):
    _require_available(cls)

    in_features, out_features = 256, 64
    module = _build_gptq(
        cls,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        desc_act=desc_act,
        scales_dtype=torch.float16,
    )
    _warm_inference(module)
    if cls is AVX_GPTQ:
        dtype = int4pack_decode_dtype(module, torch.bfloat16)
        actual = module.dequantize_weight(dtype=dtype)
        expected = _old_avx512_gptq_decode(module, dtype)
    else:
        actual = module._runtime_dense_weight(torch.bfloat16, use_zero_codes=False)
        expected = _old_runtime_decode(module, torch.bfloat16, use_zero_codes=False)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("cls", AWQ_CLASSES, ids=_class_id)
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
def test_awq_decode_parity_across_groups(cls, group_size):
    _require_available(cls)

    in_features, out_features = 256, 64
    module = _build_awq(
        cls,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        scales_dtype=torch.float16,
    )
    _warm_inference(module)
    if cls is AVX_AWQ:
        dtype = module._decode_dtype_for_activation(module._dequant_scales_dtype)
        actual = module.dequantize_weight(dtype=dtype)
        expected = _old_avx512_awq_decode(module, dtype)
    else:
        actual = module._runtime_dense_weight(torch.bfloat16, use_zero_codes=False)
        expected = _old_runtime_decode(module, torch.bfloat16, use_zero_codes=False)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "cls",
    [FUSED_GPTQ, ATEN_GPTQ, FUSED_AWQ, ATEN_AWQ],
    ids=_class_id,
)
def test_casting_int4pack_peak_and_bitwise(cls):
    _require_available(cls)
    in_features, out_features, rows = 2048, 4096, 2048
    if _is_awq(cls):
        module = _build_awq(
            cls,
            in_features=in_features,
            out_features=out_features,
            group_size=GROUP_SIZE,
            scales_dtype=torch.float16,
        )
    else:
        module = _build_gptq(
            cls,
            in_features=in_features,
            out_features=out_features,
            group_size=GROUP_SIZE,
            scales_dtype=torch.float16,
        )
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    with torch.no_grad():
        module(x)
    # BF16 activation with FP16 checkpoint scales selects FP32 metadata, so the
    # fused op takes the casting custom op.
    assert module.scales_and_zeros.dtype == torch.float32

    def run():
        with torch.no_grad():
            return module(x)

    peak, actual = _rss_peak(run)
    # The widened activation, FP32 product and BF16 cast overlapped at 64 MiB
    # before the operands were released ahead of the output cast.
    assert peak <= 56 * MIB, f"casting int4pack forward peaked {peak / MIB:.1f} MiB"

    with torch.no_grad():
        expected = torch.ops.aten._weight_int4pack_mm_for_cpu(
            x.float(), module.qweight, module.group_size, module.scales_and_zeros
        ).to(x.dtype)
    assert torch.equal(actual, expected)


def test_validation_boundaries():
    """The CPU int4pack backends reject shapes their packers cannot consume."""

    def validate(cls, **overrides):
        kwargs = {
            "bits": BITS,
            "group_size": 64,
            "desc_act": False,
            "sym": True,
            "pack_dtype": torch.int32,
            "dtype": torch.bfloat16,
            "in_features": 128,
            "out_features": 64,
            "device": DEVICE.CPU,
        }
        kwargs.update(overrides)
        return cls._validate(**kwargs)

    ok, err = validate(ATEN_GPTQ, in_features=144)
    assert not ok and err is not None
    ok, err = validate(ATEN_GPTQ, out_features=8)
    assert not ok and err is not None
    ok, err = validate(ATEN_GPTQ, out_features=16)
    assert ok, err

    ok, err = validate(AVX_GPTQ, in_features=128, out_features=32)
    assert ok, err
    ok, err = validate(AVX_GPTQ, out_features=16)
    assert not ok and err is not None
    ok, err = validate(AVX_GPTQ, group_size=48)
    assert not ok and err is not None


@pytest.mark.parametrize("cls", ALL_CLASSES, ids=_class_id)
def test_empty_rows_forward(cls):
    _require_available(cls)

    in_features, out_features, group_size = 64, 64, 32
    if _is_awq(cls):
        module = _build_awq(
            cls, in_features=in_features, out_features=out_features,
            group_size=group_size, bias=True,
        )
    else:
        module = _build_gptq(
            cls, in_features=in_features, out_features=out_features,
            group_size=group_size, bias=True,
        )
    _warm_inference(module)
    empty = torch.empty(0, in_features, dtype=torch.bfloat16)

    def run():
        with torch.no_grad():
            return module(empty)

    peak, out = _profile_peak(run)
    assert out.shape == (0, out_features)
    assert out.dtype == torch.bfloat16
    assert peak <= 256 * 1024, f"empty forward peaked {peak} bytes"


@pytest.mark.parametrize(
    "cls,in_features,out_features,group_size",
    [
        (ATEN_GPTQ, 64, 16, 32),
        (FUSED_GPTQ, 64, 16, 32),
        (ATEN_AWQ, 64, 16, 32),
        (FUSED_AWQ, 64, 16, 32),
        (AVX_GPTQ, 64, 32, 32),
        (AVX_AWQ, 64, 32, 32),
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else str(value),
)
def test_minimum_width_boundary_forward(cls, in_features, out_features, group_size):
    _require_available(cls)

    if _is_awq(cls):
        module = _build_awq(
            cls, in_features=in_features, out_features=out_features,
            group_size=group_size, bias=True,
        )
    else:
        module = _build_gptq(
            cls, in_features=in_features, out_features=out_features,
            group_size=group_size,
            bias=True,
        )
    x = torch.randn(4, in_features, dtype=torch.bfloat16)
    with torch.no_grad():
        out = module(x)
    assert out.shape == (4, out_features)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("cls", [FUSED_GPTQ, ATEN_GPTQ, AVX_GPTQ], ids=_class_id)
@pytest.mark.parametrize("desc_act", [False, True])
def test_checkpoint_dense_decode_peak_and_bitwise(cls, desc_act):
    """The untransformed grad/training decode keeps bounded row scratch."""

    _require_available(cls)
    in_features, out_features, group_size = 2048, 4096, GROUP_SIZE
    module = _build_gptq(
        cls,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        desc_act=desc_act,
    )
    # No forward has run yet, so ``qweight`` is still the checkpoint layout.
    x = torch.randn(1, in_features, dtype=torch.bfloat16)

    def decode():
        return module._dense_weight_for_activation(x)

    peak, actual = _profile_peak(decode)
    # The removed full-plane decode peaked at 48.08 MiB on this shape: the
    # unpacked code, gathered zero and scale planes and product all overlapped.
    assert peak <= 32 * MIB, f"checkpoint decode peaked {peak / MIB:.1f} MiB"

    dtype = int4pack_decode_dtype(module, x.dtype)
    expected = PackableQuantLinear.dequantize_weight(
        module, num_itr=1, dtype=dtype
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("cls", [AVX_GPTQ, AVX_AWQ], ids=_class_id)
def test_avx512_tiled_unpack_decode_peak_and_bitwise(cls):
    """The transformed AVX512 decode unpacks one bounded tile at a time."""

    _require_available(cls)
    in_features, out_features, group_size = 2048, 4096, GROUP_SIZE
    if cls is AVX_AWQ:
        module = _build_awq(
            cls,
            in_features=in_features,
            out_features=out_features,
            group_size=group_size,
        )
    else:
        module = _build_gptq(
            cls,
            in_features=in_features,
            out_features=out_features,
            group_size=group_size,
        )
    _warm_inference(module)
    if cls is AVX_AWQ:
        dtype = module._decode_dtype_for_activation(module._dequant_scales_dtype)
    else:
        dtype = int4pack_decode_dtype(module, torch.bfloat16)

    def decode():
        return module.dequantize_weight(dtype=dtype)

    peak, actual = _profile_peak(decode)
    # The removed full-plane unpack peaked at 44.02 (GPTQ FP32 output) and
    # 27.02 (AWQ FP16 output) MiB because the unpacked codes and nibble
    # temporaries stayed live beside the output weight.
    budget = 40 * MIB if cls is AVX_GPTQ else 22 * MIB
    assert peak <= budget, f"AVX512 decode peaked {peak / MIB:.1f} MiB"

    if cls is AVX_AWQ:
        expected = _old_avx512_awq_decode(module, dtype)
    else:
        expected = _old_avx512_gptq_decode(module, dtype)
    assert torch.equal(actual, expected)


def test_unpack_hf_int4_row_slice_matches_full():
    """A tiled unpack returns exactly the requested rows of the full decode."""

    out_features, in_features = 64, 32
    generator = torch.Generator().manual_seed(97)
    packed = torch.randint(
        0,
        256,
        (out_features, in_features // 2),
        dtype=torch.uint8,
        generator=generator,
    )
    full = unpack_hf_int4(packed, out_features, in_features)
    for start, stop in (
        (0, in_features),
        (0, 2),
        (2, 4),
        (0, 30),
        (30, 32),
        (16, 16),
    ):
        sliced = unpack_hf_int4(
            packed,
            out_features,
            in_features,
            row_start=start,
            row_stop=stop,
        )
        assert torch.equal(sliced, full[:, start:stop])

    for start, stop in ((-1, 2), (0, 1), (0, in_features + 1), (5, 4)):
        with pytest.raises(ValueError):
            unpack_hf_int4(
                packed,
                out_features,
                in_features,
                row_start=start,
                row_stop=stop,
            )


@pytest.mark.parametrize("desc_act", [False, True])
@pytest.mark.parametrize("num_itr", [1, 2])
@pytest.mark.parametrize(
    "dtype", [None, torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_bounded_checkpoint_gptq_weight_matches_base(desc_act, num_itr, dtype):
    """The bounded decoder matches the base decoder bitwise for every layout."""

    module = _build_gptq(
        FUSED_GPTQ,
        in_features=256,
        out_features=128,
        group_size=64,
        desc_act=desc_act,
    )
    expected = PackableQuantLinear.dequantize_weight(
        module, num_itr=num_itr, dtype=dtype
    )
    actual = bounded_checkpoint_gptq_weight(
        module, num_itr=num_itr, dtype=dtype
    )
    assert actual is not None
    assert torch.equal(actual, expected)
