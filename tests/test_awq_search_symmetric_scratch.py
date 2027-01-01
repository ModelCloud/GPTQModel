# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Symmetric AWQ replay staging and bound precheck stay bounded and bit-identical.

``AWQProcessor._pseudo_quantize_tensor_into`` stages every candidate scale during
the scale search. For the default symmetric grid the old path materialized the
full ``abs(weight)`` plane and a full FP32/FP64 quotient plane on every candidate.
``_awq_symmetric_bound_flags`` likewise took the full ``abs(master)`` plane once
per scaling group before scoring. The final ``pseudo_quantize_tensor`` staging
also materialized the full magnitude, quotient, bound and failure planes. All
three paths now reduce bounded row tiles.

These tests pin the memory ceiling and bitwise parity with an independent
full-plane baseline over dtypes, bits, group sizes, the supplied-bound clip path,
overflow guards, fallback strategies and in-place ``src == dst`` staging.
"""

from __future__ import annotations

import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.awq_processor import (
    AWQProcessor,
    _awq_repair_symmetric_scale,
    _awq_strategy_bounds,
    _awq_symmetric_bound_flags,
    _awq_symmetric_code_bound,
    _awq_symmetric_decode_dtype,
)
from gptqmodel.quantization.config import FORMAT, AWQConfig, FallbackStrategy
from gptqmodel.quantization.fallback_smooth import symmetric_range_from_bounds
from gptqmodel_torch.awq import _awq_round_quotient
from gptqmodel_torch.scale_storage import scale_storage_floor


pytestmark = [pytest.mark.cpu, pytest.mark.gpu]

CUDA_AVAILABLE = torch.cuda.is_available()


class _AllocationProbe(TorchDispatchMode):
    """Peak live bytes of storages allocated after the inputs."""

    def __init__(self, inputs=()):
        super().__init__()
        self._existing = {
            tensor.untyped_storage().data_ptr()
            for tensor in inputs
            if isinstance(tensor, torch.Tensor)
        }
        self._live = {}
        self.peak_bytes = 0

    def _live_bytes(self):
        total = 0
        dead = []
        for ptr, (ref, nbytes) in self._live.items():
            if ref() is None:
                dead.append(ptr)
            else:
                total += nbytes
        for ptr in dead:
            del self._live[ptr]
        return total

    def _record(self, value):
        if not isinstance(value, torch.Tensor):
            return
        storage = value.untyped_storage()
        ptr = storage.data_ptr()
        if ptr == 0 or ptr in self._existing or ptr in self._live:
            return
        self._live[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        values = out if isinstance(out, tuple) else (out,)
        for value in values:
            self._record(value)
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())
        return out


def _peak_bytes(device: torch.device, inputs, fn):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del result
        return peak
    with _AllocationProbe(inputs) as probe:
        result = fn()
    del result
    return probe.peak_bytes


class _Stub:
    """Expose only the staging methods and the config fields they read."""

    def __init__(self, fmt=FORMAT.GEMM, bits=4, group_size=128):
        self.qcfg = AWQConfig(bits=bits, group_size=group_size, sym=True, format=fmt)
        self.pack_weight = None

    _pseudo_quantize_tensor_into = AWQProcessor._pseudo_quantize_tensor_into
    pseudo_quantize_tensor = AWQProcessor.pseudo_quantize_tensor


def _baseline_stage(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    fmt: FORMAT = FORMAT.GEMM,
    skip_symmetric_bounds: bool = True,
    abs_max: torch.Tensor | None = None,
):
    """The pre-change full-plane symmetric staging path, for bitwise parity."""

    org_shape = src.shape
    if group_size > 0:
        src_view = src.view(-1, group_size)
        dst_view = dst.view(-1, group_size)
    else:
        src_view = src.reshape(org_shape[0], -1)
        dst_view = dst.reshape(org_shape[0], -1)
    decode_dtype = _awq_symmetric_decode_dtype(dst_view.dtype, fmt)
    if abs_max is None:
        max_val = src_view.abs().amax(dim=1, keepdim=True)
    else:
        max_val = abs_max.reshape(src_view.shape[0], 1)
    max_int = 2 ** (bits - 1) - 1
    scales = (max_val / max_int).clamp_(min=scale_storage_floor(decode_dtype))
    if not skip_symmetric_bounds:
        scales = _awq_repair_symmetric_scale(scales, max_val, max_int, decode_dtype)
    dst_view.copy_(_awq_round_quotient(src_view, scales))
    if not skip_symmetric_bounds:
        bound = _awq_symmetric_code_bound(scales, max_int, decode_dtype)
        torch.clamp(dst_view, -bound, bound, out=dst_view)
    dst_view.mul_(scales)
    if dst_view.dtype.is_floating_point:
        limits = torch.finfo(dst_view.dtype)
        dst_view.clamp_(limits.min, limits.max)


def _baseline_bound_flags(entries, candidate_abs, margin=0.99):
    flags = [False] * len(entries)
    if candidate_abs is None or not candidate_abs.numel():
        return flags
    pending = {}
    for index, entry in enumerate(entries):
        if entry is None:
            continue
        master, decode_dtype = entry
        if not master.numel():
            continue
        pending.setdefault(master.device, []).append((index, master, decode_dtype))
    for device, group in pending.items():
        candidates = candidate_abs.to(device=device)
        scaled_maxima = []
        for _, master, _ in group:
            column_max = master.detach().abs().amax(dim=0)
            scaled_maxima.append((column_max.unsqueeze(0) * candidates).amax())
        host = torch.stack(scaled_maxima).cpu().tolist()
        for (index, _, decode_dtype), scaled_max in zip(group, host, strict=True):
            limit = float(torch.finfo(decode_dtype).max) * margin
            flags[index] = math.isfinite(scaled_max) and scaled_max <= limit
    return flags


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"))],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("skip_guards", [True, False], ids=["safe-skip", "guards"])
def test_symmetric_staging_matches_the_full_plane_baseline(device, dtype, bits, skip_guards):
    torch.manual_seed(20261231)
    weight = torch.randn(6, 128, dtype=dtype, device=device) * 0.2
    stub = _Stub(bits=bits, group_size=128)
    for group_size in (128, -1):
        src = weight.clone()
        expected = torch.empty_like(src)
        _baseline_stage(
            src.clone(), expected, bits=bits, group_size=group_size,
            skip_symmetric_bounds=skip_guards,
        )
        actual = torch.empty_like(src)
        stub._pseudo_quantize_tensor_into(
            src.clone(), actual, bits=bits, group_size=group_size, sym=True,
            format=FORMAT.GEMM, skip_symmetric_bounds=skip_guards,
        )
        assert torch.equal(actual, expected)

        # The replay path passes the same tensor as source and destination.
        in_place_baseline = src.clone()
        _baseline_stage(
            in_place_baseline, in_place_baseline, bits=bits, group_size=group_size,
            skip_symmetric_bounds=skip_guards,
        )
        in_place = src.clone()
        stub._pseudo_quantize_tensor_into(
            in_place, in_place, bits=bits, group_size=group_size, sym=True,
            format=FORMAT.GEMM, skip_symmetric_bounds=skip_guards,
        )
        assert torch.equal(in_place, expected)
        assert torch.equal(in_place, in_place_baseline)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_symmetric_staging_matches_baseline_on_overflow_and_supplied_bound(dtype):
    device = torch.device("cpu")
    high = torch.finfo(torch.float16).max if dtype is torch.float16 else 1e30
    row = torch.tensor(
        [high, -high, high / 2, -high / 2, 65504.0, 60000.0, 0.0, 1.0],
        dtype=dtype,
        device=device,
    )
    weight = row.repeat(4, 16).contiguous()
    stub = _Stub(bits=4, group_size=8)
    for skip_guards in (False, True):
        expected = torch.empty_like(weight)
        _baseline_stage(
            weight.clone(), expected, bits=4, group_size=8,
            skip_symmetric_bounds=skip_guards,
        )
        actual = torch.empty_like(weight)
        stub._pseudo_quantize_tensor_into(
            weight.clone(), actual, bits=4, group_size=8, sym=True,
            format=FORMAT.GEMM, skip_symmetric_bounds=skip_guards,
        )
        assert torch.equal(actual, expected)

    # The clip search supplies an explicit per-group amplitude instead of
    # deriving it from the clamped source. The tiled path must consume the same
    # bound for every row tile.
    large = torch.randn(40, 128, dtype=dtype, device=device) * 0.2
    bound = large.abs().amax(dim=1, keepdim=True)
    expected = torch.empty_like(large)
    _baseline_stage(
        large.clone(), expected, bits=4, group_size=128,
        skip_symmetric_bounds=True, abs_max=bound,
    )
    actual = torch.empty_like(large)
    stub._pseudo_quantize_tensor_into(
        large.clone(), actual, bits=4, group_size=128, sym=True,
        format=FORMAT.GEMM, skip_symmetric_bounds=True, abs_max=bound,
    )
    assert torch.equal(actual, expected)


def test_symmetric_staging_has_an_independent_safe_grid_oracle():
    # amplitude == max_int gives an exact scale of 1, so an FP64 scalar oracle
    # can compute the rounded grid without reusing the staging helper.
    weight = torch.tensor(
        [[0.0, 0.5, 1.5, 2.5, -0.5, -1.5, 7.0, -7.0]], dtype=torch.float16
    )
    stub = _Stub(bits=4, group_size=8)
    actual = torch.empty_like(weight)
    stub._pseudo_quantize_tensor_into(
        weight, actual, bits=4, group_size=8, sym=True,
        format=FORMAT.GEMM, skip_symmetric_bounds=True,
    )
    oracle = torch.round(weight.double()).to(weight.dtype)
    assert torch.equal(actual, oracle)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"))],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_symmetric_staging_peak_is_bounded(device, dtype):
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(712)
    weight = torch.randn(4096, 4096, dtype=dtype, device=device, generator=generator) * 0.1
    out = torch.empty_like(weight)
    stub = _Stub(bits=4, group_size=128)

    def run():
        stub._pseudo_quantize_tensor_into(
            weight, out, bits=4, group_size=-1, sym=True,
            format=FORMAT.GEMM, skip_symmetric_bounds=True,
        )

    peak = _peak_bytes(device, (weight, out), run)
    # The old full-plane path materialized a 64 MiB FP32 quotient for FP16
    # (and an FP64/FP32 plane for FP32); the tiled path stays near 16-24 MiB.
    assert peak <= 28 * 1024 * 1024, f"staging peak {peak / 1048576:.1f} MiB"


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"))],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_bound_flag_master_plane_is_bounded(device, dtype):
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(912)
    weight = torch.randn(8192, 4096, dtype=dtype, device=device, generator=generator) * 0.1
    candidates = torch.rand(20, 4096, dtype=dtype, device=device, generator=generator)
    entries = [(weight, torch.float16)]

    expected = _baseline_bound_flags(entries, candidates)
    peak = _peak_bytes(device, (weight, candidates), lambda: _awq_symmetric_bound_flags(entries, candidates))
    assert _awq_symmetric_bound_flags(entries, candidates) == expected
    # The old full-plane abs() cost 64-128 MiB plus the reduction workspace.
    assert peak <= 56 * 1024 * 1024, f"bound-flag peak {peak / 1048576:.1f} MiB"


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"))],
)
def test_bound_flags_match_baseline_on_edge_values(device):
    device = torch.device(device)
    candidates = torch.stack(
        [
            torch.full((64,), 0.01, device=device),
            torch.full((64,), 100.0, device=device),
            torch.full((64,), float("nan"), device=device),
        ]
    )
    ordinary = torch.randn(16, 64, dtype=torch.float16, device=device) * 0.02
    overflow = torch.full((16, 64), 65504.0, dtype=torch.float16, device=device)
    non_finite = ordinary.clone()
    non_finite[0, 0] = float("inf")
    empty = ordinary.new_empty((0, 64))
    entries = [(w, torch.float16) for w in (ordinary, overflow, non_finite, empty)]
    assert _awq_symmetric_bound_flags(entries, candidates) == _baseline_bound_flags(entries, candidates)
    # The tiled column max must still propagate a NaN.
    nan_weight = ordinary.clone()
    nan_weight[5, 3] = float("nan")
    assert _awq_symmetric_bound_flags([(nan_weight, torch.float16)], candidates) == _baseline_bound_flags(
        [(nan_weight, torch.float16)], candidates
    )


def _baseline_pseudo_symmetric(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    fmt: FORMAT,
    strategy: FallbackStrategy | None = None,
):
    """The pre-change full-plane ``pseudo_quantize_tensor`` symmetric path."""

    org_w_shape = weight.shape
    input_dtype = weight.dtype
    w = weight.reshape(-1, group_size) if group_size > 0 else weight
    decode_dtype = _awq_symmetric_decode_dtype(input_dtype, fmt)
    if strategy is not None and strategy is not FallbackStrategy.RTN:
        minimum, maximum = _awq_strategy_bounds(w, strategy)
        _, maximum = symmetric_range_from_bounds(minimum, maximum)
        amplitude = maximum
    else:
        amplitude = w.abs().amax(dim=1, keepdim=True)
    max_int = 2 ** (bits - 1) - 1
    min_int = -(2 ** (bits - 1))
    scales = (amplitude / max_int).to(w.dtype).clamp_(min=scale_storage_floor(decode_dtype))
    scales = _awq_repair_symmetric_scale(scales, amplitude, max_int, decode_dtype)
    codes = _awq_round_quotient(w, scales).to(w.dtype)
    bound = _awq_symmetric_code_bound(scales, max_int, decode_dtype)
    codes = torch.maximum(torch.minimum(codes, bound), -bound).clamp_(min_int, max_int)
    staged = codes * scales
    failures = ~torch.isfinite(scales) | torch.isnan(staged)
    failures = failures | ~torch.isfinite(staged.to(decode_dtype))
    assert not bool(failures.any())
    if input_dtype.is_floating_point:
        limits = torch.finfo(input_dtype)
        staged.clamp_(limits.min, limits.max)
    scales = scales.view(org_w_shape[0], -1)
    zeros = torch.full_like(scales, 2 ** (bits - 1))
    return staged.reshape(org_w_shape).to(dtype=input_dtype), scales, zeros


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"))],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("group_size", [32, 128, -1])
def test_pseudo_quantize_symmetric_matches_full_plane_baseline(device, dtype, bits, group_size):
    """The final staged weight and its metadata stay bit-identical to the full plane path."""

    device = torch.device(device)
    torch.manual_seed(20270101)
    shape = (40, 128) if group_size > 0 else (7, 128)
    weight = (torch.randn(shape, dtype=dtype, device=device) * 0.25)
    if dtype in (torch.float16, torch.float32):
        # Include the exact FP16 top-code rounding boundary and its negative.
        # BF16 rounds 65504 to 65536 and is covered by the ordinary random rows.
        weight[0, 0] = 65504.0
        weight[0, 1] = -65504.0
    for fmt in (FORMAT.GEMM, FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ):
        stub = _Stub(fmt=fmt, bits=bits, group_size=group_size)
        original = weight.clone()
        expected = _baseline_pseudo_symmetric(
            weight, bits=bits, group_size=group_size, fmt=fmt
        )
        actual = stub.pseudo_quantize_tensor(
            weight, bits=bits, group_size=group_size, format=fmt, sym=True
        )
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])
        assert torch.equal(actual[2], expected[2])
        assert actual[0].dtype == weight.dtype
        assert torch.equal(weight, original), "pseudo-quantization must not mutate the source weight"
        assert stub.pack_weight is None


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"))],
)
@pytest.mark.parametrize(
    "strategy",
    [FallbackStrategy.MEAN, FallbackStrategy.MEDIAN, FallbackStrategy.STDCLIP],
    ids=["mean", "median", "stdclip"],
)
def test_pseudo_quantize_symmetric_fallback_matches_baseline(device, strategy):
    """A wide fallback amplitude is narrowed per row tile with the same grid."""

    device = torch.device(device)
    torch.manual_seed(20270102)
    weight = torch.randn(8, 128, dtype=torch.float16, device=device) * 0.1
    # The #5821 alternating range selects an FP16 scale from a wider amplitude.
    weight[0] = torch.tensor([-60000.0, 60000.0] * 64, dtype=torch.float16, device=device)
    stub = _Stub(fmt=FORMAT.GEMV_FAST, bits=4, group_size=128)
    expected = _baseline_pseudo_symmetric(
        weight, bits=4, group_size=128, fmt=FORMAT.GEMV_FAST, strategy=strategy
    )
    actual = stub.pseudo_quantize_tensor(
        weight.clone(), bits=4, group_size=128, format=FORMAT.GEMV_FAST,
        sym=True, strategy=strategy,
    )
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert torch.equal(actual[2], expected[2])


def test_pseudo_quantize_symmetric_rejects_nonfinite_weights():
    """The tiled failure reduction must still raise on a NaN weight."""

    stub = _Stub(fmt=FORMAT.GEMM, bits=4, group_size=128)
    weight = torch.randn(16, 128, dtype=torch.float16) * 0.1
    weight[3, 7] = float("nan")
    with pytest.raises(AssertionError):
        stub.pseudo_quantize_tensor(weight, bits=4, group_size=128, sym=True)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"))],
)
def test_pseudo_quantize_symmetric_peak_is_bounded(device):
    """A 64 MiB weight must not allocate several full-weight staging planes."""

    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(20270103)
    weight = torch.randn(8192, 4096, dtype=torch.float16, device=device, generator=generator) * 0.1
    stub = _Stub(fmt=FORMAT.GEMM, bits=4, group_size=-1)

    def run():
        return stub.pseudo_quantize_tensor(weight, bits=4, group_size=-1, sym=True)

    peak = _peak_bytes(device, (weight,), run)
    weight_bytes = weight.numel() * weight.element_size()
    # The old path materialized an FP16 magnitude plane, an FP32 quotient plane,
    # two FP16 bound planes and boolean failure planes (~4x weight bytes). The
    # tiled path keeps the returned weight plus bounded tile scratch.
    assert peak <= 2 * weight_bytes, f"pseudo-quantize peak {peak / 1048576:.1f} MiB"
