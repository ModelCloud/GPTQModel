# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Residual AWQ processor scratch stays bounded and bit-identical.

The asymmetric AWQ grid staging, fallback strategy intervals, clip-search
range guard, EoRA weight delta, DRQ refinement hand-off, GSQ teacher hand-off
and reservoir materialization/resize paths previously materialized full
weight-sized transient planes. These tests pin bounded peak bytes and
independent full-plane parity over dtypes, widths, group sizes and the
overflow/repair branches.
"""

from __future__ import annotations

import types
import weakref

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.looper.awq_processor as awq_processor
import gptqmodel.quantization.gsq_scalar as gsq_scalar
from gptqmodel.looper.awq_processor import (
    AWQProcessor,
    _awq_scaled_offset_replay,
    _awq_strategy_bounds,
    _awq_symmetric_decode_dtype,
)
from gptqmodel.looper.loop_processor import bind_resolved_module_config
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import (
    FORMAT,
    AWQConfig,
    CalibrationConfig,
    DRQConfig,
    FallbackStrategy,
    GSQConfig,
    MSEConfig,
)
from gptqmodel.quantization.fallback_smooth import affine_range_with_zero
from gptqmodel.quantization.gsq_scalar import ScalarGSQResult
from gptqmodel.quantization.quantizer import narrowing_loses_codes
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.packing_math import awq_storage_dtype, scale_to_storage_dtype
from gptqmodel_torch.awq import awq_affine_codes
from gptqmodel_torch.awq_quantize import (
    _awq_affine_qparams,
    _awq_bound_affine_codes,
    _awq_round_affine_codes,
    _quantize_affine_groups,
)
from tests.test_awq_clip_consistency import _sequential_clip_grid


pytestmark = [pytest.mark.cpu, pytest.mark.gpu]

CUDA_AVAILABLE = torch.cuda.is_available()
_CUDA = pytest.param(
    "cuda",
    marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA"),
)
_DEVICES = ["cpu", _CUDA]
_MIB = 1024 * 1024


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


def _assert_same_bits(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    if actual.is_floating_point():
        view = torch.int16 if actual.element_size() == 2 else torch.int32
        assert torch.equal(actual.view(view), expected.view(view))
    else:
        assert torch.equal(actual, expected)


class _Stub:
    """Expose the staging methods and the config fields they read."""

    def __init__(
        self,
        *,
        bits: int = 4,
        group_size: int = 128,
        sym: bool = False,
        fmt: FORMAT = FORMAT.GEMM,
        clip_budget: int | None = None,
    ):
        self.qcfg = AWQConfig(
            bits=bits,
            group_size=group_size,
            sym=sym,
            format=fmt,
            mse=MSEConfig(clip_grid_budget=clip_budget),
        )
        self.pack_weight = None

    _pseudo_quantize_tensor_into = AWQProcessor._pseudo_quantize_tensor_into
    pseudo_quantize_tensor = AWQProcessor.pseudo_quantize_tensor
    _compute_best_clip = AWQProcessor._compute_best_clip

    def _module_format(self, name, resolved_cfg=None):
        return self.qcfg.format


def _baseline_stage_affine(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    fmt: FORMAT,
    range_is_safe: bool = False,
):
    """The pre-change full-plane asymmetric staging path."""

    org_shape = src.shape
    if group_size > 0:
        src_view = src.view(-1, group_size)
        dst_view = dst.view(-1, group_size)
    else:
        src_view = src.reshape(org_shape[0], -1)
        dst_view = dst.reshape_as(src_view)
    decode_dtype = _awq_symmetric_decode_dtype(dst_view.dtype, fmt)
    max_int = (1 << bits) - 1
    scaled_offset = fmt in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ)
    scales, zeros, repair = _awq_affine_qparams(
        src_view,
        bits,
        scaled_zero_offset=scaled_offset,
        range_is_safe=range_is_safe,
        storage_dtype=decode_dtype,
    )
    codes = _awq_round_affine_codes(src_view, scales, zeros, max_int)
    if repair:
        codes = _awq_bound_affine_codes(codes, zeros, scales, max_int)
    if scaled_offset:
        dst_view.copy_(_awq_scaled_offset_replay(codes, scales, zeros))
    else:
        dst_view.copy_(codes)
        dst_view.sub_(zeros)
        dst_view.mul_(scales)
    if dst_view.dtype.is_floating_point:
        limits = torch.finfo(dst_view.dtype)
        dst_view.clamp_(limits.min, limits.max)


def _baseline_strategy_bounds_typed(values, strategy, sigma=3.0):
    if strategy is FallbackStrategy.MIDPOINT:
        return (
            values.amin(dim=1, keepdim=True),
            values.amax(dim=1, keepdim=True),
        )
    if strategy is FallbackStrategy.MEAN:
        center = values.mean(dim=1, keepdim=True)
        deviation = (values - center).abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        return center - deviation, center + deviation
    if strategy is FallbackStrategy.MEDIAN:
        center = values.median(dim=1, keepdim=True).values
        deviation = (values - center).abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        return center - deviation, center + deviation
    if strategy is FallbackStrategy.STDCLIP:
        center = values.mean(dim=1, keepdim=True)
        deviation = values.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-8)
        return center - sigma * deviation, center + sigma * deviation
    raise ValueError(f"Unsupported AWQ fallback strategy: {strategy}")


def _baseline_strategy_bounds(w, strategy, sigma=3.0):
    """The pre-change full-plane strategy interval helper."""

    minimum, maximum = _baseline_strategy_bounds_typed(w, strategy, sigma)
    if strategy is FallbackStrategy.MIDPOINT:
        return minimum, maximum
    if bool(torch.isfinite(minimum).all() & torch.isfinite(maximum).all()):
        return minimum, maximum
    wide = torch.promote_types(w.dtype, torch.float32)
    if wide == w.dtype:
        return minimum, maximum
    return _baseline_strategy_bounds_typed(w.to(wide), strategy, sigma)


def _baseline_pseudo_affine(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    fmt: FORMAT,
    strategy: FallbackStrategy = FallbackStrategy.RTN,
):
    """The pre-change full-plane asymmetric ``pseudo_quantize_tensor``."""

    org_w_shape = weight.shape
    input_dtype = weight.dtype
    w = weight.reshape(-1, group_size) if group_size > 0 else weight
    scaled_offset = fmt in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ)
    decode_dtype = _awq_symmetric_decode_dtype(input_dtype, fmt)
    max_int = (1 << bits) - 1
    if strategy is not FallbackStrategy.RTN:
        minimum, maximum = _baseline_strategy_bounds(w, strategy)
        minimum, maximum = affine_range_with_zero(minimum, maximum)
        scales, zeros, repair = _awq_affine_qparams(
            w,
            bits,
            scaled_zero_offset=scaled_offset,
            minimum=minimum,
            maximum=maximum,
            storage_dtype=decode_dtype,
        )
        codes = _awq_round_affine_codes(w, scales, zeros, max_int)
        if repair:
            codes = _awq_bound_affine_codes(codes, zeros, scales, max_int)
    else:
        codes, scales, zeros = _quantize_affine_groups(
            w,
            bits,
            scaled_zero_offset=scaled_offset,
            storage_dtype=decode_dtype,
        )
    pack_weight = None
    if scaled_offset:
        stored_scales = scales.to(torch.float16)
        pack_weight = (
            (codes.float() - zeros.float()) * stored_scales.float()
        ).reshape(org_w_shape)
        staged = _awq_scaled_offset_replay(codes, stored_scales, zeros).to(
            input_dtype
        )
    else:
        if narrowing_loses_codes(input_dtype, bits, False):
            pack_weight = (
                (codes.float() - zeros.float()) * scales.float()
            ).reshape(org_w_shape)
        staged = (codes - zeros) * scales
    zeros = zeros.view(org_w_shape[0], -1)
    if input_dtype.is_floating_point:
        limits = torch.finfo(input_dtype)
        staged.clamp_(limits.min, limits.max)
    scales = scales.view(org_w_shape[0], -1)
    staged = staged.reshape(org_w_shape).to(dtype=input_dtype)
    return staged, scales, zeros, pack_weight


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_asymmetric_staging_matches_full_plane_baseline(device, dtype, bits):
    device = torch.device(device)
    torch.manual_seed(20261231)
    weight = torch.randn(6, 128, dtype=dtype, device=device) * 0.2
    for group_size in (128, -1):
        for fmt in (FORMAT.GEMM, FORMAT.GEMV_FAST):
            for range_is_safe in (False, True):
                for in_place in (False, True):
                    stub = _Stub(
                        bits=bits, group_size=128, sym=False, fmt=fmt
                    )
                    expected = torch.empty_like(weight)
                    _baseline_stage_affine(
                        weight.clone(),
                        expected,
                        bits=bits,
                        group_size=group_size,
                        fmt=fmt,
                        range_is_safe=range_is_safe,
                    )
                    if in_place:
                        actual = weight.clone()
                        stub._pseudo_quantize_tensor_into(
                            actual,
                            actual,
                            bits=bits,
                            group_size=group_size,
                            sym=False,
                            format=fmt,
                            range_is_safe=range_is_safe,
                        )
                    else:
                        actual = torch.empty_like(weight)
                        stub._pseudo_quantize_tensor_into(
                            weight.clone(),
                            actual,
                            bits=bits,
                            group_size=group_size,
                            sym=False,
                            format=fmt,
                            range_is_safe=range_is_safe,
                        )
                    _assert_same_bits(actual, expected)


def test_asymmetric_staging_matches_baseline_on_repair_endpoints():
    device = torch.device("cpu")
    for dtype in (torch.float16, torch.bfloat16):
        high = torch.finfo(dtype).max
        row = torch.tensor(
            [high, -high, high / 2, -high / 2, 0.0, 1.0, -1.0, 2.0],
            dtype=dtype,
            device=device,
        )
        weight = row.repeat(4, 16).contiguous()
        for fmt in (FORMAT.GEMM, FORMAT.GEMV_FAST):
            bits_set = (4,) if fmt is FORMAT.GEMV_FAST else (4, 8)
            for bits in bits_set:
                stub = _Stub(bits=bits, group_size=128, sym=False, fmt=fmt)
                expected = torch.empty_like(weight)
                _baseline_stage_affine(
                    weight.clone(),
                    expected,
                    bits=bits,
                    group_size=128,
                    fmt=fmt,
                )
                actual = torch.empty_like(weight)
                stub._pseudo_quantize_tensor_into(
                    weight.clone(),
                    actual,
                    bits=bits,
                    group_size=128,
                    sym=False,
                    format=fmt,
                )
                _assert_same_bits(actual, expected)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_pseudo_quantize_affine_matches_full_plane_baseline(device, dtype, bits):
    device = torch.device(device)
    torch.manual_seed(20270101)
    weight = torch.randn(16, 128, dtype=dtype, device=device) * 0.25
    if dtype is torch.float16:
        weight[0, 0] = 65504.0
        weight[0, 1] = -65504.0
    for group_size in (32, -1):
        for fmt in (FORMAT.GEMM, FORMAT.GEMV_FAST):
            for strategy in (
                FallbackStrategy.RTN,
                FallbackStrategy.MEAN,
                FallbackStrategy.STDCLIP,
            ):
                stub = _Stub(bits=bits, group_size=128, sym=False, fmt=fmt)
                original = weight.clone()
                expected_w, expected_s, expected_z, expected_pack = (
                    _baseline_pseudo_affine(
                        weight,
                        bits=bits,
                        group_size=group_size,
                        fmt=fmt,
                        strategy=strategy,
                    )
                )
                actual_w, actual_s, actual_z = stub.pseudo_quantize_tensor(
                    weight,
                    bits=bits,
                    group_size=group_size,
                    format=fmt,
                    sym=False,
                    strategy=strategy,
                )
                _assert_same_bits(actual_w, expected_w)
                _assert_same_bits(actual_s, expected_s)
                _assert_same_bits(actual_z, expected_z)
                if expected_pack is None:
                    assert stub.pack_weight is None
                else:
                    _assert_same_bits(stub.pack_weight, expected_pack)
                assert torch.equal(weight, original)


@pytest.mark.parametrize(
    "strategy",
    [
        FallbackStrategy.MIDPOINT,
        FallbackStrategy.MEAN,
        FallbackStrategy.MEDIAN,
        FallbackStrategy.STDCLIP,
    ],
)
def test_strategy_bounds_match_full_plane_baseline(strategy):
    device = torch.device("cpu")
    torch.manual_seed(20270102)
    # > 4M elements forces the row-tile path.
    weight = torch.randn(1024, 8192, dtype=torch.float16, device=device) * 0.1
    if strategy is not FallbackStrategy.MIDPOINT:
        if strategy is FallbackStrategy.STDCLIP:
            weight[0] = torch.tensor(
                [60000.0, 0.0] * 4096, dtype=torch.float16, device=device
            )
        else:
            weight[0] = torch.full(
                (8192,), 60000.0, dtype=torch.float16, device=device
            )
            weight[0, -1] = 0.0
    expected_min, expected_max = _baseline_strategy_bounds(weight, strategy)
    actual_min, actual_max = _awq_strategy_bounds(weight, strategy)
    _assert_same_bits(actual_min, expected_min)
    _assert_same_bits(actual_max, expected_max)


def test_clip_search_matches_sequential_oracle_on_tiled_range():
    """The tiled clip range guard must not change the selected bound."""

    device = torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(4474)
    # 2048 * 2049 = 4,196,352 elements just crosses the 4M tiled guard.
    weight = torch.randn(2048, 2049, generator=generator, dtype=torch.float16)
    input_feat = torch.randn(3, 2049, generator=generator, dtype=torch.float16)
    qcfg = AWQConfig(
        bits=4,
        group_size=-1,
        sym=False,
        format=FORMAT.GEMV_FAST,
        mse=MSEConfig(clip_grid_budget=1 << 20),
    )
    stub = _Stub(
        bits=4, group_size=-1, sym=False, fmt=FORMAT.GEMV_FAST,
        clip_budget=1 << 20,
    )
    expected = _sequential_clip_grid(qcfg, weight, input_feat, max_shrink=0.05)
    actual = stub._compute_best_clip(
        weight,
        input_feat,
        bits=4,
        group_size=-1,
        format=FORMAT.GEMV_FAST,
        sym=False,
        clip_grid_budget=1 << 20,
        max_shrink=0.05,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_asymmetric_staging_peak_is_bounded(device):
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(712)
    weight = torch.randn(
        4096, 2048, dtype=torch.float16, device=device, generator=generator
    ) * 0.1
    out = torch.empty_like(weight)
    stub = _Stub(bits=4, group_size=128, sym=False, fmt=FORMAT.GEMV_FAST)

    def run():
        stub._pseudo_quantize_tensor_into(
            weight,
            out,
            bits=4,
            group_size=128,
            sym=False,
            format=FORMAT.GEMV_FAST,
        )

    peak = _peak_bytes(device, (weight, out), run)
    assert peak <= 16 * _MIB, f"asymmetric staging peak {peak / _MIB:.1f} MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_pseudo_quantize_affine_peak_is_bounded(device):
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(913)
    weight = torch.randn(
        4096, 2048, dtype=torch.float16, device=device, generator=generator
    ) * 0.1
    stub = _Stub(bits=4, group_size=128, sym=False, fmt=FORMAT.GEMV_FAST)

    peak = _peak_bytes(
        device,
        (weight,),
        lambda: stub.pseudo_quantize_tensor(
            weight,
            bits=4,
            group_size=128,
            format=FORMAT.GEMV_FAST,
            sym=False,
        ),
    )
    assert peak <= 80 * _MIB, f"asymmetric pseudo peak {peak / _MIB:.1f} MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_clip_search_range_peak_is_bounded(device):
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(4682)
    weight = torch.randn(
        4096, 2048, dtype=torch.float16, device=device, generator=generator
    ) * 0.1
    input_feat = torch.randn(
        4, 2048, dtype=torch.float16, device=device, generator=generator
    ) * 0.1
    stub = _Stub(
        bits=4, group_size=128, sym=False, fmt=FORMAT.GEMV_FAST,
        clip_budget=1 << 20,
    )

    peak = _peak_bytes(
        device,
        (weight, input_feat),
        lambda: stub._compute_best_clip(
            weight,
            input_feat,
            bits=4,
            group_size=128,
            format=FORMAT.GEMV_FAST,
            sym=False,
            clip_grid_budget=1 << 20,
            max_shrink=0.0,
        ),
    )
    assert peak <= 12 * _MIB, f"clip range peak {peak / _MIB:.1f} MiB"


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "strategy", [FallbackStrategy.MEAN, FallbackStrategy.MEDIAN]
)
def test_strategy_bounds_peak_is_bounded(device, strategy):
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(441)
    weight = torch.randn(
        8192, 1024, dtype=torch.float16, device=device, generator=generator
    ) * 0.1
    peak = _peak_bytes(
        device, (weight,), lambda: _awq_strategy_bounds(weight, strategy)
    )
    assert peak <= 24 * _MIB, f"{strategy} bounds peak {peak / _MIB:.1f} MiB"


def _make_processor(model, qcfg, *, calculate_w_wq_diff=False):
    proc = AWQProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        gptq_model=types.SimpleNamespace(
            model=model,
            qlinear_kernel=AwqTorchLinear,
            rotary_embedding=None,
            lm_head="lm_head",
        ),
        model=model,
        calculate_w_wq_diff=calculate_w_wq_diff,
    )
    proc.draw_progress = lambda *args, **kwargs: None
    proc.log_new_row = lambda *args, **kwargs: None
    return proc


def _eora_fixture(device, dtype, size):
    model = nn.Module()
    model.proj = nn.Linear(size, size, bias=False, dtype=dtype).to(device)
    with torch.no_grad():
        model.proj.weight.normal_(0, 0.1)
    qcfg = AWQConfig(
        bits=4,
        group_size=128,
        sym=True,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device=str(device)),
        fallback=None,
    )
    proc = _make_processor(model, qcfg, calculate_w_wq_diff=True)
    named = NamedModule(model.proj, "proj", "proj", 0)
    bind_resolved_module_config(named, qcfg.resolve_module_config("proj"))
    return model, proc, named


@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_eora_weight_diff_matches_oracle(dtype):
    device = torch.device("cpu")
    model, proc, named = _eora_fixture(device, dtype, 128)
    source = model.proj.weight.detach().clone()
    proc.apply_quant({"proj": named}, [])
    diff = named.state["w_wq_diff"]
    if dtype is torch.float16:
        expected = source - model.proj.weight.data
    else:
        expected = source.float() - model.proj.weight.data.float()
    assert diff.dtype == expected.dtype
    _assert_same_bits(diff, expected)


@pytest.mark.cpu
@pytest.mark.parametrize("device", _DEVICES)
def test_eora_apply_quant_peak_is_bounded(device):
    device = torch.device(device)
    model, proc, named = _eora_fixture(device, torch.bfloat16, 1024)
    peak = _peak_bytes(
        device,
        (model.proj.weight,),
        lambda: proc.apply_quant({"proj": named}, []),
    )
    assert peak <= 12 * _MIB, f"EoRA apply_quant peak {peak / _MIB:.1f} MiB"
    assert named.state["w_wq_diff"].dtype == torch.float32


def _fake_drq_refine(record=None):
    def refine(**kwargs):
        weight = kwargs["weight"]
        scales = kwargs["scales"]
        zeros = kwargs["zeros"]
        group_size = int(kwargs["group_size"])
        bits = int(kwargs["bits"])
        cols = weight.shape[1]
        group_index = group_size if group_size > 0 else cols
        max_code = (1 << bits) - 1
        wide = weight.float()
        codes = awq_affine_codes(wide, scales, zeros, group_index, max_code)
        if record is not None:
            record["weight_dtype"] = weight.dtype
        return types.SimpleNamespace(
            codes=codes, weight=wide, diagnostics={"fake": True}
        )

    return refine


def _drq_fixture(device, size, *, bits=4, group_size=128, fmt=FORMAT.GEMM):
    torch.manual_seed(20270103)
    weight = torch.randn(size, size, dtype=torch.float16, device=device) * 0.1
    stub = _Stub(bits=bits, group_size=group_size, sym=False, fmt=fmt)
    wq, scales, zeros = stub.pseudo_quantize_tensor(
        weight,
        bits=bits,
        group_size=group_size,
        format=fmt,
        sym=False,
    )
    return weight, wq, scales, zeros


def _run_drq(proc, named, weight, wq, scales, zeros, fmt):
    return proc._apply_drq_to_module(
        named,
        "proj",
        None,
        weight,
        weight.shape[1],
        wq,
        None,
        scales,
        zeros,
        bits=4,
        group_size=128,
        format=fmt,
        cfg=DRQConfig(
            rounds=1, search_size=8, check_size=8, shortlist=2,
            dtype="float32",
        ),
    )


@pytest.mark.cpu
@pytest.mark.parametrize("fmt", [FORMAT.GEMM, FORMAT.GEMV_FAST])
def test_drq_handoff_matches_full_plane_oracle(monkeypatch, fmt):
    weight, wq, scales, zeros = _drq_fixture(
        torch.device("cpu"), 128, fmt=fmt
    )
    monkeypatch.setattr(awq_processor, "refine_drq", _fake_drq_refine())
    named = types.SimpleNamespace(
        name="proj", full_name="proj", layer_index=0, state={}
    )
    proc = AWQProcessor.__new__(AWQProcessor)
    refined_wq, refined_pack, stored_scales, out_zeros = _run_drq(
        proc, named, weight, wq, scales, zeros, fmt
    )
    wide = weight.float()
    _assert_same_bits(refined_wq, wide.to(dtype=wq.dtype))
    if fmt is FORMAT.GEMM:
        expected_pack = wide
        expected_stored = scale_to_storage_dtype(
            scales,
            awq_storage_dtype(scales.dtype, gemm=True),
            label="test",
        )
    else:
        expected_stored = scale_to_storage_dtype(
            scales,
            awq_storage_dtype(scales.dtype, gemm=False),
            label="test",
        )
        zeros_logical = zeros.round().to(torch.int64)
        group_map = torch.arange(weight.shape[1]) // 128
        codes = awq_affine_codes(
            wide, expected_stored, zeros_logical, 128, (1 << 4) - 1
        )
        expected_pack = (
            codes - zeros_logical.index_select(1, group_map)
        ) * expected_stored.float().index_select(1, group_map)
    _assert_same_bits(refined_pack, expected_pack)
    _assert_same_bits(stored_scales, expected_stored)
    _assert_same_bits(out_zeros, zeros)


@pytest.mark.cpu
def test_drq_handoff_passes_native_weight_dtype(monkeypatch):
    weight, wq, scales, zeros = _drq_fixture(torch.device("cpu"), 128)
    record = {}
    monkeypatch.setattr(
        awq_processor, "refine_drq", _fake_drq_refine(record)
    )
    named = types.SimpleNamespace(
        name="proj", full_name="proj", layer_index=0, state={}
    )
    proc = AWQProcessor.__new__(AWQProcessor)
    _run_drq(proc, named, weight, wq, scales, zeros, FORMAT.GEMM)
    assert record["weight_dtype"] is torch.float16


@pytest.mark.cpu
def test_drq_handoff_peak_is_bounded(monkeypatch):
    device = torch.device("cpu")
    weight, wq, scales, zeros = _drq_fixture(device, 512)
    monkeypatch.setattr(awq_processor, "refine_drq", _fake_drq_refine())
    named = types.SimpleNamespace(
        name="proj", full_name="proj", layer_index=0, state={}
    )
    proc = AWQProcessor.__new__(AWQProcessor)
    peak = _peak_bytes(
        device,
        (weight, wq, scales, zeros),
        lambda: _run_drq(
            proc, named, weight, wq, scales, zeros, FORMAT.GEMM
        ),
    )
    # The old path widened the full source weight and scanned a full-size
    # finite mask; the bounded hand-off stays near 9 MiB at 512x512.
    assert peak <= 11 * _MIB, f"DRQ hand-off peak {peak / _MIB:.1f} MiB"


@pytest.mark.cpu
def test_drq_tiled_finite_guard_rejects_nonfinite(monkeypatch):
    weight, wq, scales, zeros = _drq_fixture(torch.device("cpu"), 128)

    def bad_refine(**kwargs):
        result = _fake_drq_refine()(**kwargs)
        result.weight = result.weight.clone()
        result.weight[-1, -1] = float("inf")
        return result

    monkeypatch.setattr(awq_processor, "refine_drq", bad_refine)
    named = types.SimpleNamespace(
        name="proj", full_name="proj", layer_index=0, state={}
    )
    proc = AWQProcessor.__new__(AWQProcessor)
    with pytest.raises(ValueError, match="overflows"):
        _run_drq(
            proc, named, weight, wq, scales, zeros, FORMAT.GEMM
        )


@pytest.mark.cpu
def test_gsq_teacher_keeps_source_dtype(monkeypatch):
    device = torch.device("cpu")
    model = nn.Module()
    model.proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        model.proj.weight.normal_(0, 0.1)
    qcfg = AWQConfig(
        bits=4,
        group_size=128,
        sym=True,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device=str(device)),
        gsq=GSQConfig(enabled=True),
    )
    seen = []

    def fake_refine(
        weight, scales, zeros, g_idx, *, target, bits, config=None,
        hessian=None, inputs=None, packing="gptq", scale_dtype=torch.float16,
        cross_moment=None, cross_alpha=1.0, _metric=None, _row_start=0,
    ):
        seen.append(target)
        return ScalarGSQResult(
            weight, scales, zeros, g_idx, None, None, [], skipped=True
        )

    monkeypatch.setattr(gsq_scalar, "refine_affine_scalar", fake_refine)
    proc = _make_processor(model, qcfg, calculate_w_wq_diff=False)
    named = NamedModule(model.proj, "proj", "proj", 0)
    bind_resolved_module_config(named, qcfg.resolve_module_config("proj"))
    proc.apply_quant({"proj": named}, [])
    assert len(seen) == 1
    assert seen[0].dtype is torch.bfloat16
    assert seen[0].shape == model.proj.weight.shape


def _reservoir_entry(hidden, cap, used, candidates):
    generator = torch.Generator().manual_seed(5384)
    buffer = torch.randn(cap, hidden, dtype=torch.float16)
    priorities = torch.rand(cap, dtype=torch.float64, generator=generator)
    sources = torch.zeros(cap, dtype=torch.int64)
    rows = torch.arange(cap, dtype=torch.int64)
    return {
        "reservoir_buffer": buffer,
        "reservoir_priorities": priorities,
        "reservoir_sources": sources,
        "reservoir_rows": rows,
        "reservoir_used": used,
        "reservoir_candidates": candidates,
    }


@pytest.mark.cpu
def test_reservoir_materialize_matches_oracle_and_bounded_peak():
    hidden, cap, used = 2048, 1024, 512
    generator = torch.Generator().manual_seed(700)
    candidates = [
        (
            torch.randn(1024, hidden, dtype=torch.float16),
            torch.rand(1024, dtype=torch.float64, generator=generator),
            torch.ones(1024, dtype=torch.int64),
            torch.arange(1024, dtype=torch.int64),
        )
        for _ in range(2)
    ]
    entry = _reservoir_entry(hidden, cap, used, candidates)
    old_buffer = entry["reservoir_buffer"].clone()
    old_priorities = entry["reservoir_priorities"].clone()
    old_sources = entry["reservoir_sources"].clone()
    old_rows = entry["reservoir_rows"].clone()
    candidate_copies = [
        (part[0].clone(), part[1].clone(), part[2].clone(), part[3].clone())
        for part in candidates
    ]
    proc = AWQProcessor.__new__(AWQProcessor)
    peak = _peak_bytes(
        torch.device("cpu"),
        (
            entry["reservoir_buffer"],
            entry["reservoir_priorities"],
            entry["reservoir_sources"],
            entry["reservoir_rows"],
            old_buffer,
            old_priorities,
            old_sources,
            old_rows,
            *(tensor for part in candidate_copies for tensor in part),
        ),
        lambda: proc._materialize_reservoir_provenance(entry),
    )
    assert peak <= 8 * _MIB, f"reservoir materialize peak {peak / _MIB:.1f} MiB"
    all_priorities = torch.cat(
        [old_priorities[:used]] + [part[1] for part in candidate_copies]
    )
    all_sources = torch.cat(
        [old_sources[:used]] + [part[2] for part in candidate_copies]
    )
    all_rows = torch.cat(
        [old_rows[:used]] + [part[3] for part in candidate_copies]
    )
    all_values = torch.cat(
        [old_buffer[:used]] + [part[0] for part in candidate_copies], dim=0
    )
    keep = torch.argsort(all_priorities, stable=True)[:cap]
    expected_values = all_values.index_select(0, keep)
    expected_provenance = list(
        zip(
            all_sources.index_select(0, keep).tolist(),
            all_rows.index_select(0, keep).tolist(),
        )
    )
    assert entry["inputs"][0].shape == (1, cap, hidden)
    assert torch.equal(entry["inputs"][0][0], expected_values)
    assert entry["provenance"] == expected_provenance


@pytest.mark.cpu
def test_reservoir_resize_keeps_rows_and_stays_bounded():
    hidden, old_cap, new_cap, count = 2048, 512, 1024, 256
    old_buffer = torch.randn(old_cap, hidden, dtype=torch.float16)
    old_priorities = torch.rand(old_cap, dtype=torch.float64)
    old_sources = torch.zeros(old_cap, dtype=torch.int64)
    old_rows = torch.arange(old_cap, dtype=torch.int64)
    rows = torch.randn(count, hidden, dtype=torch.float16)
    priorities = torch.rand(count, dtype=torch.float64)
    row_indices = torch.arange(count, dtype=torch.int64)
    entry = {
        "reservoir_buffer": old_buffer,
        "reservoir_priorities": old_priorities,
        "reservoir_sources": old_sources,
        "reservoir_rows": old_rows,
        "reservoir_used": old_cap,
    }
    proc = AWQProcessor.__new__(AWQProcessor)
    peak = _peak_bytes(
        torch.device("cpu"),
        (old_buffer, old_priorities, old_sources, old_rows,
         rows, priorities, row_indices),
        lambda: proc._merge_reservoir_rows(
            entry, rows, priorities, source_index=1,
            budget_cap=new_cap, row_indices=row_indices,
        ),
    )
    assert peak <= 5 * _MIB, f"reservoir resize peak {peak / _MIB:.1f} MiB"
    assert entry["reservoir_buffer"].shape == (new_cap, hidden)
    assert entry["reservoir_used"] == old_cap + count
    assert torch.equal(entry["reservoir_buffer"][:old_cap], old_buffer)
    assert torch.equal(entry["reservoir_buffer"][old_cap:old_cap + count], rows)
    assert torch.equal(
        entry["reservoir_priorities"][:old_cap], old_priorities
    )
    assert torch.equal(
        entry["reservoir_priorities"][old_cap:old_cap + count], priorities
    )
    assert torch.equal(entry["reservoir_sources"][old_cap:old_cap + count],
                       torch.ones(count, dtype=torch.int64))
    assert torch.equal(entry["reservoir_rows"][old_cap:old_cap + count],
                       row_indices)
