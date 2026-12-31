# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-scratch bounds and tiled parity for the JointQ solver."""

from __future__ import annotations

import copy
import inspect

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization import jointq as jointq_mod
from gptqmodel.quantization.config import GPTQConfig, JointQConfig
from gptqmodel.quantization.jointq import JointQ
from tests.memory_measurement import measure_peak_memory


_MIB = 1 << 20

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
    ),
]


def _cpu_peak(fn):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = fn()
    events = [e for e in prof.events() if e.self_cpu_memory_usage != 0]
    events.sort(key=lambda e: (e.time_range.start, e.time_range.end))
    live = 0
    peak = 0
    for event in events:
        live += event.self_cpu_memory_usage
        peak = max(peak, live)
    return peak, result


def _cuda_peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before, result


def _peak(device, fn):
    if str(device).startswith("cuda"):
        return _cuda_peak(fn)
    return _cpu_peak(fn)


def _build_plan(device, cols, group_size, g_idx=None):
    if g_idx is None:
        g_idx = torch.arange(cols, dtype=torch.int32, device=device) // group_size
        groups = cols // group_size
    else:
        groups = int(g_idx.max()) + 1
    return jointq_mod._build_group_plan(g_idx.to(device), groups)


def _bitwise_equal(actual, expected):
    if actual.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return torch.equal(
            actual.contiguous().view(torch.int8),
            expected.contiguous().view(torch.int8),
        )
    return torch.equal(actual, expected)


def _reference_codes(reconstruction, scales, zero, plan, max_code):
    scale_cols = plan.expand(scales.float())
    zero_scale = scale_cols == 0
    safe_scale = torch.where(zero_scale, torch.ones_like(scale_cols), scale_cols)
    codes = torch.round((reconstruction.float() + zero * safe_scale) / safe_scale)
    codes = codes.clamp_(0, max_code).to(torch.int64)
    return torch.where(zero_scale, torch.full_like(codes, int(zero)), codes)


def _reference_finalize(
    codes,
    scales,
    fallback_codes,
    fallback_scales,
    plan,
    zero,
    *,
    bound_for_fp16=False,
):
    stored = scales.float().half()
    zero_scale = scales == 0
    bad = ~torch.isfinite(scales) | (scales < 0) | ~torch.isfinite(stored) | ((stored == 0) & ~zero_scale)
    if bool(bad.any()):
        fallback = fallback_scales.float()
        fallback_stored = fallback.half()
        fallback_valid = (
            torch.isfinite(fallback) & (fallback > 0) & torch.isfinite(fallback_stored) & (fallback_stored > 0)
        )
        if not bool(fallback_valid.all()):
            raise ValueError("fallback scales")
        stored = torch.where(bad, fallback_stored, stored)
        codes = torch.where(plan.expand(bad), fallback_codes, codes)
    if bool(zero_scale.any()):
        stored.masked_fill_(zero_scale, jointq_mod._STORAGE_FLOOR)
        codes = codes.masked_fill(plan.expand(zero_scale), int(zero))
    if bound_for_fp16 and bool((stored > jointq_mod._FP16_MAX / zero).any()):
        for group_index, group_columns in enumerate(plan.columns):
            centered = codes.index_select(1, group_columns) - int(zero)
            peak_code = centered.abs().amax(dim=1).clamp_min(1)
            limit = jointq_mod._FP16_MAX / peak_code.float()
            rounded_limit = limit.half()
            bound = torch.where(
                rounded_limit.float() > limit,
                torch.nextafter(rounded_limit, torch.zeros_like(rounded_limit)),
                rounded_limit,
            )
            stored[:, group_index].clamp_(max=bound)
    return codes, stored.float()


@pytest.mark.parametrize("device", _DEVICES)
def test_codes_from_reconstruction_scratch_is_bounded(device):
    rows, cols, group_size = 2048, 2048, 64
    g_idx = torch.arange(cols, dtype=torch.int32, device=device) // group_size
    plan = jointq_mod._build_group_plan(g_idx, cols // group_size)
    reconstruction = torch.randn(rows, cols, dtype=torch.float64, device=device)
    scales = torch.rand(rows, cols // group_size, dtype=torch.float32, device=device) + 0.05

    peak, codes = _peak(
        device,
        lambda: jointq_mod._codes_from_reconstruction(reconstruction, scales, 8.0, plan, 15),
    )

    assert codes.shape == (rows, cols) and codes.dtype == torch.int64
    # 32 MiB output plus at most ~25 MiB of 512-row tile scratch.
    assert peak <= 64 * _MIB, f"codes scratch {peak / _MIB:.1f} MiB exceeded 64 MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_dequantize_scratch_is_bounded(device):
    rows, cols, group_size = 2048, 2048, 64
    g_idx = torch.arange(cols, dtype=torch.int32, device=device) // group_size
    plan = jointq_mod._build_group_plan(g_idx, cols // group_size)
    codes = torch.randint(0, 16, (rows, cols), dtype=torch.int64, device=device)
    scales = torch.rand(rows, cols // group_size, dtype=torch.float64, device=device) + 0.05

    peak, output = _peak(
        device,
        lambda: jointq_mod._dequantize(codes, scales, 8.0, plan),
    )

    assert output.shape == codes.shape and output.dtype == scales.dtype
    # 32 MiB output plus one bounded expanded-scale tile.
    assert peak <= 64 * _MIB, f"dequantize scratch {peak / _MIB:.1f} MiB exceeded 64 MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_joint_scale_solve_scratch_is_bounded(device):
    rows, cols, group_size = 1024, 1024, 64
    g_idx = torch.arange(cols, dtype=torch.int32, device=device) // group_size
    plan = jointq_mod._build_group_plan(g_idx, cols // group_size)
    torch.manual_seed(20261217)
    weight = torch.randn(rows, cols, dtype=torch.float64, device=device)
    basis = torch.randn(cols, cols, dtype=torch.float64, device=device)
    hessian = basis @ basis.T + 0.5 * torch.eye(cols, dtype=torch.float64, device=device)
    codes = torch.randint(0, 16, (rows, cols), dtype=torch.int64, device=device)
    scales = torch.rand(rows, cols // group_size, dtype=torch.float64, device=device) + 0.05

    def run():
        return jointq_mod._joint_scale_solve(
            weight,
            codes,
            scales,
            hessian,
            plan,
            8.0,
            tolerance=1e-12,
            nsamples=16,
            scale_bound=8190.0,
        )

    def validate(result):
        out_scales, out_phi = result
        assert out_scales.shape == scales.shape and out_phi.shape == (rows,)

    if device == "cuda":
        report = measure_peak_memory(
            run,
            validate=validate,
            baseline_matmul_shapes=[((512, 1024), (1024, 1024), torch.float64)],
            device=device,
        )
        report.assert_within(20 * _MIB, label="JointQ scale solve")
    else:
        peak, result = _peak(device, run)
        validate(result)
        assert peak <= 32 * _MIB, f"joint scale solve scratch {peak / _MIB:.1f} MiB exceeded 32 MiB"


@pytest.mark.parametrize("device", _DEVICES)
def test_local_search_scratch_is_bounded(device):
    rows, cols, group_size = 1024, 1024, 64
    g_idx = torch.arange(cols, dtype=torch.int32, device=device) // group_size
    plan = jointq_mod._build_group_plan(g_idx, cols // group_size)
    torch.manual_seed(20261217)
    weight = torch.randn(rows, cols, dtype=torch.float64, device=device)
    basis = torch.randn(cols, cols, dtype=torch.float64)
    hessian = basis @ basis.T + 0.5 * torch.eye(cols, dtype=torch.float64)
    hessian = hessian.to(device)
    codes = torch.randint(0, 16, (rows, cols), dtype=torch.int64, device=device)
    scales = torch.rand(rows, cols // group_size, dtype=torch.float64) + 0.05
    scales = scales.to(device)

    def validate(result):
        assert result[0].shape == codes.shape and result[1].shape == scales.shape

    def setup_local():
        codes_in = codes.clone()
        scales_in = scales.clone()

        def run():
            return jointq_mod._local_search(
                weight,
                hessian,
                codes_in,
                scales_in,
                plan,
                8.0,
                15,
                tolerance=1e-12,
                stall_fraction=0.1,
                active_fraction=0.1,
                re_solve_low=0.2,
                re_solve_high=0.6,
                iteration_cap=1,
                max_passes=1,
                nsamples=16,
                scale_bound=8190.0,
            )

        return run

    if device == "cuda":
        report = measure_peak_memory(
            setup=setup_local,
            validate=validate,
            baseline_matmul_shapes=[((1024, 1024), (1024, 64), torch.float64)],
            device=device,
        )
        # The returned codes and scales are the preallocated inputs.
        report.assert_within(44 * _MIB, label="JointQ local search", include_returned=False)
    else:
        peak, result = _peak(device, setup_local())
        validate(result)
        assert peak <= 60 * _MIB, f"local search scratch {peak / _MIB:.1f} MiB exceeded 60 MiB"


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_codes_from_reconstruction_matches_full_reference(device, dtype, monkeypatch):
    g_idx = torch.tensor(
        [2, 0, 2, 1, 0, 2, 1, 1, 3, 3, 0, 2, 1, 3, 0, 2, 1, 3, 2],
        dtype=torch.int32,
        device=device,
    )
    plan = _build_plan(device, 19, 4, g_idx)
    rows = 7
    reconstruction = torch.randn(rows, 19, dtype=dtype, device=device) * 0.5
    scales = torch.rand(rows, 4, dtype=dtype, device=device) + 0.05
    # A zero-scale group and the packer's FP32 tie boundary.
    scales[0, 0] = 0.0
    scales[1, 1] = 0.125 - 2.0**-29
    reconstruction[1, :] = 0.3125
    reconstruction[1, 1] = 0.3125 - 2.0**-23
    reconstruction[1, 7] = 0.3125 + 2.0**-23
    reconstruction[2, :7] = torch.tensor(
        [-0.0, 0.0, 0.5, -0.5, 2.0, -2.0, 0.25],
        dtype=dtype,
        device=device,
    )

    expected = _reference_codes(reconstruction, scales, 8.0, plan, 15)
    actual = jointq_mod._codes_from_reconstruction(reconstruction, scales, 8.0, plan, 15)
    assert torch.equal(actual, expected)

    monkeypatch.setattr(jointq_mod, "_SCRATCH_ROWS", 3, raising=False)
    tiled = jointq_mod._codes_from_reconstruction(reconstruction, scales, 8.0, plan, 15)
    assert torch.equal(tiled, expected)
    assert torch.equal(tiled, actual)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dequantize_matches_full_reference_bitwise(device, dtype, monkeypatch):
    g_idx = torch.tensor(
        [2, 0, 2, 1, 0, 2, 1, 1, 3, 3, 0, 2, 1, 3, 0, 2, 1, 3, 2],
        dtype=torch.int32,
        device=device,
    )
    plan = _build_plan(device, 19, 4, g_idx)
    codes = torch.randint(0, 16, (11, 19), dtype=torch.int64, device=device)
    codes[0, :] = 8
    codes[0, 2] = 0
    codes[1, :] = 8
    scales = torch.rand(11, 4, dtype=dtype, device=device) + 0.05
    scales[0, 0] = 0.0
    scales[0, 1] = -0.0
    scales[1, 2] = -0.0

    expected = (codes.to(dtype) - 8.0) * plan.expand(scales)
    actual = jointq_mod._dequantize(codes, scales, 8.0, plan)
    assert _bitwise_equal(actual, expected)

    monkeypatch.setattr(jointq_mod, "_SCRATCH_ROWS", 3, raising=False)
    tiled = jointq_mod._dequantize(codes, scales, 8.0, plan)
    assert _bitwise_equal(tiled, expected)


@pytest.mark.parametrize("device", _DEVICES)
def test_finalize_storage_matches_full_reference(device, monkeypatch):
    g_idx = torch.tensor(
        [2, 0, 2, 1, 0, 2, 1, 1, 3, 3, 0, 2, 1, 3, 0, 2, 1, 3, 2],
        dtype=torch.int32,
        device=device,
    )
    plan = _build_plan(device, 19, 4, g_idx)
    codes = torch.randint(0, 16, (9, 19), dtype=torch.int64, device=device)
    fallback_codes = torch.randint(0, 16, (9, 19), dtype=torch.int64, device=device)
    scales = torch.rand(9, 4, dtype=torch.float32, device=device) + 0.05
    fallback_scales = torch.rand(9, 4, dtype=torch.float32, device=device) + 0.1
    scales[0, 0] = 0.0
    scales[1, 1] = -0.5
    scales[2, 2] = float("inf")
    scales[3, 3] = 1e5
    scales[4, 0] = 10000.0
    codes[4, 1] = 15
    fallback_scales[2, 2] = 0.25
    fallback_scales[3, 3] = 0.5

    codes_copy = codes.clone()
    fallback_copy = fallback_codes.clone()
    expected_codes, expected_scales = _reference_finalize(
        codes.clone(),
        scales,
        fallback_codes.clone(),
        fallback_scales,
        plan,
        8.0,
        bound_for_fp16=True,
    )
    actual_codes, actual_scales = JointQ._finalize_storage(
        codes,
        scales,
        fallback_codes,
        fallback_scales,
        plan,
        8.0,
        bound_for_fp16=True,
    )
    assert torch.equal(actual_codes, expected_codes)
    assert _bitwise_equal(actual_scales, expected_scales)
    assert torch.equal(codes, codes_copy) and torch.equal(fallback_codes, fallback_copy)

    monkeypatch.setattr(jointq_mod, "_SCRATCH_ROWS", 2, raising=False)
    tiled_codes, tiled_scales = JointQ._finalize_storage(
        codes,
        scales,
        fallback_codes,
        fallback_scales,
        plan,
        8.0,
        bound_for_fp16=True,
    )
    assert torch.equal(tiled_codes, expected_codes)
    assert _bitwise_equal(tiled_scales, expected_scales)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_relative_weight_error_matches_full_reference(device, dtype, monkeypatch):
    generator = torch.Generator(device=device).manual_seed(41)
    weight = torch.randn((37, 19), generator=generator, dtype=dtype, device=device) * 2.0**-7
    quantized = (
        weight.float() + torch.randn((37, 19), generator=generator, dtype=torch.float32, device=device) * 2.0**-9
    ).to(dtype)
    weight_copy = weight.clone()
    quantized_copy = quantized.clone()

    weight_f = weight.float()
    peak = weight_f.abs().amax()
    zero_peak = peak == 0
    safe_peak = torch.where(zero_peak, torch.ones_like(peak), peak)
    difference = quantized.float() - weight_f
    expected = float(
        torch.where(
            zero_peak,
            torch.zeros_like(difference.sum()),
            difference.div_(safe_peak).square_().sum() / (weight_f / safe_peak).square_().sum(),
        ).item()
    )
    actual = JointQ._relative_weight_error(quantized, weight)
    assert actual == expected
    assert torch.equal(weight, weight_copy) and torch.equal(quantized, quantized_copy)

    monkeypatch.setattr(jointq_mod, "_SCRATCH_ROWS", 3, raising=False)
    tiled = JointQ._relative_weight_error(quantized, weight)
    assert tiled == expected

    zeros = torch.zeros_like(weight)
    assert JointQ._relative_weight_error(zeros, zeros) == 0.0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
        ),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["float16", "bfloat16", "float32"],
)
def test_row_objectives_tiled_cast_matches_full_cast(device, dtype):
    if "reconstruction_dtype" not in inspect.signature(jointq_mod._row_objectives).parameters:
        pytest.skip("tiled reconstruction cast is not present")
    generator = torch.Generator(device=device).manual_seed(53)
    weight = torch.randn((21, 17), generator=generator, dtype=dtype, device=device) * 0.25
    quantized = (
        weight.float() + 0.03 * torch.randn((21, 17), generator=generator, dtype=torch.float32, device=device)
    ).to(dtype)
    hessian = torch.randn((17, 17), generator=generator, dtype=torch.float32, device=device)
    hessian = hessian @ hessian.T + torch.eye(17, dtype=torch.float32, device=device)

    expected = jointq_mod._row_objectives(weight, quantized.float(), hessian)
    actual = jointq_mod._row_objectives(weight, quantized, hessian, reconstruction_dtype=torch.float32)
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
        ),
    ],
)
def test_local_search_tiling_matches_default_bitwise(device, monkeypatch):
    rows, cols, group_size = 23, 64, 16
    g_idx = torch.arange(cols, dtype=torch.int32, device=device) // group_size
    plan = jointq_mod._build_group_plan(g_idx, cols // group_size)
    torch.manual_seed(20261217)
    weight = torch.randn(rows, cols, dtype=torch.float64, device=device)
    basis = torch.randn(cols, cols, dtype=torch.float64)
    hessian = (basis @ basis.T + 0.5 * torch.eye(cols, dtype=torch.float64)).to(device)
    codes = torch.randint(0, 16, (rows, cols), dtype=torch.int64, device=device)
    scales = torch.rand(rows, cols // group_size, dtype=torch.float64, device=device) + 0.05
    kwargs = {
        "tolerance": 1e-12,
        "stall_fraction": 0.1,
        "active_fraction": 0.1,
        "re_solve_low": 0.2,
        "re_solve_high": 0.6,
        "iteration_cap": 8,
        "max_passes": 2,
        "nsamples": 16,
        "scale_bound": 8190.0,
    }
    default_codes, default_scales, default_phi, _ = jointq_mod._local_search(
        weight, hessian, codes.clone(), scales.clone(), plan, 8.0, 15, **kwargs
    )

    monkeypatch.setattr(jointq_mod, "_SCRATCH_ROWS", 3, raising=False)
    tiled_codes, tiled_scales, tiled_phi, _ = jointq_mod._local_search(
        weight, hessian, codes.clone(), scales.clone(), plan, 8.0, 15, **kwargs
    )

    assert torch.equal(tiled_codes, default_codes)
    assert _bitwise_equal(tiled_scales, default_scales)
    assert _bitwise_equal(tiled_phi, default_phi)


def _run_jointq(linear, config, batches):
    named = NamedModule(linear, "proj", "model.layers.0.proj", 0)
    task = JointQ(named, copy.deepcopy(config))
    task.quantizer.configure(perchannel=True)
    for batch in batches:
        task.add_batch(batch, None)
    return task, task.quantize(blocksize=8)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
        ),
    ],
)
def test_jointq_tiled_quantization_matches_default_bitwise(device, monkeypatch):
    in_features, out_features, group_size = 16, 8, 8
    generator = torch.Generator().manual_seed(6456)
    layer = torch.nn.Linear(in_features, out_features, bias=False, device=device)
    with torch.no_grad():
        layer.weight.copy_(torch.randn((out_features, in_features), generator=generator) * 0.2)
    batches = [torch.randn((6, in_features), generator=generator).to(device) for _ in range(5)]
    config = GPTQConfig(
        bits=4,
        group_size=group_size,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        jointq=JointQConfig(
            dtype="float32",
            regularization=0.0,
            retry_ratio=0.0,
            max_passes=2,
            max_iterations_per_group=4,
        ),
    )

    def copy_layer():
        module = torch.nn.Linear(in_features, out_features, bias=False, device=device)
        with torch.no_grad():
            module.weight.copy_(layer.weight)
        return module

    task_default, default_result = _run_jointq(copy_layer(), config, batches)
    monkeypatch.setattr(jointq_mod, "_SCRATCH_ROWS", 3, raising=False)
    task_tiled, tiled_result = _run_jointq(copy_layer(), config, batches)

    for index, (expected, actual) in enumerate(zip(default_result, tiled_result)):
        if index == 4:  # elapsed wall time
            continue
        if isinstance(expected, torch.Tensor):
            assert _bitwise_equal(actual, expected), index
        elif isinstance(expected, float):
            assert actual == expected, index
        else:
            assert actual == expected, index
    assert task_tiled.jointq_diagnostics == task_default.jointq_diagnostics
