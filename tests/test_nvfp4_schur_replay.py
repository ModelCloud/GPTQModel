# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import math
import weakref

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import NVFP4Config
from gptqmodel.quantization.gptq import SharedHessianFactorCache
from gptqmodel.quantization.nvfp4 import (
    NVFP4_BLOCK,
    NVFP4_MAX_HALF_WINDOW,
    NVFP4Task,
    _calibrated_loss_terms,
    _candidate_indices,
    _damped_inverse_factor,
    _e2m1_index,
    _e2m1_index_finite,
    _e2m1_values_finite,
    _initialize_scale_grid,
    _quantize_rtn,
    _solve_factor,
    e2m1_codes,
    e4m3_positive_values,
    encode_e4m3_codes,
    gptq_nvfp4_quantize,
    max_scale_per_block,
    nvfp4_global_scale,
    pack_e2m1_codes,
    project_e4m3_scale,
    round_e2m1,
    schur_replay_group,
)


def _spd_hessian(columns: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    samples = torch.randn(columns, 4 * columns, generator=generator)
    hessian = samples @ samples.T / samples.shape[1]
    hessian.diagonal().add_(0.05)
    return hessian


def _manual_commit(
    weight: torch.Tensor,
    u: torch.Tensor,
    scales: torch.Tensor,
    block: int = NVFP4_BLOCK,
) -> torch.Tensor:
    work = weight.clone()
    for group in range(weight.shape[1] // block):
        start = group * block
        for offset in range(block):
            column = start + offset
            q = round_e2m1(work[:, column] / scales[:, group]) * scales[:, group]
            error = (work[:, column] - q) / u[column, column]
            work[:, column:] -= error[:, None] * u[column, column:]
    return work


def _objective(quantized: torch.Tensor, weight: torch.Tensor, hessian: torch.Tensor) -> float:
    delta = quantized - weight
    return (torch.trace(delta @ hessian @ delta.T) / weight.shape[0]).item()


def _rtn_full_projection_reference(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Independent full-projection RTN oracle built from public primitives."""

    source = weight.detach().float()
    rows, columns = source.shape
    blocks = source.reshape(rows, columns // NVFP4_BLOCK, NVFP4_BLOCK)
    block_amax = blocks.abs().amax(-1)
    global_scale = nvfp4_global_scale(block_amax.amax())
    scales = project_e4m3_scale(block_amax / 6.0, global_scale)
    units = round_e2m1(blocks / scales.unsqueeze(-1))
    return {
        "weight": (units * scales.unsqueeze(-1)).reshape_as(source),
        "packed": pack_e2m1_codes(e2m1_codes(units.reshape_as(source))),
        "scale_codes": encode_e4m3_codes(scales, global_scale),
        "global_scale": global_scale,
    }


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_schur_narrow_scale_proposal_preserves_power_of_two_rescaling(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rng = torch.Generator().manual_seed(5)
    weights = (torch.randn((8, 32), generator=rng) / 8).to(device)
    samples = torch.randn((80, 32), generator=rng).to(device)
    hessian = samples.T @ samples
    factor = 2.0**126
    expected = gptq_nvfp4_quantize(weights, hessian, half_window=1)
    result = gptq_nvfp4_quantize(weights * factor, hessian, half_window=1)

    assert torch.isfinite(result.weight).all()
    assert expected.stats.changed_groups > 0
    torch.testing.assert_close(result.global_scale / factor, expected.global_scale, rtol=0, atol=0)
    torch.testing.assert_close(result.scale_codes, expected.scale_codes, rtol=0, atol=0)
    torch.testing.assert_close(result.packed, expected.packed, rtol=0, atol=0)
    torch.testing.assert_close(result.weight / factor, expected.weight, rtol=0, atol=0)


def test_e4m3_grid_is_the_126_positive_finite_values():
    grid = e4m3_positive_values()
    assert grid.numel() == 126
    assert torch.all(grid > 0)
    assert torch.all(grid[1:] > grid[:-1])
    assert torch.equal(grid.to(torch.float8_e4m3fn).to(torch.float32), grid)
    assert float(grid[-1]) == 448.0


def test_round_e2m1_midpoints_are_round_to_nearest_even():
    values = torch.tensor(
        [-0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5,
         3.0, 3.5, 4.0, 5.0, 6.0, 7.0, -0.25, -0.75, -1.25, -5.0],
        dtype=torch.float32,
    )
    expected = torch.tensor(
        [-0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0,
         3.0, 4.0, 4.0, 4.0, 6.0, 6.0, -0.0, -1.0, -1.0, -4.0],
        dtype=torch.float32,
    )
    assert torch.equal(round_e2m1(values), expected)
    assert torch.equal(round_e2m1(values).signbit(), expected.signbit())


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_round_e2m1_threshold_neighbors_and_saturation(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    midpoints = torch.tensor(
        (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), dtype=dtype, device=device
    )
    below = torch.nextafter(midpoints, torch.full_like(midpoints, float("-inf")))
    above = torch.nextafter(midpoints, torch.full_like(midpoints, float("inf")))
    # Exact midpoints round to the even E2M1 code; neighbors take the adjacent
    # level, and magnitudes beyond six saturate.
    expected_at = torch.tensor(
        (0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0), dtype=dtype, device=device
    )
    expected_below = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0), dtype=dtype, device=device
    )
    expected_above = torch.tensor(
        (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=dtype, device=device
    )
    saturation = torch.tensor(
        (-float("inf"), -7.0, -6.0, -0.0, 0.0, 6.0, 7.0, float("inf")),
        dtype=dtype,
        device=device,
    )

    values = torch.cat((midpoints, below, above, saturation))
    expected = torch.cat(
        (
            expected_at,
            expected_below,
            expected_above,
            torch.tensor(
                (-6.0, -6.0, -6.0, -0.0, 0.0, 6.0, 6.0, 6.0),
                dtype=dtype,
                device=device,
            ),
        )
    )

    for rounded in (round_e2m1(values), _e2m1_values_finite(values)):
        assert torch.equal(rounded, expected)
        assert torch.equal(rounded.signbit(), expected.signbit())


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("selector", ("rtn", "max", "schur_replay"))
def test_nvfp4_constructs_one_effective_scale_grid(device, selector):
    from gptqmodel.quantization.nvfp4 import _quantize_rtn, dequantize_nvfp4

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rng = torch.Generator().manual_seed(8891)
    rows, columns = (600, 2048) if selector == "rtn" else (32, 64)
    weight = torch.randn((rows, columns), generator=rng).bfloat16().to(device)
    weight[0].zero_()
    tokens = torch.randn((110, 64), generator=rng).to(device)
    tokens[:, 0] = 0
    hessian = tokens.T @ tokens
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        if selector == "rtn":
            result = _quantize_rtn(weight.float())
        else:
            result = gptq_nvfp4_quantize(weight, hessian, selector=selector)

    reference = dequantize_nvfp4(result.packed, result.scale_codes, result.global_scale)
    torch.testing.assert_close(result.weight, reference, rtol=0, atol=0)
    assert result.weight[0].count_nonzero() == 0
    formations = sum(
        event.count for event in profile.key_averages(group_by_input_shape=True)
        if event.key == "aten::mul" and event.input_shapes[:2] == [[126], []]
    )
    assert formations == 1
    if selector == "rtn":
        grid_searches = [
            event.input_shapes[1]
            for event in profile.events()
            if event.name == "aten::searchsorted" and event.input_shapes[0] == [126]
        ]
        assert sorted(grid_searches) == [[88, 128], [512, 128]]


def test_global_scale_and_zero_tensor():
    weight = torch.zeros(4, 32)
    global_scale = nvfp4_global_scale(weight.abs().amax())
    assert torch.isfinite(global_scale)
    assert float(global_scale) == 1.0
    result = gptq_nvfp4_quantize(weight, torch.eye(32), selector="schur_replay")
    assert torch.equal(result.weight, weight)
    assert torch.all(result.scales > 0)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_scale_grid_initialization_keeps_the_peak_on_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    block_amax = torch.tensor([[0.0, 0.25, 4.0]], device=device)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        global_scale, grid, scales, peak = _initialize_scale_grid(block_amax)

    reads = sum(
        event.count
        for event in profile.key_averages()
        if event.key == "aten::_local_scalar_dense"
    )
    assert reads == 0
    assert peak.device == block_amax.device
    torch.testing.assert_close(peak, block_amax.amax(), rtol=0, atol=0)
    torch.testing.assert_close(
        global_scale, nvfp4_global_scale(block_amax.amax()), rtol=0, atol=0
    )
    assert grid.shape == (len(e4m3_positive_values()),)
    assert scales.shape == block_amax.shape

    zero_global, _, _, zero_peak = _initialize_scale_grid(torch.zeros_like(block_amax))
    assert zero_peak.item() == 0.0
    assert zero_global.item() == 1.0


@pytest.mark.parametrize("size", (32, 48))
@pytest.mark.parametrize("entry", ("damped", "solve"))
def test_nvfp4_factorization_reads_diagonal_stats_once(size, entry):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    from gptqmodel_torch.linalg import _gpu_cholesky, _gpu_cholesky_inverse

    hessian = _spd_hessian(size, seed=size).to("cuda")
    work = (hessian + hessian.T) * 0.5
    if not (
        _gpu_cholesky.cholesky_supported(work, upper=False)
        and _gpu_cholesky.cholesky_supported(work, upper=True)
        and _gpu_cholesky_inverse.cholesky_inverse_supported(work)
    ):
        pytest.skip("native Cholesky kernels are unavailable for this device")

    fn = _damped_inverse_factor if entry == "damped" else _solve_factor
    fn(hessian, 0.01)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        fn(hessian, 0.01)
        torch.cuda.synchronize()

    reads = sum(
        event.count
        for event in profile.key_averages()
        if event.key in ("aten::_local_scalar_dense", "aten::_to_copy")
    )
    assert reads == 1


@pytest.mark.parametrize("entry", ("damped", "solve"))
def test_nvfp4_factorization_matches_explicit_torch_sequence(entry):
    hessian = _spd_hessian(48, seed=7)
    damping = 0.01
    symmetric = (hessian + hessian.T) * 0.5
    damped = symmetric.clone()
    damped.diagonal().add_(damping * symmetric.diagonal().mean())
    expected = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(damped)), upper=True
    )

    if entry == "damped":
        actual = _damped_inverse_factor(hessian, damping)
    else:
        actual, factor = _solve_factor(hessian, damping)
        assert factor == 1.0
    assert torch.equal(actual, expected)


def test_nvfp4_extreme_factorization_releases_unscaled_workspace():
    from torch.utils._python_dispatch import TorchDispatchMode

    normalized = torch.eye(48, dtype=torch.float32)
    normalized[0, 0] = 1.5
    normalized[0, 1] = normalized[1, 0] = 0.25
    scale = 2.0**127
    hessian = normalized * scale
    workspace_refs = []
    live_at_rescale = []
    wide_planes = set()

    class TrackWorkspace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                func == torch.ops.aten._to_copy.default
                and args[0] is hessian
                and kwargs.get("dtype") == torch.float64
            ):
                live_at_rescale.append(sum(ref() is not None for ref in workspace_refs))
            result = func(*args, **kwargs)
            if isinstance(result, torch.Tensor) and result.shape == hessian.shape:
                workspace_refs.append(weakref.ref(result))
                if result.dtype == torch.float64:
                    wide_planes.add(result.data_ptr())
            return result

    with TrackWorkspace():
        actual, factor = _solve_factor(hessian, 0.01)

    damped = normalized.double()
    damped.diagonal().add_(0.01 * damped.diagonal().mean())
    expected = torch.linalg.cholesky(torch.linalg.inv(damped), upper=True)
    assert factor == scale
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-7)
    assert live_at_rescale == [0]
    assert len(wide_planes) == 1
    assert torch.equal(hessian, normalized * scale)
    wide = hessian.double()
    wide_result, wide_scale = _solve_factor(wide, 0.01)
    assert wide_scale == scale
    assert torch.equal(wide, hessian.double())
    assert torch.equal(wide_result, actual)


@pytest.mark.parametrize("entry", ("damped", "solve"))
@pytest.mark.parametrize("bad", ["nan", "inf", "negative_mean"])
def test_nvfp4_factorization_rejects_invalid_diagonal(entry, bad):
    if bad == "negative_mean":
        hessian = -torch.eye(8)
    else:
        hessian = torch.eye(8)
        hessian[0, 0] = float(bad)
    fn = _damped_inverse_factor if entry == "damped" else _solve_factor
    with pytest.raises(
        ValueError, match="finite and have a positive diagonal mean"
    ):
        fn(hessian, 0.01)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nvfp4_rejects_non_finite_weight_peak(device, bad):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    weight = torch.zeros(4, 32, device=device)
    weight[0, 0] = bad
    hessian = torch.eye(32, device=device)

    with pytest.raises(ValueError, match="finite weight maximum"):
        gptq_nvfp4_quantize(weight, hessian, selector="max")
    with pytest.raises(ValueError, match="finite weight maximum"):
        gptq_nvfp4_quantize(weight, hessian, selector="schur_replay")
    with pytest.raises(ValueError, match="finite weight maximum"):
        _quantize_rtn(weight)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("shared_factor", [False, True])
def test_nvfp4_reports_non_finite_weight_when_factorization_fails(device, shared_factor):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    weight = torch.ones(4, 32, device=device)
    weight[0, 0] = float("nan")
    hessian = torch.eye(32, device=device)
    hessian[0, 1] = hessian[1, 0] = 4.0
    cache = SharedHessianFactorCache(0, "test") if shared_factor else None

    with pytest.raises(ValueError, match="finite weight maximum"):
        gptq_nvfp4_quantize(weight, hessian, _factor_cache=cache)

    weight[0, 0] = 1.0
    with pytest.raises(RuntimeError, match="Hessian inverse failed"):
        gptq_nvfp4_quantize(weight, hessian, _factor_cache=cache)


def test_commit_matches_manual_max_commit():
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(8, 32, generator=generator)
    hessian = _spd_hessian(32, seed=7)
    result = gptq_nvfp4_quantize(weight, hessian, selector="max")
    u = _damped_inverse_factor(hessian, 0.01)
    assert torch.allclose(
        result.weight, _manual_commit(weight, u, result.scales), rtol=1e-5, atol=1e-7
    )


def test_schur_commit_matches_manual_commit_and_keeps_group_guarantee():
    generator = torch.Generator().manual_seed(11)
    weight = torch.randn(16, 64, generator=generator) * 0.1
    hessian = _spd_hessian(64, seed=11)
    result = gptq_nvfp4_quantize(weight, hessian, selector="schur_replay")
    u = _damped_inverse_factor(hessian, 0.01)
    assert torch.allclose(
        result.weight, _manual_commit(weight, u, result.scales), rtol=1e-5, atol=1e-7
    )
    assert result.stats is not None
    tolerance = 1e-5 * max(1.0, abs(result.stats.old_score))
    assert result.stats.new_score <= result.stats.old_score + tolerance
    hessian = hessian.double()
    hessian.diagonal().add_(0.01 * hessian.diagonal().mean())
    delta = result.weight.double() - weight.double()
    assert result.stats.new_score == pytest.approx(
        ((delta @ hessian) * delta).sum().item(), rel=1e-6, abs=1e-8
    )


def test_group_scores_use_the_upper_factor():
    generator = torch.Generator().manual_seed(13)
    weight = torch.randn(4, NVFP4_BLOCK, generator=generator)
    u = torch.eye(NVFP4_BLOCK)
    u.diagonal(offset=1).fill_(0.5)
    scale_2 = nvfp4_global_scale(weight.abs().amax())
    old_scale = max_scale_per_block(weight, scale_2).squeeze(1)

    selected, old_score, new_score = schur_replay_group(weight, u, old_scale, scale_2)

    # Replay's column errors solve U.T @ error = weight - reconstructed.
    # The Schur objective is their squared L2 norm for each row.
    curvature = torch.linalg.inv(u.double().T @ u.double())
    assert curvature[0, 1].abs() > 0.25
    for scales, scores in ((old_scale, old_score), (selected, new_score)):
        reconstructed = _manual_commit(weight, u, scales[:, None])
        residual = (reconstructed - weight).double()
        oracle = ((residual @ curvature) * residual).sum(-1)
        torch.testing.assert_close(scores.double(), oracle, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    ("device", "seed"),
    [
        ("cpu", 9),
        pytest.param(
            "cuda", 3, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
        ),
    ],
)
def test_schur_replay_preserves_packed_codes_under_autocast(device, seed):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(13, 64, generator=generator)
    samples = torch.randn(80, 64, generator=generator)
    hessian = samples.T @ samples
    inputs = weight.to(device), hessian.to(device)

    expected = gptq_nvfp4_quantize(*inputs)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        actual = gptq_nvfp4_quantize(*inputs)

    assert torch.equal(actual.packed, expected.packed)
    assert torch.equal(actual.scale_codes, expected.scale_codes)
    assert torch.equal(actual.global_scale, expected.global_scale)
    assert torch.equal(actual.weight, expected.weight)
    assert actual.stats == expected.stats

    damped = hessian.double()
    damped.diagonal().add_(0.01 * damped.diagonal().mean())
    error = actual.weight.cpu().double() - weight.double()
    assert actual.stats is not None
    assert actual.stats.new_score == pytest.approx(
        ((error @ damped) * error).sum().item(), rel=1e-6, abs=1e-8
    )


def test_task_releases_reconstructed_weight_after_solve():
    layer = torch.nn.Linear(NVFP4_BLOCK, 4, bias=False)
    task = NVFP4Task(layer)
    task.add_batch(torch.eye(NVFP4_BLOCK))
    result, _, _ = task.quantize()
    reconstructed = weakref.ref(result.weight)
    task.free()
    del result

    assert reconstructed() is None


def test_schur_replay_does_not_regress_the_synthetic_gptq_objective():
    generator = torch.Generator().manual_seed(23)
    weight = torch.randn(32, 128, generator=generator) * 0.05
    hessian = _spd_hessian(128, seed=23)
    baseline = gptq_nvfp4_quantize(weight, hessian, selector="max")
    replay = gptq_nvfp4_quantize(weight, hessian, selector="schur_replay")
    baseline_objective = _objective(baseline.weight, weight, hessian)
    replay_objective = _objective(replay.weight, weight, hessian)
    assert replay_objective <= baseline_objective + 1e-6 * max(1.0, baseline_objective)
    assert replay.stats is not None
    assert replay.stats.new_score <= replay.stats.old_score + 1e-5 * max(
        1.0, abs(replay.stats.old_score)
    )


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("selector", ("max", "schur_replay"))
def test_high_range_finite_covariance_has_same_nvfp4_payload(device, selector):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    values = torch.linspace(-1.0, 1.0, 32).reshape(1, 32)
    layer = torch.nn.Linear(32, 1, bias=False, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        layer.weight.copy_(values)
    # One shared calibration row makes this covariance non-diagonal. Scaling
    # the tokens by a power of two preserves the exact BF16 operand ratios.
    ordinary = torch.eye(32, dtype=torch.bfloat16, device=device)
    ordinary[0, 1] = 0.25
    ordinary[2, 3] = 0.375
    scaled = ordinary * (1.5 * 2.0**63)
    h64 = scaled.double().T @ scaled.double()
    assert h64.diag().max() > torch.finfo(torch.float32).max / 2
    assert torch.isfinite(h64.float()).all()

    config = NVFP4Config(scale_selector=selector, offload=OffloadConfig(enabled=False))
    reference = NVFP4Task(layer, config)
    reference.add_batch(ordinary)
    expected, _, expected_loss = reference.quantize()
    target = NVFP4Task(layer, config)
    target.add_batch(scaled)
    result, _, loss = target.quantize()
    assert torch.equal(result.packed, expected.packed)
    assert torch.equal(result.scale_codes, expected.scale_codes)
    assert torch.equal(result.global_scale, expected.global_scale)
    assert loss == pytest.approx(expected_loss, rel=1e-6)
    if result.stats is not None:
        variance_factor = (1.5 * 2.0**63)**2
        assert result.stats.old_score / variance_factor == pytest.approx(expected.stats.old_score, rel=1e-6)
        assert result.stats.new_score / variance_factor == pytest.approx(expected.stats.new_score, rel=1e-6)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("exponent", (-50, -134))
def test_nvfp4_replay_is_invariant_to_small_covariance_units(device, exponent):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    rng = torch.Generator().manual_seed(27)
    samples = torch.randint(-8, 9, (64, 64), generator=rng).to(device=device, dtype=torch.float32)
    hessian = (samples @ samples.T) / 512
    source = torch.randn(19, 64, generator=rng).to(device)
    scaled = hessian * 2.0**exponent
    torch.testing.assert_close(scaled.double() / 2.0**exponent, hessian.double(), atol=0, rtol=0)
    expected = gptq_nvfp4_quantize(source, hessian)
    actual = gptq_nvfp4_quantize(source, scaled)
    assert torch.equal(actual.packed, expected.packed)
    assert torch.equal(actual.scale_codes, expected.scale_codes)
    assert torch.equal(actual.global_scale, expected.global_scale)
    assert actual.stats.new_score / 2.0**exponent == pytest.approx(expected.stats.new_score, rel=1e-6)
    residual = (actual.weight - source).double()
    oracle_loss = (residual @ hessian.double() * residual).sum()
    reference = (expected.weight - source).double()
    torch.testing.assert_close(oracle_loss, (reference @ hessian.double() * reference).sum(), atol=0, rtol=0)


def test_bad_shapes_and_selectors_are_rejected():
    with pytest.raises(ValueError):
        gptq_nvfp4_quantize(torch.zeros(4), torch.eye(4))
    with pytest.raises(ValueError):
        gptq_nvfp4_quantize(torch.zeros(4, 32), torch.eye(16))
    with pytest.raises(ValueError):
        gptq_nvfp4_quantize(torch.zeros(4, 30), torch.eye(30))
    with pytest.raises(ValueError):
        gptq_nvfp4_quantize(torch.zeros(4, 32), torch.eye(32), selector="unknown")


def test_quantizer_keeps_the_pinned_multigroup_payload():
    """Pin the discrete payload across the cached-table and commit rewrite."""

    generator = torch.Generator().manual_seed(101)
    weight = torch.randn(12, 64, generator=generator) * 0.03
    hessian = _spd_hessian(64, seed=101)
    result = gptq_nvfp4_quantize(weight, hessian, selector="schur_replay")

    assert result.stats is not None
    assert result.stats.changed_groups == 29
    assert result.stats.groups == 48
    assert hashlib.sha256(result.packed.numpy().tobytes()).hexdigest() == (
        "2a7e1cce77c53fb15add1e64cf51fa4e3f35811ff8d580ccc8c30c08d0a33e18"
    )
    assert hashlib.sha256(result.scale_codes.numpy().tobytes()).hexdigest() == (
        "386ababa2977565b7b4063591379637d38e0176809ccbd80b5328f8eb9b3d597"
    )


def test_schur_scores_stay_finite_for_large_finite_weights():
    """Scores must not overflow once a row's weights approach the FP32 range.

    Squaring the unnormalized residual exceeds the work dtype above roughly
    ``1e19``.  Every candidate then scores ``+inf`` and the selector silently
    keeps the incoming max scale.  A power-of-two rescale of the same layer is
    an exact transform of the objective, so the discrete payload must not
    change while the reported scores stay finite and scale with it.
    """

    generator = torch.Generator().manual_seed(101)
    weight = torch.randn(12, 64, generator=generator) * 0.03
    hessian = _spd_hessian(64, seed=101)
    base = gptq_nvfp4_quantize(weight, hessian, selector="schur_replay")
    assert base.stats is not None
    assert base.stats.changed_groups > 0

    exponent = 100
    scaled_weight = weight * math.ldexp(1.0, exponent)
    scaled = gptq_nvfp4_quantize(scaled_weight, hessian, selector="schur_replay")

    assert scaled.stats is not None
    assert math.isfinite(scaled.stats.old_score)
    assert math.isfinite(scaled.stats.new_score)
    assert scaled.stats.changed_groups == base.stats.changed_groups
    assert torch.equal(scaled.packed, base.packed)
    assert torch.equal(scaled.scale_codes, base.scale_codes)
    assert scaled.stats.old_score == pytest.approx(
        math.ldexp(base.stats.old_score, 2 * exponent), rel=1e-12
    )
    assert scaled.stats.new_score == pytest.approx(
        math.ldexp(base.stats.new_score, 2 * exponent), rel=1e-12
    )


@pytest.mark.parametrize("magnitude", [1e20, 1e25, 1e30, 1e37])
def test_schur_scores_stay_finite_at_large_weight_magnitudes(magnitude):
    generator = torch.Generator().manual_seed(5)
    weight = torch.randn(4, 64, generator=generator) * magnitude
    hessian = _spd_hessian(64, seed=5)

    result = gptq_nvfp4_quantize(weight, hessian, selector="schur_replay")

    assert result.stats is not None
    assert math.isfinite(result.stats.old_score)
    assert math.isfinite(result.stats.new_score)
    assert result.stats.new_score <= result.stats.old_score + 1e-5 * abs(
        result.stats.old_score
    )


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_rtn_fallback_skips_hessian_allocation_and_factorization(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    layer = torch.nn.Linear(32, 4, bias=False, device=device)
    values = torch.arange(128, dtype=torch.float32, device=device).reshape(4, 32)
    with torch.no_grad():
        layer.weight.copy_((values - 63.5) * 0.035)
    baseline = gptq_nvfp4_quantize(layer.weight, torch.eye(32, device=device), selector="max")
    expected_error = (baseline.weight - layer.weight).double().square().sum()
    expected_energy = layer.weight.detach().double().square().sum()

    def forbidden(*args, **kwargs):
        pytest.fail("known RTN fallback must neither materialize nor factor a Hessian")

    monkeypatch.setattr(NVFP4Task, "materialize_hessian", forbidden)
    monkeypatch.setattr("gptqmodel.quantization.nvfp4._solve_factor", forbidden)
    monkeypatch.setattr("gptqmodel.quantization.nvfp4._damped_inverse_factor", forbidden)
    config = NVFP4Config(fallback={"threshold": 1}, offload=OffloadConfig(enabled=False))
    task = NVFP4Task(layer, config)
    actual, _, loss = task.quantize()
    assert actual.stats is None
    assert torch.equal(actual.weight, baseline.weight)
    assert torch.equal(actual.packed, baseline.packed)
    assert torch.equal(actual.scale_codes, baseline.scale_codes)
    assert torch.equal(actual.global_scale, baseline.global_scale)
    assert loss == pytest.approx(float(expected_error / expected_energy), rel=1e-12)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_rtn_tiled_outputs_match_full_projection_with_unequal_tile_maxima(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    generator = torch.Generator().manual_seed(10448)
    rows, columns = 600, 4096
    values = torch.randn((rows, columns), generator=generator)
    row_scale = torch.linspace(0.25, 8.0, rows)
    values = (values * row_scale[:, None]).to(torch.bfloat16).to(device)
    values[0].zero_()
    values[0, 0] = -0.0
    values[300, 0] = 16.0

    tile_peaks = [
        values[start:start + 256].float().abs().amax().item()
        for start in range(0, rows, 256)
    ]
    assert len(tile_peaks) == 3
    assert len(set(tile_peaks)) == 3

    reference = _rtn_full_projection_reference(values)
    result = _quantize_rtn(values.float())

    assert torch.equal(result.weight, reference["weight"])
    assert torch.equal(result.packed, reference["packed"])
    assert torch.equal(result.scale_codes, reference["scale_codes"])
    assert torch.equal(result.global_scale, reference["global_scale"])


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float64))
def test_rtn_fallback_payload_and_loss_match_full_projection_with_unequal_tile_maxima(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    generator = torch.Generator().manual_seed(10449)
    rows, columns = 1100, 2048
    values = torch.randn((rows, columns), generator=generator)
    row_scale = torch.linspace(0.5, 4.0, rows)
    values = (values * row_scale[:, None]).to(device=device, dtype=dtype)
    values[600, 0] = 16.0
    layer = torch.nn.Linear(columns, rows, bias=False, dtype=dtype, device=device)
    with torch.no_grad():
        layer.weight.copy_(values)

    tile_peaks = [
        layer.weight[start:start + 512].float().abs().amax().item()
        for start in range(0, rows, 512)
    ]
    assert len(tile_peaks) == 3
    assert len(set(tile_peaks)) == 3

    reference = _rtn_full_projection_reference(layer.weight)
    task = NVFP4Task(layer, NVFP4Config(fallback={"threshold": 1}, offload=OffloadConfig(enabled=False)))
    result, _, loss = task.quantize()

    torch.testing.assert_close(layer.weight, values, rtol=0, atol=0)
    assert result.stats is None
    assert result.weight.dtype == result.global_scale.dtype == torch.float32
    assert torch.equal(result.weight, reference["weight"])
    assert torch.equal(result.packed, reference["packed"])
    assert torch.equal(result.scale_codes, reference["scale_codes"])
    assert torch.equal(result.global_scale, reference["global_scale"])
    error = (reference["weight"] - values).double().square().sum()
    energy = values.double().square().sum()
    assert loss == pytest.approx(float(error / energy), rel=1e-12, abs=1e-18)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm device required")
def test_rtn_fallback_peak_allocation_is_row_bounded():
    torch.manual_seed(17)
    rows = columns = 4096
    layer = torch.nn.Linear(columns, rows, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight[:, 0] = 0.125
    task = NVFP4Task(layer, NVFP4Config(fallback={"threshold": 1}, offload=OffloadConfig(enabled=False)))

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result, _, _ = task.quantize()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before

    assert result.stats is None
    payload = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (result.weight, result.packed, result.scale_codes, result.global_scale)
    )
    # Allow the FP32 residual, its FP64 conversion and small scale buffers.
    # Two simultaneous FP64 tiles would require 16 bytes per element.
    tile_elements = 256 * columns  # One 256-row tile at this width.
    assert peak - payload <= 14 * tile_elements


def test_finite_rounding_path_matches_the_public_rounding():
    values = torch.linspace(-8.0, 8.0, 200001)
    values = torch.cat(
        (values, torch.tensor([float("inf"), float("-inf")], dtype=values.dtype))
    )

    assert torch.equal(_e2m1_index_finite(values), _e2m1_index(values))
    assert torch.equal(_e2m1_values_finite(values), round_e2m1(values))


def test_finite_replay_path_matches_the_public_path():
    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(37, NVFP4_BLOCK, generator=generator) * 0.05
    u = torch.triu(torch.randn(NVFP4_BLOCK, NVFP4_BLOCK, generator=generator))
    u = u + torch.eye(NVFP4_BLOCK) * 2.0
    global_scale = nvfp4_global_scale(weight.abs().amax())
    old_scale = max_scale_per_block(weight, global_scale).squeeze(1)
    grid = e4m3_positive_values() * global_scale

    public = schur_replay_group(weight, u, old_scale, global_scale, grid=grid)
    finite = schur_replay_group(
        weight, u, old_scale, global_scale, grid=grid, finite=True
    )

    assert torch.equal(finite[0], public[0])
    assert torch.equal(finite[1], public[1])
    assert torch.equal(finite[2], public[2])


def _small_replay_inputs(rows: int = 4, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, NVFP4_BLOCK, generator=generator) * 0.05
    u = torch.triu(torch.randn(NVFP4_BLOCK, NVFP4_BLOCK, generator=generator))
    u = u + torch.eye(NVFP4_BLOCK) * 2.0
    global_scale = nvfp4_global_scale(weight.abs().amax())
    old_scale = max_scale_per_block(weight, global_scale).squeeze(1)
    grid = e4m3_positive_values() * global_scale
    return weight, u, old_scale, global_scale, grid


_INVALID_HALF_WINDOWS = [-1, NVFP4_MAX_HALF_WINDOW + 1, 100000, -0.5, 32.5, 4.0, True, "4", math.inf]


@pytest.mark.parametrize("half_window", _INVALID_HALF_WINDOWS)
def test_replay_rejects_invalid_half_window(half_window):
    weight, u, old_scale, global_scale, grid = _small_replay_inputs()
    with pytest.raises(ValueError, match="half_window"):
        schur_replay_group(
            weight,
            u,
            old_scale,
            global_scale,
            grid=grid,
            half_window=half_window,
        )


@pytest.mark.parametrize("half_window", _INVALID_HALF_WINDOWS)
def test_solver_rejects_invalid_half_window(half_window):
    weight, _, _, _, _ = _small_replay_inputs()
    with pytest.raises(ValueError, match="half_window"):
        gptq_nvfp4_quantize(weight, torch.eye(NVFP4_BLOCK), half_window=half_window)


@pytest.mark.parametrize("half_window", _INVALID_HALF_WINDOWS)
def test_config_rejects_invalid_half_window(half_window):
    with pytest.raises(ValueError, match="half_window"):
        NVFP4Config(half_window=half_window, offload=OffloadConfig(enabled=False))


def test_task_does_not_coerce_a_mutated_half_window():
    cfg = NVFP4Config(offload=OffloadConfig(enabled=False))
    task = NVFP4Task(torch.nn.Linear(NVFP4_BLOCK, 4, bias=False), qcfg=cfg)
    task.add_batch(torch.eye(NVFP4_BLOCK))
    cfg.half_window = 32.5

    with pytest.raises(ValueError, match="half_window"):
        task.quantize()


@pytest.mark.parametrize("half_window", [0, NVFP4_MAX_HALF_WINDOW])
def test_half_window_bounds_are_accepted(half_window):
    weight, u, old_scale, global_scale, grid = _small_replay_inputs()
    selected, old_score, new_score = schur_replay_group(
        weight,
        u,
        old_scale,
        global_scale,
        grid=grid,
        half_window=half_window,
    )
    cfg = NVFP4Config(half_window=half_window, offload=OffloadConfig(enabled=False))
    result = gptq_nvfp4_quantize(weight, torch.eye(NVFP4_BLOCK), half_window=cfg.half_window)

    assert cfg.half_window == half_window
    assert torch.isfinite(result.weight).all()
    assert torch.isfinite(selected).all()
    assert torch.all(selected > 0)
    assert torch.isfinite(old_score).all()
    assert torch.isfinite(new_score).all()


@pytest.mark.parametrize("half_window", [0, 1, 4, NVFP4_MAX_HALF_WINDOW])
def test_candidate_count_is_two_half_window_plus_two(half_window):
    weight, _, old_scale, _, grid = _small_replay_inputs()
    indices = _candidate_indices(
        old_scale.clone(), old_scale, grid, half_window
    )

    assert indices.shape == (weight.shape[0], 2 * half_window + 2)
    assert int(indices.min()) >= 0
    assert int(indices.max()) < grid.numel()


def test_max_scale_per_block_reuses_supplied_block_amax():
    generator = torch.Generator().manual_seed(17)
    weight = torch.randn(6, 4 * NVFP4_BLOCK, generator=generator)
    global_scale = nvfp4_global_scale(weight.abs().amax())
    blocks = weight.reshape(weight.shape[0], weight.shape[-1] // NVFP4_BLOCK, NVFP4_BLOCK)
    block_amax = blocks.abs().amax(-1)

    expected = max_scale_per_block(weight, global_scale)
    assert torch.equal(
        max_scale_per_block(weight, global_scale, block_amax=block_amax), expected
    )

    # A supplied reduction replaces the live scan, so bogus values must be used.
    zeros = torch.zeros_like(block_amax)
    zero_weight = torch.zeros_like(weight)
    torch.testing.assert_close(
        max_scale_per_block(weight, global_scale, block_amax=zeros),
        max_scale_per_block(zero_weight, global_scale),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak allocation counter")
def test_nvfp4_rtn_tile_scratch():
    rng = torch.Generator(device="cuda").manual_seed(1703)
    weight = torch.randn((256, 4096), device="cuda", dtype=torch.bfloat16, generator=rng)
    _quantize_rtn(weight)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = _quantize_rtn(weight)
    peak = torch.cuda.max_memory_allocated() - before
    # One full tile including the dense result, packed payload and scratch.
    assert peak <= 14 * weight.numel()
    reference = _rtn_full_projection_reference(weight)
    for name in ("weight", "packed", "scale_codes", "global_scale"):
        assert torch.equal(getattr(result, name), reference[name])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peak allocation counter")
def test_nvfp4_calibrated_loss_scratch():
    columns = 4096
    rng = torch.Generator(device="cuda").manual_seed(1903)
    weight = torch.randn((513, columns), device="cuda", dtype=torch.bfloat16, generator=rng)
    replay = torch.randn(weight.shape, device="cuda", generator=rng)
    metric = torch.eye(columns, dtype=torch.float64, device="cuda")
    _calibrated_loss_terms(weight, replay, metric)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    error, energy = _calibrated_loss_terms(weight, replay, metric)
    peak = torch.cuda.max_memory_allocated() - before
    # Two FP64 tiles plus headroom for BLAS and reduction scratch.
    assert peak <= 26 * 256 * columns
    assert error == pytest.approx((replay - weight).double().square().sum().item(), rel=1e-12)
    assert energy == pytest.approx(weight.double().square().sum().item(), rel=1e-12)


def test_nvfp4_calibrated_loss_preserves_fp64_source():
    rng = torch.Generator().manual_seed(1904)
    weight = torch.randn((16, 257), dtype=torch.float64, generator=rng).t()
    original = weight.clone()
    replay = torch.randn(weight.shape, generator=rng)
    tokens = torch.randn((32, 16), generator=rng)
    metric = tokens.T @ tokens
    error, energy = _calibrated_loss_terms(weight, replay, metric)
    assert torch.equal(weight, original)
    for actual, rows in ((error, replay - original), (energy, original)):
        expected = torch.einsum("ri,ij,rj->", rows, metric.double(), rows)
        assert actual == pytest.approx(expected.item(), rel=1e-12)


@pytest.mark.parametrize("selector", ["max", "schur_replay"])
def test_nvfp4_reuses_scale_grid_after_each_group(monkeypatch, selector):
    import gptqmodel.quantization.nvfp4 as nvfp4

    initialize = nvfp4._tiled_scale_grid
    encode = nvfp4._scale_codes_on_grid_tiled
    initial = None
    original = None

    def capture_scales(work):
        nonlocal initial, original
        result = initialize(work)
        initial = result[2]
        original = initial.clone()
        return result

    def encode_scales(scales, grid):
        assert scales is initial
        return encode(scales, grid)

    monkeypatch.setattr(nvfp4, "_tiled_scale_grid", capture_scales)
    monkeypatch.setattr(nvfp4, "_scale_codes_on_grid_tiled", encode_scales)
    weight = torch.randn(37, 64, generator=torch.Generator().manual_seed(2103))
    result = gptq_nvfp4_quantize(weight, _spd_hessian(64, seed=2103), selector=selector)
    assert torch.equal(result.scales, initial)
    changes = (initial != original).sum().item()
    if selector == "max":
        assert changes == 0
    else:
        assert changes > 0
        assert result.stats.changed_groups == changes
