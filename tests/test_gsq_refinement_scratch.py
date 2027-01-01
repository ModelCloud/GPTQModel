# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch regressions for GSQ local-refinement candidate banks."""

import gc
from functools import partial

import pytest
import torch

from gptqmodel.quantization import GSQConfig
from gptqmodel.quantization import gsq_qqq as gsq_qqq_module
from gptqmodel.quantization import gsq_scalar as gsq_scalar_module
from gptqmodel.quantization.gsq_qqq import qqq_candidate_values, refine_qqq_codes
from gptqmodel.quantization.gsq_scalar import (
    _finite_code_bounds,
    _hard_scale_table,
    _metric_factor,
    _score_hard_export,
    affine_codes,
    refine_affine_scalar,
)


def _reference_candidate_values(codes, scales, *, group_size, in_features, channel_scales=None):
    """Pre-change QQQ decode formula, kept independent of the work-plane path."""
    if group_size == -1:
        group_size = in_features
    indices = torch.arange(in_features, device=codes.device) // group_size
    extra_axis = codes.ndim == 3
    values = codes.float()
    if group_size == in_features:
        channel = scales.float() / 16
        signed = torch.where(values >= 8, values - 16, values)
        multiplier = channel.unsqueeze(-1) if extra_axis else channel
        return signed * 16 * multiplier
    channel = channel_scales.reshape(-1, 1).float()
    ratio = (scales / channel).half().float()
    ratio = ratio[:, indices]
    if extra_axis:
        ratio = ratio.unsqueeze(-1)
        channel = channel.unsqueeze(-1)
    return ((values - 8) * ratio).round().clamp(-128, 127) * channel


def _fp64_candidate_values(codes, scales, *, group_size, in_features, channel_scales=None):
    """FP64 oracle that reproduces the specified FP32 channel and FP16 ratio."""
    if group_size == -1:
        group_size = in_features
    indices = torch.arange(in_features, device=codes.device) // group_size
    extra_axis = codes.ndim == 3
    values = codes.double()
    if group_size == in_features:
        channel = (scales.float() / 16).double()
        signed = torch.where(values >= 8, values - 16, values)
        multiplier = channel.unsqueeze(-1) if extra_axis else channel
        return (signed * 16 * multiplier).to(torch.float32)
    channel = channel_scales.reshape(-1, 1).float().double()
    ratio = (scales.float() / channel.float()).half().double()
    ratio = ratio[:, indices]
    if extra_axis:
        ratio = ratio.unsqueeze(-1)
        channel = channel.unsqueeze(-1)
    result = ((values - 8) * ratio).round().clamp(-128, 127) * channel
    return result.to(torch.float32)


@pytest.mark.parametrize("group_size,in_features", [(-1, 12), (4, 12), (12, 12)])
@pytest.mark.parametrize("extra_axis", [False, True])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.int64,
                                   torch.float16, torch.float32, torch.float64])
def test_qqq_candidate_values_matches_pre_change_and_fp64_oracles(group_size, in_features,
                                                                   extra_axis, dtype):
    torch.manual_seed(19)
    rows = 5
    shape = (rows, in_features, 4) if extra_axis else (rows, in_features)
    # Exercise both nibble boundaries (7/8) and the clamp endpoints.
    codes = torch.randint(0, 16, shape, dtype=torch.int64)
    codes[..., 0] = 0
    codes[..., 1] = 7
    codes[..., 2] = 8
    codes[..., 3] = 15
    codes = codes.to(dtype)
    groups = in_features // (in_features if group_size == -1 else group_size)
    scales = torch.rand(rows, groups, dtype=torch.float32) + 0.5
    channel_scales = None if group_size == -1 else torch.rand(rows, dtype=torch.float32) + 0.5

    actual = qqq_candidate_values(
        codes, scales, group_size=group_size, in_features=in_features,
        channel_scales=channel_scales,
    )
    expected = _reference_candidate_values(
        codes, scales, group_size=group_size, in_features=in_features,
        channel_scales=channel_scales,
    )
    oracle = _fp64_candidate_values(
        codes, scales, group_size=group_size, in_features=in_features,
        channel_scales=channel_scales,
    )
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
    assert torch.equal(actual, oracle)


def _reference_refine_qqq_codes(codes, scales, *, target, group_size, hessian, cross_moment,
                                channel_scales, config, factor):
    """Pre-change single-chunk QQQ refinement loop over the reference decode."""
    from gptqmodel.quantization.gsq_scalar import asymmetric_error_term

    width = codes.shape[1]
    baseline = codes.detach().clone()
    teacher = target.detach().float().clone()
    fixed_scales = scales.detach().clone()
    fixed_channel = None if channel_scales is None else channel_scales.detach().clone()

    def decode(candidate):
        return _reference_candidate_values(
            candidate, fixed_scales, group_size=group_size, in_features=width,
            channel_scales=fixed_channel,
        )

    base_weight = decode(baseline)
    cross = cross_moment.detach().float()
    correction = teacher @ cross
    asymmetric_error_term(torch.zeros_like(teacher), teacher, cross)
    energy = (teacher @ factor).square().sum()
    denominator = torch.where(energy > torch.finfo(torch.float32).eps, energy, torch.ones_like(energy))

    def loss(weight):
        error = weight - teacher
        return ((error @ factor).square().sum() - 2 * (error * correction).sum()) / denominator

    count = min(config.candidates, 16)
    channelwise = group_size in (-1, width)
    logical = baseline.float()
    if channelwise:
        logical = torch.where(logical >= 8, logical - 16, logical)
    lo, hi = (-8, 7) if channelwise else (0, 15)
    if count == 16:
        candidate_logical = torch.arange(lo, hi + 1, device=codes.device).float().expand(*codes.shape, 16)
        valid = torch.ones_like(candidate_logical, dtype=torch.bool)
    else:
        offsets = [0] + [(-1) ** i * ((i + 1) // 2) for i in range(1, count)]
        candidate_logical = logical.unsqueeze(-1) + torch.tensor(offsets, device=codes.device)
        valid = (candidate_logical >= lo) & (candidate_logical <= hi)
        candidate_logical = candidate_logical.clamp(lo, hi)
    candidates = candidate_logical.remainder(16).long()
    values = decode(candidates).detach()
    logits = (-0.5 * (candidate_logical - logical.unsqueeze(-1)).square()).requires_grad_()
    optimizer = torch.optim.Adam([logits], lr=config.learning_rate)
    rng = torch.Generator(device=codes.device).manual_seed(config.seed)
    before = float(loss(base_weight))
    best, selected_codes, history = before, baseline, [before]
    for step in range(config.steps):
        tau = config.temperature_start * (config.temperature_end / config.temperature_start) ** (
            step / max(config.steps - 1, 1))
        uniform = torch.rand(logits.shape, device=codes.device, generator=rng).clamp(1e-6, 1 - 1e-6)
        noise = -(-uniform.log()).log()
        probabilities = ((logits.masked_fill(~valid, -torch.inf) + noise) / tau).softmax(-1)
        objective = loss((probabilities * values).sum(-1))
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        with torch.no_grad():
            selected = logits.masked_fill(~valid, -torch.inf).argmax(-1, keepdim=True)
            hard = candidates.gather(-1, selected).squeeze(-1)
            score = float(loss(decode(hard)))
            history.append(score)
            if score < best:
                best, selected_codes = score, hard.clone().to(codes.dtype)
    return selected_codes, before, best, history


@pytest.mark.parametrize("group_size,candidates", [(8, 16), (8, 5), (-1, 16), (-1, 7)])
def test_refine_qqq_codes_matches_pre_change_reference(group_size, candidates):
    torch.manual_seed(23)
    rows, width = 4, 8
    codes = torch.randint(0, 16, (rows, width), dtype=torch.int64)
    groups = width // (width if group_size == -1 else group_size)
    scales = torch.rand(rows, groups, dtype=torch.float32) + 0.5
    channel = torch.rand(rows, dtype=torch.float32) + 0.5
    target = torch.randn(rows, width, dtype=torch.float32) * 0.1
    hessian = torch.randn(width, width, dtype=torch.float32)
    hessian = hessian @ hessian.T + torch.eye(width)
    cross = torch.randn(width, width, dtype=torch.float32) * 0.05
    config = GSQConfig(enabled=True, steps=3, candidates=candidates, max_candidate_bytes=4096, seed=7)
    factor = _metric_factor(hessian.detach().float())

    actual = refine_qqq_codes(
        codes, scales, target=target, group_size=group_size, hessian=hessian,
        cross_moment=cross, channel_scales=None if group_size == -1 else channel,
        config=config, _factor=factor,
    )
    expected = _reference_refine_qqq_codes(
        codes, scales, target=target, group_size=group_size, hessian=hessian,
        cross_moment=cross, channel_scales=None if group_size == -1 else channel,
        config=config, factor=factor,
    )
    assert torch.equal(actual[0], expected[0])
    assert actual[1] == expected[1] and actual[2] == expected[2]
    assert actual[3] == expected[3]


def _reference_refine_affine_scalar(weight, scales, zeros, g_idx, *, target, bits, config, factor):
    """Pre-change single-chunk affine refinement loop using shared scorers."""
    rows, columns = weight.shape
    teacher = target.detach().float().clone()
    base_scales = scales.detach().float().clone()
    zero = zeros.detach().float().clone()
    baseline = weight.detach().clone()
    groups = g_idx.detach().long().clone()

    def project(matrix):
        return matrix @ factor

    teacher_output = project(teacher)
    energy = teacher_output.square().sum()
    denominator = torch.where(
        energy > torch.finfo(torch.float32).eps, energy, torch.ones_like(energy),
    )

    def loss(matrix):
        return project(matrix - teacher).square().sum() / denominator

    def row_loss(matrix):
        return project(matrix - teacher).square().sum(dim=1) / denominator

    base_export = _score_hard_export(
        base_scales, zero, groups, weight=baseline, bits=bits, packing="gptq",
        weight_dtype=weight.dtype, scale_dtype=torch.float16,
        scales_dtype=scales.dtype, row_loss=row_loss,
    )
    base_codes = affine_codes(
        baseline, base_export.scales, zero, groups, bits, packing="gptq", scale_dtype=torch.float16,
    ).float()
    count = min(2 ** bits, config.candidates)
    if count == 2 ** bits:
        codes = torch.arange(count, device=weight.device).float().expand(rows, columns, count)
        valid = torch.ones((rows, columns, count), device=weight.device, dtype=torch.bool)
    else:
        offsets = torch.tensor(
            [0] + [(-1) ** i * ((i + 1) // 2) for i in range(1, count)], device=weight.device,
        )
        codes = base_codes.unsqueeze(-1) + offsets
        valid = (codes >= 0) & (codes < 2 ** bits)
        codes = codes.clamp(0, 2 ** bits - 1)
    logits = (-0.5 * (codes - base_codes.unsqueeze(-1)).square()).requires_grad_()
    scale_delta = torch.zeros_like(base_scales, requires_grad=False)
    optimizer = torch.optim.Adam([logits], lr=config.learning_rate)
    rng = torch.Generator(device=weight.device).manual_seed(config.seed)
    before = float(base_export.objective.sum())
    best, best_weight, best_scales, history = before, baseline, base_export.scales, [before]
    for step in range(config.steps):
        tau = config.temperature_start * (config.temperature_end / config.temperature_start) ** (
            step / max(config.steps - 1, 1))
        uniform = torch.rand(logits.shape, device=weight.device, generator=rng).clamp_(1e-6, 1 - 1e-6)
        noise = -(-uniform.log()).log()
        probabilities = ((logits.masked_fill(~valid, -torch.inf) + noise) / tau).softmax(-1)
        current_scales = base_scales * scale_delta.exp()
        soft_codes = (probabilities * codes).sum(-1)
        objective = loss(current_scales[:, groups] * (soft_codes - zero[:, groups]))
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        with torch.no_grad():
            raw_scales = base_scales * scale_delta.exp()
            _, hard_stored = _hard_scale_table(
                raw_scales, scales_dtype=scales.dtype, scale_dtype=torch.float16, packing="gptq",
            )
            code_lo, code_hi = _finite_code_bounds(
                hard_stored.float(), zero, 2 ** bits - 1, False, torch.finfo(weight.dtype).max,
            )
            code_lo = code_lo[:, groups].unsqueeze(-1)
            code_hi = code_hi[:, groups].unsqueeze(-1)
            step_valid = valid & (codes >= code_lo) & (codes <= code_hi)
            selected = logits.masked_fill(~step_valid, -torch.inf).argmax(-1, keepdim=True)
            hard_codes = codes.gather(-1, selected).squeeze(-1)
            hard_codes = hard_codes.clamp(code_lo.squeeze(-1), code_hi.squeeze(-1))
            candidate = _score_hard_export(
                raw_scales, zero, groups, codes=hard_codes, bits=bits, packing="gptq",
                weight_dtype=weight.dtype, scale_dtype=torch.float16,
                scales_dtype=scales.dtype, row_loss=row_loss,
            )
            if not bool(torch.isfinite(candidate.objective).all()):
                history.append(best)
                continue
            score = float(candidate.objective.sum())
            history.append(score)
            if score < best:
                best, best_weight, best_scales = score, candidate.weight, candidate.scales
    return best_weight.detach().to(weight.dtype), best_scales.detach().to(scales.dtype), before, best, history


@pytest.mark.parametrize("bits,candidates", [(4, 16), (4, 5), (2, 16)])
def test_refine_affine_scalar_matches_pre_change_reference(bits, candidates):
    torch.manual_seed(31)
    rows, width = 4, 8
    weight = torch.randn(rows, width, dtype=torch.float16) * 0.1
    scales = torch.rand(rows, width // 4, dtype=torch.float32) + 0.5
    zeros = torch.randint(0, 2 ** bits, (rows, width // 4), dtype=torch.float32)
    g_idx = torch.arange(width, dtype=torch.int32) // 4
    target = torch.randn(rows, width, dtype=torch.float32)
    hessian = torch.randn(width, width, dtype=torch.float32)
    hessian = hessian @ hessian.T + torch.eye(width)
    config = GSQConfig(enabled=True, steps=3, candidates=candidates, max_candidate_bytes=4096, seed=7)
    factor = _metric_factor(hessian.detach().float())

    actual = refine_affine_scalar(
        weight, scales, zeros, g_idx, target=target, bits=bits, config=config,
        hessian=hessian, packing="gptq", scale_dtype=torch.float16,
        _metric=(factor, None),
    )
    expected = _reference_refine_affine_scalar(
        weight, scales, zeros, g_idx, target=target, bits=bits, config=config, factor=factor,
    )
    assert torch.equal(actual.weight, expected[0])
    assert torch.equal(actual.scales, expected[1])
    assert actual.before == expected[2] and actual.after == expected[3]
    assert actual.history == expected[4]


@pytest.mark.parametrize("group_size,candidates", [(8, 16), (8, 5), (-1, 16), (-1, 7)])
def test_refine_qqq_codes_chunked_steps_match_pre_change_reference(
    group_size, candidates, monkeypatch,
):
    torch.manual_seed(29)
    rows, width = 4, 8
    codes = torch.randint(0, 16, (rows, width), dtype=torch.int64)
    groups = width // (width if group_size == -1 else group_size)
    scales = torch.rand(rows, groups, dtype=torch.float32) + 0.5
    channel = torch.rand(rows, dtype=torch.float32) + 0.5
    target = torch.randn(rows, width, dtype=torch.float32) * 0.1
    hessian = torch.randn(width, width, dtype=torch.float32)
    hessian = hessian @ hessian.T + torch.eye(width)
    cross = torch.randn(width, width, dtype=torch.float32) * 0.05
    config = GSQConfig(enabled=True, steps=3, candidates=candidates, max_candidate_bytes=4096, seed=7)
    factor = _metric_factor(hessian.detach().float())
    # Force the row-step path: two rows per step rather than the full plane.
    monkeypatch.setattr(gsq_qqq_module, "_CANDIDATE_STEP_BUDGET_BYTES", width * 16 * 4 * 2)

    actual = refine_qqq_codes(
        codes, scales, target=target, group_size=group_size, hessian=hessian,
        cross_moment=cross, channel_scales=None if group_size == -1 else channel,
        config=config, _factor=factor,
    )
    expected = _reference_refine_qqq_codes(
        codes, scales, target=target, group_size=group_size, hessian=hessian,
        cross_moment=cross, channel_scales=None if group_size == -1 else channel,
        config=config, factor=factor,
    )
    assert torch.equal(actual[0], expected[0])
    assert actual[1] == expected[1] and actual[2] == expected[2]
    assert actual[3] == expected[3]


@pytest.mark.parametrize("bits,candidates", [(4, 16), (4, 5), (2, 16), (2, 5)])
def test_refine_affine_scalar_chunked_steps_match_pre_change_reference(
    bits, candidates, monkeypatch,
):
    torch.manual_seed(31)
    rows, width = 4, 8
    weight = torch.randn(rows, width, dtype=torch.float32) * 0.1
    target = torch.randn(rows, width, dtype=torch.float32) * 0.1
    scales = torch.rand(rows, 1, dtype=torch.float32) + 0.5
    zeros = torch.full_like(scales, 2 ** (bits - 1))
    groups = torch.zeros(width, dtype=torch.int64)
    config = GSQConfig(enabled=True, steps=3, candidates=candidates, max_candidate_bytes=4096, seed=7)
    hessian = torch.randn(width, width, dtype=torch.float32)
    hessian = hessian @ hessian.T + torch.eye(width)
    factor = _metric_factor(hessian.detach().float())
    # Force the row-step path: two rows per step rather than the full plane.
    monkeypatch.setattr(gsq_scalar_module, "_CANDIDATE_STEP_BUDGET_BYTES", width * candidates * 4 * 2)

    actual = refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=bits, config=config,
        hessian=hessian, packing="gptq", scale_dtype=torch.float16,
        _metric=(factor, None),
    )
    expected = _reference_refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=bits, config=config,
        factor=factor,
    )
    assert torch.equal(actual.weight, expected[0])
    assert torch.equal(actual.scales, expected[1])
    assert actual.before == expected[2] and actual.after == expected[3]
    assert actual.history == expected[4]


def _peak_delta(function):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = function()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
def test_qqq_candidate_decode_bounds_transient_planes():
    torch.manual_seed(0)
    rows, width = 256, 4096
    candidates = torch.randint(0, 16, (rows, width, 16), device="cuda", dtype=torch.int64)
    scales = torch.rand(rows, width // 64, device="cuda", dtype=torch.float32) + 0.5
    channel = torch.ones(rows, device="cuda")

    grouped_peak, _ = _peak_delta(partial(
        qqq_candidate_values, candidates, scales, group_size=64, in_features=width,
        channel_scales=channel,
    ))
    # Base materializes the shifted, multiplied and rounded candidate planes
    # beside each other (~196 MiB); one work plane stays below 160 MiB.
    assert grouped_peak <= 160 * 1024 ** 2, f"peak {grouped_peak / 1024 ** 2:.1f} MiB exceeds 160 MiB"

    channelwise_peak, _ = _peak_delta(partial(
        qqq_candidate_values, candidates, scales[:, :1], group_size=-1, in_features=width,
    ))
    # Base allocates values, values-16 and where-result planes (~256 MiB);
    # the in-place signed map keeps one work plane.
    assert channelwise_peak <= 100 * 1024 ** 2, (
        f"peak {channelwise_peak / 1024 ** 2:.1f} MiB exceeds 100 MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
def test_qqq_refinement_bounds_candidate_scratch():
    torch.manual_seed(0)
    rows, width = 256, 4096
    codes = torch.randint(0, 16, (rows, width), device="cuda", dtype=torch.int64)
    scales = torch.rand(rows, width // 64, device="cuda", dtype=torch.float32) + 0.5
    channel = torch.ones(rows, device="cuda")
    target = torch.randn(rows, width, device="cuda", dtype=torch.float32) * 0.1
    factor = torch.eye(width, device="cuda", dtype=torch.float32)
    cross = torch.zeros(width, width, device="cuda", dtype=torch.float32)
    config = GSQConfig(enabled=True, steps=2, candidates=16, max_candidate_bytes=64 * 1024 ** 2)

    peak, _ = _peak_delta(partial(
        refine_qqq_codes, codes, scales, target=target, group_size=64, hessian=factor,
        cross_moment=cross, channel_scales=channel, config=config, _factor=factor,
    ))
    # Base materializes an int64 candidate bank (~134 MiB) plus several FP32
    # candidate planes (~840 MiB total); the bounded path stays below 700 MiB.
    assert peak <= 700 * 1024 ** 2, f"peak {peak / 1024 ** 2:.1f} MiB exceeds 700 MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
def test_affine_refinement_bounds_candidate_scratch():
    torch.manual_seed(0)
    rows, width = 256, 4096
    weight = torch.randn(rows, width, device="cuda", dtype=torch.float32) * 0.1
    scales = torch.rand(rows, width // 64, device="cuda", dtype=torch.float32) + 0.5
    zeros = torch.full_like(scales, 8)
    groups = torch.arange(width, device="cuda", dtype=torch.int64) // 64
    target = torch.randn(rows, width, device="cuda", dtype=torch.float32) * 0.1
    factor = torch.eye(width, device="cuda", dtype=torch.float32)
    cross = torch.zeros(width, width, device="cuda", dtype=torch.float32)
    config = GSQConfig(enabled=True, steps=2, candidates=16, max_candidate_bytes=64 * 1024 ** 2)

    peak, _ = _peak_delta(partial(
        refine_affine_scalar, weight, scales, zeros, groups, target=target, bits=4,
        config=config, hessian=factor, cross_moment=cross, _metric=(factor, None),
    ))
    # Base materializes the all-true mask and several candidate planes beside
    # each other (~740 MiB); the bounded path stays below 700 MiB.
    assert peak <= 700 * 1024 ** 2, f"peak {peak / 1024 ** 2:.1f} MiB exceeds 700 MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
def test_qqq_refinement_bounds_chunked_output_and_step_scratch():
    torch.manual_seed(0)
    rows, width = 2048, 2048
    codes = torch.randint(0, 16, (rows, width), device="cuda", dtype=torch.int64)
    scales = torch.rand(rows, width // 64, device="cuda", dtype=torch.float32) + 0.5
    channel = torch.rand(rows, device="cuda", dtype=torch.float32) + 0.5
    target = torch.randn(rows, width, device="cuda", dtype=torch.float32) * 0.1
    factor = torch.eye(width, device="cuda", dtype=torch.float32)
    cross = torch.zeros(width, width, device="cuda", dtype=torch.float32)
    config = GSQConfig(
        enabled=True, steps=1, candidates=16, max_candidate_bytes=64 * 1024 ** 2, seed=7,
    )

    peak, actual = _peak_delta(partial(
        refine_qqq_codes, codes, scales, target=target, group_size=64, hessian=factor,
        cross_moment=cross, channel_scales=channel, config=config, _factor=factor,
    ))
    # Base materializes the full step product and retains the chunk outputs
    # until torch.cat (~496 MiB); bounded steps stay below 480 MiB.
    assert peak <= 480 * 1024 ** 2, f"peak {peak / 1024 ** 2:.1f} MiB exceeds 480 MiB"

    single = GSQConfig(
        enabled=True, steps=1, candidates=16, max_candidate_bytes=512 * 1024 ** 2, seed=7,
    )
    expected = refine_qqq_codes(
        codes, scales, target=target, group_size=64, hessian=factor,
        cross_moment=cross, channel_scales=channel, config=single, _factor=factor,
    )
    assert torch.equal(actual[0], expected[0])
    torch.testing.assert_close(torch.tensor(actual[1]), torch.tensor(expected[1]),
                               rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(torch.tensor(actual[2]), torch.tensor(expected[2]),
                               rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(torch.tensor(actual[3]), torch.tensor(expected[3]),
                               rtol=1e-6, atol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
def test_affine_refinement_bounds_chunked_output_and_step_scratch():
    torch.manual_seed(0)
    rows, width = 2048, 4096
    weight = (torch.randn(rows, width, device="cuda") * 0.1).to(torch.float16)
    target = (torch.randn(rows, width, device="cuda") * 0.1).to(torch.float16)
    scales = torch.rand(rows, width // 64, device="cuda", dtype=torch.float32) + 0.5
    zeros = torch.full_like(scales, 8)
    groups = (torch.arange(width, device="cuda") // 64).to(torch.int32)
    factor = torch.eye(width, device="cuda", dtype=torch.float32)
    config = GSQConfig(
        enabled=True, steps=1, candidates=4, max_candidate_bytes=64 * 1024 ** 2, seed=7,
    )

    peak, actual = _peak_delta(partial(
        refine_affine_scalar, weight, scales, zeros, groups, target=target, bits=4,
        config=config, hessian=factor, packing="gptq", scale_dtype=torch.float16,
        _metric=(factor, None),
    ))
    # Base materializes the full candidate product/mask planes and retains the
    # chunk outputs until torch.cat (~675 MiB); bounded steps stay below 550 MiB.
    assert peak <= 550 * 1024 ** 2, f"peak {peak / 1024 ** 2:.1f} MiB exceeds 550 MiB"

    single = GSQConfig(
        enabled=True, steps=1, candidates=4, max_candidate_bytes=256 * 1024 ** 2, seed=7,
    )
    expected = refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=4, config=single,
        hessian=factor, packing="gptq", scale_dtype=torch.float16,
        _metric=(factor, None),
    )
    assert torch.equal(actual.weight, expected.weight)
    assert torch.equal(actual.scales, expected.scales)
    torch.testing.assert_close(torch.tensor(actual.before), torch.tensor(expected.before),
                               rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(torch.tensor(actual.after), torch.tensor(expected.after),
                               rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(torch.tensor(actual.history), torch.tensor(expected.history),
                               rtol=1e-6, atol=1e-8)
