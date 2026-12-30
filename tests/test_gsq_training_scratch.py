# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Bounded scratch regressions for staged GSQ initialization and eager relaxation."""

import gc
from functools import partial

import pytest
import torch

from gptqmodel.quantization.gsq_training import (
    GSQScalarTrainingModule,
    scalar_training_candidates,
)


def _reference_candidates(weight, scales, group_size, *, bits, std=.01, strength=6., noise):
    """Pre-chunk reference formula, kept independent of the production loop."""
    rows, columns = weight.shape
    groups = torch.arange(columns, device=weight.device) // group_size
    initial = weight / scales[:, groups]
    if bits == 2:
        levels = torch.arange(-2, 2, dtype=weight.dtype, device=weight.device)[:, None, None]
        candidates = levels.expand(4, rows, columns)
        valid = torch.ones_like(candidates, dtype=torch.bool)
        prior = -.5*(initial.unsqueeze(0)-candidates).square()
        prior = prior-prior.mean(0, keepdim=True)
    else:
        shifts = torch.arange(-2, 3, dtype=weight.dtype, device=weight.device)[:, None, None]
        candidates = initial.unsqueeze(0)+shifts
        valid = (candidates >= -(2**(bits-1))) & (candidates <= 2**(bits-1)-1)
        assert valid.any(0).all()
        prior = (-.5*shifts.square()).expand_as(candidates)
        prior = prior-(prior*valid).sum(0, keepdim=True)/valid.sum(0, keepdim=True)
    return {
        'candidates': candidates.detach(),
        'valid': valid,
        'group_index': groups,
        'logits': (std*(noise+prior*strength)).detach(),
        'scales': scales.float().detach().clone(),
        'initial': None if bits == 2 else initial.detach().clone(),
    }


@pytest.mark.parametrize('bits', [2, 3, 4])
@pytest.mark.parametrize('weight_dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('noise_dtype', [torch.float16, torch.float32])
def test_scalar_training_candidates_match_pre_chunk_formula_bitwise(bits, weight_dtype, noise_dtype):
    torch.manual_seed(41)
    rows, columns, group_size = 17, 48, 8
    weight = (torch.randn(rows, columns, dtype=weight_dtype) * .1)
    scales = (torch.rand(rows, columns // group_size, dtype=torch.float32) + .5)
    noise = torch.randn(4 if bits == 2 else 5, rows, columns, dtype=noise_dtype)

    expected = _reference_candidates(weight, scales, group_size, bits=bits, noise=noise)
    actual = scalar_training_candidates(weight, scales, group_size, bits=bits, noise=noise)

    for key in ('candidates', 'valid', 'group_index', 'logits', 'scales', 'initial'):
        left, right = expected[key], actual[key]
        if left is None:
            assert right is None
            continue
        assert left.dtype == right.dtype
        assert torch.equal(left, right), key

    converted = scalar_training_candidates(
        weight, scales, group_size, bits=bits, noise=noise, logits_dtype=torch.float32,
    )
    assert torch.equal(converted['logits'], expected['logits'].to(torch.float32))


@pytest.mark.parametrize('bits', [2, 3])
def test_eager_relaxation_matches_fp64_oracle_with_valid_mask(bits):
    torch.manual_seed(7)
    rows, columns, group_size = 8, 16, 4
    weight = torch.full((rows, columns), -3.5 if bits == 3 else 0.0, dtype=torch.float64)
    scales = torch.ones((rows, columns // group_size), dtype=torch.float64)
    noise = torch.randn(4 if bits == 2 else 5, rows, columns, dtype=torch.float64)
    module = GSQScalarTrainingModule(
        weight, scales, group_size, bits=bits, noise=noise, logits_dtype=torch.float64,
    )
    uniform = torch.rand_like(module.logits).clamp(1e-4, 1 - 1e-4)
    upstream = torch.randn(rows, columns, dtype=torch.float64)

    actual = module(uniform=uniform, temperature=.7, multiplier=125.)
    actual.backward(upstream)
    actual_logits = module.logits.grad.detach().clone()
    actual_scales = module.scales.grad.detach().clone()

    logits = module.logits.detach().clone().requires_grad_()
    scales_oracle = module.scales.detach().clone().requires_grad_()
    noise_oracle = -torch.log(-torch.log(uniform + 1e-8) + 1e-8)
    score = (logits * 125. + noise_oracle) / .7
    score = score.masked_fill(~module.valid, -torch.inf)
    probability = score.softmax(0)
    levels = torch.arange(-2, 2 if bits == 2 else 3, dtype=torch.float64)[:, None, None]
    expected = (probability * levels).sum(0)
    if module.initial is not None:
        expected = expected + module.initial
    oracle = expected * scales_oracle[:, module.group_index]
    oracle.backward(upstream)

    torch.testing.assert_close(actual, oracle, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual_logits, logits.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual_scales, scales_oracle.grad, rtol=1e-12, atol=1e-12)


def _peak_delta(function):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = function()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak, result


def _training_inputs(rows, columns, group_size, bits):
    torch.manual_seed(19)
    dense = torch.randn(rows, columns, device='cuda', dtype=torch.bfloat16) * .02
    scales = (dense.abs().view(rows, columns // group_size, group_size).amax(-1).clamp_min(1e-3) / 2.5).float()
    extended = scales.repeat_interleave(group_size, 1)
    levels = (dense.float() / extended).round().clamp(
        -(2**(bits-1)), 2**(bits-1)-1,
    )
    weight = (levels * extended).to(torch.bfloat16)
    noise = torch.randn(
        4 if bits == 2 else 5, rows, columns, device='cuda', dtype=torch.bfloat16,
    )
    return weight, scales, noise


def _build_module(weight, scales, group_size, noise):
    return GSQScalarTrainingModule(
        weight, scales, group_size, bits=3, noise=noise, logits_dtype=torch.float32,
    )


def _run_step(module, uniform, upstream):
    module.zero_grad(set_to_none=True)
    output = module(uniform=uniform, temperature=.7, multiplier=125.)
    (output * upstream).sum().backward()
    return output


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA memory probe required')
def test_scalar_training_initialization_bounds_full_candidate_planes():
    rows, columns, group_size = 4096, 4096, 64
    weight, scales, noise = _training_inputs(rows, columns, group_size, bits=3)
    peak, module = _peak_delta(
        partial(_build_module, weight, scales, group_size, noise)
    )
    # Base allocates full candidate, valid, prior and logits planes during
    # initialization (~1264 MiB at this shape); chunking caps the transient
    # planes below 1000 MiB while retaining the same persistent buffers.
    assert peak <= 1000 * 1024**2, f'peak {peak / 1024**2:.1f} MiB exceeds 1000 MiB'
    del module, weight, scales, noise
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA memory probe required')
def test_eager_scalar_relaxation_bounds_full_candidate_planes():
    rows, columns, group_size = 4096, 4096, 64
    weight, scales, noise = _training_inputs(rows, columns, group_size, bits=3)
    module = GSQScalarTrainingModule(
        weight, scales, group_size, bits=3, noise=noise, logits_dtype=torch.float32,
    )
    uniform = torch.rand_like(module.logits)
    upstream = torch.randn(rows, columns, device='cuda', dtype=torch.float32)

    peak, output = _peak_delta(partial(_run_step, module, uniform, upstream))
    # Base materializes full masked logits, Gumbel noise, scaled logits,
    # probabilities and backward categorical planes (~2065 MiB at this shape).
    # The bounded path keeps only the saved probability/expected/gradient planes
    # plus a 16 MiB candidate chunk (~878 MiB).
    assert peak <= 1200 * 1024**2, f'peak {peak / 1024**2:.1f} MiB exceeds 1200 MiB'
    del output, module, uniform, upstream, weight, scales, noise
    gc.collect()
    torch.cuda.empty_cache()
