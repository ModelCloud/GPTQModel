# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Bounded scratch regressions for staged GSQ initialization and eager relaxation."""

import gc
from functools import partial

import pytest
import torch

from gptqmodel.quantization import gsq_training as gsq_training_module
from gptqmodel.quantization.gsq_training import (
    GSQLion,
    GSQScalarTrainingModule,
    fit_reconstruction_stage,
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


@pytest.mark.parametrize('bits', [2, 3, 4])
@pytest.mark.parametrize('weight_dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_hard_weight_chunked_matches_full_reference_bitwise(bits, weight_dtype):
    torch.manual_seed(53)
    rows, columns, group_size = 17, 48, 8
    weight = torch.randn(rows, columns, dtype=weight_dtype) * .1
    scales = torch.rand(rows, columns // group_size, dtype=torch.float32) + .5
    noise = torch.randn(4 if bits == 2 else 5, rows, columns, dtype=weight_dtype)
    module = GSQScalarTrainingModule(
        weight, scales, group_size, bits=bits, noise=noise, logits_dtype=torch.float32,
    )
    with torch.no_grad():
        # Exercise exact argmax ties, invalid candidates, and the fallback to
        # the first valid choice while every column keeps a legal candidate.
        module.logits[:, 0, :4] = 0
        module.valid[:, 0, :4] = True
        module.valid[0, 1, :4] = False

    selected = module.logits.masked_fill(~module.valid, -torch.inf).argmax(0, keepdim=True)
    assignments = module.candidates.gather(0, selected).squeeze(0)
    expected = assignments * module.scales[:, module.group_index].to(assignments.dtype)
    actual = module.hard_weight()

    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual, expected)


def test_hard_weight_handles_empty_rows():
    weight = torch.empty((0, 8), dtype=torch.float32)
    scales = torch.empty((0, 1), dtype=torch.float32)
    noise = torch.empty((5, 0, 8), dtype=torch.float32)
    module = GSQScalarTrainingModule(
        weight, scales, 8, bits=3, noise=noise, logits_dtype=torch.float32,
    )
    result = module.hard_weight()
    assert result.shape == (0, 8) and result.dtype == torch.float32


def test_hard_weight_row_chunks_match_full_reference_bitwise(monkeypatch):
    torch.manual_seed(57)
    rows, columns, group_size = 19, 40, 8
    weight = torch.randn(rows, columns, dtype=torch.bfloat16) * .1
    scales = torch.rand(rows, columns // group_size, dtype=torch.float32) + .5
    noise = torch.randn(5, rows, columns, dtype=torch.bfloat16)
    module = GSQScalarTrainingModule(
        weight, scales, group_size, bits=3, noise=noise, logits_dtype=torch.float32,
    )
    monkeypatch.setattr(gsq_training_module, '_RELAXATION_CHUNK_BYTES', 4096)
    selected = module.logits.masked_fill(~module.valid, -torch.inf).argmax(0, keepdim=True)
    assignments = module.candidates.gather(0, selected).squeeze(0)
    expected = assignments * module.scales[:, module.group_index].to(assignments.dtype)
    assert torch.equal(module.hard_weight(), expected)


def _reference_lion(parameter, gradient, momentum, *, lr, beta1, beta2, weight_decay):
    direction = momentum.clone().mul_(beta1).add(gradient, alpha=1-beta1).sign_()
    updated = parameter.clone()
    updated.mul_(1-lr*weight_decay)
    updated.add_(direction, alpha=-lr)
    momentum = momentum.clone()
    momentum.mul_(beta2).add_(gradient, alpha=1-beta2)
    return updated, momentum


@pytest.mark.parametrize('shape', [(2, 3, 5), (1,), (), (2, 0, 4)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_lion_chunked_update_matches_reference_bitwise(shape, dtype):
    torch.manual_seed(59)
    parameter = torch.nn.Parameter(torch.randn(shape, dtype=dtype))
    gradient = torch.randn(shape, dtype=dtype)
    momentum = torch.randn(shape, dtype=dtype)
    lr, betas, weight_decay = .01, (.9, .99), .1
    expected, expected_momentum = _reference_lion(
        parameter.detach(), gradient, momentum,
        lr=lr, beta1=betas[0], beta2=betas[1], weight_decay=weight_decay,
    )
    parameter.grad = gradient.clone()
    optimizer = GSQLion([parameter], lr=lr, betas=betas, weight_decay=weight_decay)
    optimizer.state[parameter]['exp_avg'] = momentum.clone()
    optimizer.step()

    assert torch.equal(parameter.detach(), expected)
    assert torch.equal(optimizer.state[parameter]['exp_avg'], expected_momentum)


def test_lion_noncontiguous_parameter_matches_reference_bitwise():
    torch.manual_seed(61)
    base = torch.randn(7, 9)
    parameter = torch.nn.Parameter(base.t().contiguous().t())
    assert not parameter.is_contiguous()
    gradient = torch.randn(9, 7).t()
    assert not gradient.is_contiguous()
    momentum = torch.randn(7, 9)
    lr, betas, weight_decay = .01, (.9, .99), .1
    expected, expected_momentum = _reference_lion(
        parameter.detach(), gradient, momentum,
        lr=lr, beta1=betas[0], beta2=betas[1], weight_decay=weight_decay,
    )
    parameter.grad = gradient
    optimizer = GSQLion([parameter], lr=lr, betas=betas, weight_decay=weight_decay)
    optimizer.state[parameter]['exp_avg'] = momentum.clone()
    optimizer.step()

    assert torch.equal(parameter.detach(), expected)
    assert torch.equal(optimizer.state[parameter]['exp_avg'], expected_momentum)


def test_lion_chunked_parameter_matches_reference_bitwise():
    torch.manual_seed(67)
    parameter = torch.nn.Parameter(torch.randn(4 * 1024 * 1024 + 17))
    gradient = torch.randn_like(parameter)
    momentum = torch.randn_like(parameter)
    lr, betas, weight_decay = .01, (.9, .99), .1
    expected, expected_momentum = _reference_lion(
        parameter.detach(), gradient, momentum,
        lr=lr, beta1=betas[0], beta2=betas[1], weight_decay=weight_decay,
    )
    parameter.grad = gradient
    optimizer = GSQLion([parameter], lr=lr, betas=betas, weight_decay=weight_decay)
    optimizer.state[parameter]['exp_avg'] = momentum.clone()
    optimizer.step()

    assert torch.equal(parameter.detach(), expected)
    assert torch.equal(optimizer.state[parameter]['exp_avg'], expected_momentum)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA memory probe required')
def test_lion_step_bounds_full_direction_plane():
    rows, columns = 4096, 4096
    parameter = torch.nn.Parameter(torch.randn(rows, columns, device='cuda'))
    gradient = torch.randn(rows, columns, device='cuda')
    momentum = torch.randn(rows, columns, device='cuda')
    parameter.grad = gradient
    optimizer = GSQLion([parameter], lr=.01, betas=(.9, .99), weight_decay=.1)
    optimizer.state[parameter]['exp_avg'] = momentum

    peak, _ = _peak_delta(optimizer.step)
    # Base materializes the cloned momentum and the out-of-place add result
    # at full shape (128 MiB at 4096 x 4096 FP32); bounded chunks stay below
    # 80 MiB including allocator rounding.
    assert peak <= 80 * 1024**2, f'peak {peak / 1024**2:.1f} MiB exceeds 80 MiB'
    del parameter, gradient, momentum, optimizer
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA memory probe required')
def test_hard_weight_bounds_full_masked_logit_plane():
    rows, columns, group_size = 4096, 4096, 64
    weight, scales, noise = _training_inputs(rows, columns, group_size, bits=3)
    module = GSQScalarTrainingModule(
        weight, scales, group_size, bits=3, noise=noise, logits_dtype=torch.float32,
    )
    peak, result = _peak_delta(module.hard_weight)
    # Base masked the full FP32 logits plane (320 MiB) and then materialized
    # full assignments and scales (64 MiB each). The chunked path returns only
    # the required FP32 weight plane plus one bounded chunk.
    assert peak <= 160 * 1024**2, f'peak {peak / 1024**2:.1f} MiB exceeds 160 MiB'
    del result, module, weight, scales, noise
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA memory probe required')
def test_restore_best_reuses_parameter_snapshot_buffer():
    torch.manual_seed(0)
    rows, columns, group_size = 4, 8, 4
    dense = torch.randn(rows, columns, device='cuda')
    scales = dense.abs().view(rows, columns // group_size, group_size).amax(-1) / 2 + .1
    extended = scales.repeat_interleave(group_size, 1)
    weight = (dense / extended).round() * extended
    noise = torch.randn(4, rows, columns, device='cuda')
    module = GSQScalarTrainingModule(
        weight, scales, group_size, bits=2, noise=noise, logits_dtype=torch.float32,
    )
    module.storage = torch.nn.Parameter(torch.zeros(4096, 4096, device='cuda'))
    train_target = torch.full((rows, columns), 1.0, device='cuda')
    validation_target = torch.zeros((rows, columns), device='cuda')

    def objective(batch, weights):
        return (weights['weight'] - batch).square().mean()

    peak, result = _peak_delta(partial(
        fit_reconstruction_stage, {'weight': module},
        [[(train_target, rows * columns)]], objective, epochs=2,
        validation_batches=[[(validation_target, rows * columns)]],
        restore_best=True, assignment_lr=5e-2, scale_lr=5e-2, export_weights=False,
    ))
    # The held-out loss improves on epoch 0, so the best snapshot is refreshed.
    # Base clones a second full 64 MiB snapshot while the first is still live;
    # the refresh copies into the existing buffer.
    assert result['best_validation_epoch'] == 0
    assert peak <= 96 * 1024**2, f'peak {peak / 1024**2:.1f} MiB exceeds 96 MiB'
    del module, train_target, validation_target, result
    gc.collect()
    torch.cuda.empty_cache()
