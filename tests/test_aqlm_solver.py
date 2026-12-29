# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AQLM clean-room solver: objective, determinism and edge cases."""

import math

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization.aqlm import AQLM
from gptqmodel.quantization.aqlm_codec import decode_aqlm_weight
from gptqmodel.quantization.config import AQLMConfig
from gptqmodel_torch.conv1d import Conv1D


def _config(**overrides):
    kwargs = {
        "num_codebooks": 1,
        "nbits_per_codebook": 8,
        "in_group_size": 8,
        "epochs": 0,
        "steps_per_epoch": 0,
        "kmeans_iters": 2,
        "kmeans_sample_limit": 256,
        "kmeans_seed": 11,
        "beam_size": 1,
    }
    kwargs.update(overrides)
    return AQLMConfig(**kwargs)


def _task(weight, config):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight)
    task = AQLM(layer, config)
    # Direct tests supply the Hessian explicitly; keep the default low-sample
    # fallback from replacing it.
    task.fallback = None
    task.nsamples = 16
    return task


def _projection_loss(weight, hessian, result):
    decoded = decode_aqlm_weight(
        result.codebooks,
        result.codes,
        result.scales,
        out_dtype=torch.float64,
    )
    error = decoded - weight.to(torch.float64)
    return float((error * (error @ hessian.to(torch.float64))).sum() / weight.shape[0])


def test_solver_loss_matches_independent_fp64_projection_oracle():
    generator = torch.Generator().manual_seed(5)
    weight = torch.randn(4, 8, generator=generator)
    inputs = torch.randn(32, 8, generator=generator)
    hessian = inputs.to(torch.float64).t() @ inputs.to(torch.float64) / 32.0
    config = _config(epochs=1, steps_per_epoch=2, beam_size=1)
    task = _task(weight, config)
    result, loss = task.quantize_weight(weight, hessian, target_dtype=torch.float32)

    assert math.isfinite(loss)
    assert result.stats["loss"] == pytest.approx(loss, rel=0, abs=0)
    oracle = _projection_loss(weight, hessian, result)
    assert loss == pytest.approx(oracle, rel=1e-6, abs=1e-8)
    assert result.quantized_weight.dtype == torch.float32
    assert tuple(result.codebooks.shape) == (1, 256, 1, 8)
    assert tuple(result.codes.shape) == (4, 1, 1)
    assert tuple(result.scales.shape) == (4, 1, 1, 1)
    assert torch.isfinite(result.codebooks).all()
    assert torch.isfinite(result.scales).all()


def test_beam_search_does_not_increase_initial_kmeans_loss():
    generator = torch.Generator().manual_seed(17)
    weight = torch.randn(4, 8, generator=generator)
    inputs = torch.randn(24, 8, generator=generator)
    hessian = inputs.to(torch.float64).t() @ inputs.to(torch.float64) / 24.0
    initial_config = _config(epochs=0)
    initial = _task(weight, initial_config).quantize_weight(weight, hessian, target_dtype=torch.float32)[0]
    refined_config = _config(epochs=1, steps_per_epoch=0, beam_size=1)
    refined = _task(weight, refined_config).quantize_weight(weight, hessian, target_dtype=torch.float32)[0]
    initial_loss = _projection_loss(weight, hessian, initial)
    refined_loss = _projection_loss(weight, hessian, refined)
    assert refined_loss <= initial_loss + 1e-5 * max(1.0, initial_loss)


def test_beam_search_matches_exhaustive_full_hessian_oracle():
    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(1, 16, generator=generator)
    inputs = torch.randn(32, 16, generator=generator)
    inputs[:, 8:] = 0.5 * inputs[:, :8] + 0.5 * inputs[:, 8:]
    hessian = inputs.double().t() @ inputs.double() / 32.0
    codebook = torch.randn(256, 8, generator=generator)
    scales = torch.ones(1, dtype=torch.float32)
    initial_codes = torch.zeros((1, 2, 1), dtype=torch.int64)

    task = _task(weight, _config(epochs=0))
    refined = task._beam_search(
        weight,
        hessian.to(torch.float32),
        codebook.reshape(1, 256, 8),
        scales,
        initial_codes,
        beam_size=256,
    )

    first = codebook[:, None, :].expand(256, 256, 8)
    second = codebook[None, :, :].expand(256, 256, 8)
    decoded = torch.cat((first, second), dim=-1).reshape(65536, 16)
    error = decoded - weight.to(torch.float64)
    scores = torch.einsum("ni,ij,nj->n", error, hessian, error)
    best = int(scores.argmin())
    expected = (best // 256, best % 256)
    assert tuple(refined[0, :, 0].tolist()) == expected


def test_greedy_search_matches_row_beam_search():
    generator = torch.Generator().manual_seed(37)
    weight = torch.randn(4, 16, generator=generator)
    inputs = torch.randn(32, 16, generator=generator)
    hessian = inputs.double().t() @ inputs.double() / 32.0
    codebook = torch.randn(16, 8, generator=generator)
    scales = torch.rand(4, generator=generator) + 0.5
    codes = torch.randint(0, 16, (4, 2, 1), generator=torch.Generator().manual_seed(38))

    task = _task(weight, _config(epochs=0))
    greedy = task._greedy_search(
        weight,
        hessian.to(torch.float32),
        codebook.reshape(1, 16, 8),
        scales,
        codes,
    )
    row_beam = task._beam_search_rows(
        weight,
        hessian.to(torch.float32),
        codebook.reshape(1, 16, 8),
        scales,
        codes,
        beam_size=1,
    )
    assert torch.equal(greedy, row_beam)


def test_solver_is_deterministic_for_identical_inputs():
    generator = torch.Generator().manual_seed(23)
    weight = torch.randn(4, 8, generator=generator)
    hessian = torch.eye(8, dtype=torch.float64)
    config = _config(epochs=1, steps_per_epoch=1, beam_size=2)
    first = _task(weight, config).quantize_weight(weight, hessian, target_dtype=torch.float32)[0]
    second = _task(weight, config).quantize_weight(weight, hessian, target_dtype=torch.float32)[0]
    assert torch.equal(first.codes, second.codes)
    assert torch.equal(first.codebooks, second.codebooks)
    assert torch.equal(first.scales, second.scales)


def test_zero_row_stays_zero_and_nonfinite_hessian_falls_back_cleanly():
    generator = torch.Generator().manual_seed(29)
    weight = torch.randn(4, 8, generator=generator)
    weight[0].zero_()
    config = _config(epochs=1, steps_per_epoch=1, beam_size=1)
    task = _task(weight, config)
    result, loss = task.quantize_weight(weight, torch.eye(8, dtype=torch.float64), target_dtype=torch.float32)
    assert math.isfinite(loss)
    assert torch.isfinite(result.codebooks).all()
    assert torch.isfinite(result.scales).all()
    assert torch.count_nonzero(result.quantized_weight[0]) == 0

    bad_hessian = torch.full((8, 8), float("nan"), dtype=torch.float64)
    result_bad, loss_bad = task.quantize_weight(weight, bad_hessian, target_dtype=torch.float16)
    assert result_bad.stats["fallback"] is True
    assert math.isfinite(loss_bad)
    assert torch.isfinite(result_bad.codebooks).all()
    assert torch.isfinite(result_bad.scales).all()
    assert result_bad.quantized_weight.dtype == torch.float16


def test_solver_rejects_nonfinite_weights_and_wrong_hessian_shape():
    config = _config()
    base = torch.ones(2, 8)
    task = _task(base, config)
    bad_weight = base.clone()
    bad_weight[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite weight"):
        task.quantize_weight(bad_weight, torch.eye(8, dtype=torch.float64))
    with pytest.raises(ValueError, match="Hessian must have shape"):
        task.quantize_weight(base, torch.eye(7, dtype=torch.float64))


def test_solver_rejects_zero_output_projection():
    task = AQLM(torch.nn.Linear(8, 1, bias=False), _config())
    with pytest.raises(ValueError, match="positive"):
        task.quantize_weight(torch.empty((0, 8)), torch.eye(8))


def test_solver_stores_checkpoint_dtype_and_scores_rounded_parameters():
    generator = torch.Generator().manual_seed(41)
    weight = torch.randn(4, 8, generator=generator)
    hessian = torch.eye(8, dtype=torch.float64)
    task = _task(weight, _config(epochs=0))
    result, loss = task.quantize_weight(weight, hessian, target_dtype=torch.float16)

    assert result.codebooks.dtype is torch.float16
    assert result.scales.dtype is torch.float16
    assert result.quantized_weight.dtype is torch.float16
    assert loss == pytest.approx(
        _projection_loss(weight, hessian, result),
        rel=1e-6,
        abs=1e-8,
    )
    assert result.stats["loss"] == loss


def test_solver_rejects_row_scales_that_overflow_or_underflow_checkpoint_dtype():
    hessian = torch.eye(8, dtype=torch.float64)
    config = _config(epochs=0)
    huge = torch.full((2, 8), 1e5, dtype=torch.float32)
    huge_task = _task(huge, config)
    with pytest.raises(ValueError, match="finite torch.float16"):
        huge_task.quantize_weight(huge, hessian, target_dtype=torch.float16)

    tiny = torch.full((2, 8), 1e-8, dtype=torch.float32)
    tiny_task = _task(tiny, config)
    with pytest.raises(ValueError, match="underflow"):
        tiny_task.quantize_weight(tiny, hessian, target_dtype=torch.float16)


def test_hessian_capture_and_shared_copy():
    generator = torch.Generator().manual_seed(31)
    inputs = torch.randn(12, 8, generator=generator)
    weight = torch.randn(4, 8, generator=generator)
    config = _config()
    task = _task(weight, config)
    task.nsamples = 0
    task.add_batch(inputs)
    assert task.nsamples == 12
    expected = inputs.to(torch.float64).t() @ inputs.to(torch.float64) / 12.0
    torch.testing.assert_close(task.materialize_hessian(), expected, atol=1e-12, rtol=1e-12)

    sibling = _task(torch.zeros_like(weight), config)
    sibling.nsamples = 0
    sibling.adopt_hessian_from(task)
    assert sibling.nsamples == task.nsamples
    torch.testing.assert_close(sibling.materialize_hessian(), expected, atol=1e-12, rtol=1e-12)


def test_quantize_and_conv1d_orientation_use_layer_weight():
    generator = torch.Generator().manual_seed(37)
    inputs = torch.randn(9, 8, generator=generator)
    linear = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(4, 8, generator=generator))
    task = AQLM(linear, _config(epochs=0))
    task.fallback = None
    task.add_batch(inputs)
    result, duration, loss = task.quantize()
    assert duration >= 0.0
    assert math.isfinite(loss)
    assert result.stats["nsamples"] == 9
    assert task.nsamples == 9
    assert tuple(result.quantized_weight.shape) == (4, 8)

    conv = Conv1D(4, 8)
    with torch.no_grad():
        conv.weight.copy_(linear.weight.t())
    conv_task = AQLM(conv, _config(epochs=0))
    conv_task.fallback = None
    conv_result, _ = conv_task.quantize_weight(conv.weight.t().contiguous(), torch.eye(8, dtype=torch.float64))
    assert tuple(conv_result.quantized_weight.shape) == (4, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_solver_quantizes_and_beam_searches_on_accelerator():
    generator = torch.Generator().manual_seed(43)
    inputs = torch.randn(32, 16, generator=generator).to("cuda:0")
    layer = nn.Linear(16, 8, bias=False, device="cuda:0")
    with torch.no_grad():
        layer.weight.copy_(torch.randn(8, 16, generator=generator).to("cuda:0"))

    task = AQLM(layer, _config(epochs=1, steps_per_epoch=2, beam_size=2))
    task.fallback = None
    task.nsamples = 16
    task.add_batch(inputs)
    result, duration, loss = task.quantize()

    assert duration >= 0.0
    assert math.isfinite(loss)
    assert result.stats["fallback"] is False
    assert result.codebooks.device.type == "cpu"
    assert result.codes.device.type == "cpu"
    assert result.scales.device.type == "cpu"
    assert result.quantized_weight.device.type == "cuda"
    assert bool(torch.isfinite(result.quantized_weight).all())
    assert tuple(result.codes.shape) == (8, 2, 1)


@pytest.mark.parametrize("use_hessian", [False, True])
@pytest.mark.parametrize("beam_size", [1, 2])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_search_resolves_small_local_improvements(use_hessian, beam_size, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    # A large residual in the second group must not hide a representable
    # improvement from choosing the exact center for the first group.
    weight = torch.tensor([[1.0] * 8 + [10000.0] * 8], device=device)
    centers = torch.tensor([[[0.0] * 8, [2.0] * 8, [1.0] * 8]], device=device)
    scales = torch.ones(1, device=device)
    codes = torch.zeros(1, 2, 1, dtype=torch.long, device=device)
    hessian = torch.eye(16, device=device) if use_hessian else None
    task = _task(weight.cpu(), _config())

    refined = task._beam_search(weight, hessian, centers, scales, codes, beam_size=beam_size)

    assert refined.tolist() == [[[2], [1]]]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_solver_ignores_ambient_autocast(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(51)
    weight = torch.randn(24, 16, generator=generator).to(device)
    inputs = torch.randn(32, 16, generator=generator).to(device)
    hessian = inputs.double().t() @ inputs.double() / len(inputs)
    config = _config(epochs=1, steps_per_epoch=2, kmeans_sample_limit=256)
    expected, _ = _task(weight.cpu(), config).quantize_weight(weight, hessian)
    with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16):
        actual, _ = _task(weight.cpu(), config).quantize_weight(weight, hessian)
    for name in ("codes", "codebooks", "scales"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("beam_size", [1, 2])
def test_search_preserves_exact_centers_across_row_magnitudes(device, beam_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    # Each row has a distinct, exactly representable normalized center.
    weight = torch.eye(8, device=device)[:3] * torch.tensor([2.0**70, 2.0**-80, 1.0], device=device)[:, None]
    task = _task(weight.cpu(), _config(epochs=1, beam_size=beam_size))
    result, loss = task.quantize_weight(weight, torch.eye(8, device=device))
    torch.testing.assert_close(result.quantized_weight, weight, rtol=0, atol=0)
    assert loss == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("beam_size", [1, 2])
@pytest.mark.parametrize("exponent", [-80, 80])
def test_search_preserves_calibration_signal(device, beam_size, exponent):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    weight = torch.eye(8, device=device)
    layer = nn.Linear(8, 8, bias=False, device=device)
    with torch.no_grad():
        layer.weight.copy_(weight)
    task = AQLM(layer, _config(epochs=1, beam_size=beam_size))
    task.fallback = None
    inputs = weight * 2.0**exponent
    task.add_batch(inputs)
    result, _, loss = task.quantize()
    assert not result.stats["fallback"]
    torch.testing.assert_close(result.quantized_weight, weight, rtol=0, atol=0)
    assert loss == 0
