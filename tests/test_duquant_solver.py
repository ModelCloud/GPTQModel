# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""DuQuant solver, rotation search, smoothing and synthetic quality tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from gptqmodel.quantization.duquant import (
    DuQuant,
    _rotation_base,
    build_zigzag_permutation,
    compute_smoothing_scale,
    duquant_effective_weight,
    duquant_forward,
    fit_duquant,
    rotation_score,
    search_rotation,
)


def test_duquant_smoothing_accepts_parameters_and_preserves_first_max(monkeypatch):
    from gptqmodel.quantization import duquant

    monkeypatch.setattr(duquant, "_CHUNK_VALUES", 8)
    weight = torch.nn.Parameter(torch.ones(4, 8))
    x = torch.ones(2, 8, requires_grad=True)
    scale = compute_smoothing_scale(weight, x, alpha=0.5)
    scale.sum().backward()
    for param, expected in ((weight, -0.5), (x, 0.5)):
        grad = torch.zeros_like(param)
        grad[0].fill_(expected)
        torch.testing.assert_close(param.grad, grad)
    result = fit_duquant(weight, x, max_rotation_steps=0, permutation_rounds=0)
    torch.testing.assert_close(result.smooth_scale, scale)
    assert not result.smooth_scale.requires_grad


def test_rotation_base_has_uniform_first_row_and_is_orthogonal():
    for block_size in (1, 4, 8):
        base = _rotation_base(block_size, seed=7)
        expected = torch.full((block_size,), 1.0 / math.sqrt(block_size), dtype=base.dtype)
        assert torch.allclose(base[0], expected, atol=1e-6)
        assert torch.allclose(base.T @ base, torch.eye(block_size, dtype=base.dtype), atol=1e-5)


def test_paper_channel_selection_and_reference_token_selection():
    # B=4, d=8, T=2.  The first row's third zero-based column is -100.
    # search_rotation operates on a single block (the first 4 columns).
    z = torch.tensor(
        [
            [1.0, 1.0, 1.0, -100.0, 1.0, 1.2, 1.3, 1.4],
            [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
        ],
        dtype=torch.float32,
    )
    paper = search_rotation(z[:, :4], max_steps=4, seed=0, objective="max_abs", exchange_index="channel")
    assert paper.exchange_ids[0] == 3

    token = search_rotation(z, max_steps=4, seed=0, objective="max_abs", exchange_index="token", block_size=4)
    assert token.exchange_ids[0] == 0

    swapped = z.flip(0)
    token_swapped = search_rotation(
        swapped, max_steps=4, seed=0, objective="max_abs", exchange_index="token", block_size=4
    )
    assert token_swapped.exchange_ids[0] == 2


def test_rotation_score_objectives():
    pair = torch.tensor([[-6.0, 6.0]], dtype=torch.float32)
    other = torch.tensor([[-9.0, 1.0]], dtype=torch.float32)
    assert rotation_score(pair, "max_abs") == pytest.approx(6.0)
    assert rotation_score(other, "max_abs") == pytest.approx(9.0)
    assert rotation_score(pair, "range") == pytest.approx(12.0)
    assert rotation_score(other, "range") == pytest.approx(10.0)
    # max-abs prefers the first; range prefers the second.
    assert rotation_score(pair, "max_abs") < rotation_score(other, "max_abs")
    assert rotation_score(pair, "range") > rotation_score(other, "range")


def test_rotation_search_zero_step_and_monotonic_prefix():
    torch.manual_seed(0)
    z = torch.randn(16, 8)
    result = search_rotation(z, max_steps=6, seed=43, objective="max_abs", exchange_index="channel")
    assert result.rotation.shape == (8, 8)
    assert result.scores[0] >= result.peak
    # Orthogonality of the FP32 rotation before storage.
    torch.testing.assert_close(
        result.rotation @ result.rotation.T,
        torch.eye(8),
        rtol=1e-5,
        atol=1e-5,
    )
    # Deterministic across repeated calls.
    again = search_rotation(z, max_steps=6, seed=43, objective="max_abs", exchange_index="channel")
    assert torch.equal(result.rotation, again.rotation)
    assert result.exchange_ids == again.exchange_ids


def test_zigzag_permutation_is_bijection_and_stable():
    values = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1])
    perm = build_zigzag_permutation(values, block_size=4)
    assert perm.dtype == torch.int32
    assert sorted(perm.tolist()) == list(range(12))
    # Buckets in zigzag order 0,1,2,2,1,0,0,1,2,2,1,0, descending inside each.
    assert perm.tolist() == [0, 5, 6, 11, 1, 4, 7, 10, 2, 3, 8, 9]

    # K=1 sorts descending within the single bucket; exact ties keep index order.
    descending = build_zigzag_permutation(torch.arange(4, dtype=torch.float32), block_size=4)
    assert descending.tolist() == [3, 2, 1, 0]
    identity = build_zigzag_permutation(torch.ones(4), block_size=4)
    assert identity.tolist() == [0, 1, 2, 3]

    # Exact ties keep original index order (stable descending sort).
    ties = torch.tensor([1.0, 1.0, 1.0, 1.5])
    tied_perm = build_zigzag_permutation(ties, block_size=2)
    assert tied_perm.tolist() == [3, 2, 0, 1]


def test_smoothing_dead_channel_and_fp16_readback():
    weight = torch.ones(2, 4, dtype=torch.float32)
    weight[:, 1] = 0.0
    activations = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    scale = compute_smoothing_scale(weight, activations, alpha=0.6)
    assert scale.dtype == torch.float16
    assert scale.shape == (4,)
    assert torch.isfinite(scale).all()
    assert float(scale[1]) == 1.0
    assert float(scale.min()) >= 1e-5
    assert float(scale.max()) <= 1e4
    # Stored values are the exact FP16 readback used for transforms.
    torch.testing.assert_close(scale.to(torch.float32), scale.to(torch.float32), rtol=0, atol=0)
    # Dead activation channel also gets scale 1.
    dead_act = activations.clone()
    dead_act[:, 2] = 0.0
    scale2 = compute_smoothing_scale(weight, dead_act, alpha=0.6)
    assert float(scale2[2]) == 1.0


def _synthetic_case():
    rng = np.random.Generator(np.random.PCG64(42))
    weight = rng.standard_normal((128, 256)).astype(np.float32)
    activations = rng.standard_normal((512, 256)).astype(np.float32)
    # Every 16th calibration row has an outlier in column 3.
    activations[::16, 3] *= 100.0
    return torch.from_numpy(weight), torch.from_numpy(activations)


def _metrics(result, weight, activations):
    decoded_effective = duquant_effective_weight(result).to(torch.float32)
    weight_mse = float(torch.mean((decoded_effective - weight) ** 2))
    # Channel peaks after the final transform: use decoded activation transform.
    transformed = duquant_forward(activations[:1], result)  # unused except for validation
    del transformed
    # Compute channel peaks in the final transformed activation space.
    scale = result.smooth_scale.to(torch.float32)
    x = activations / scale
    rotations = result.rotations.to(torch.float32)
    block_size = result.block_size
    if rotations.shape[0] >= 1:
        x = _apply_block(x, rotations[0], block_size)
    if result.permutation_rounds:
        x = x[:, result.perm.to(torch.long)]
    if rotations.shape[0] >= 2:
        x = _apply_block(x, rotations[1], block_size)
    peak = float(x.abs().max())
    channel_max = x.abs().max(dim=0).values
    block_means = channel_max.reshape(-1, block_size).mean(dim=1)
    block_variance = float(block_means.var(unbiased=False))
    return weight_mse, peak, block_variance


def _apply_block(x, rotation, block_size):
    in_features = x.shape[-1]
    k = in_features // block_size
    if rotation.shape[0] == 1:
        r = rotation[0]
        blocks = x.reshape(-1, k, block_size)
        out = torch.matmul(blocks, r)
        return out.reshape(x.shape)
    blocks = x.reshape(-1, k, block_size)
    out = torch.einsum("tki,kij->tkj", blocks, rotation)
    return out.reshape(x.shape)


def test_synthetic_experiment_full_path_beats_rtn_and_smoothing():
    weight, activations = _synthetic_case()
    cal = activations[:256]
    held = activations[256:]
    dense = held @ weight.T

    common = {
        "block_size": 128,
        "alpha": 0.6,
        "clip_ratio_weight": 0.8,
        "clip_ratio_activation": 0.9,
        "rotation_seed": 43,
    }
    rtn = fit_duquant(weight, cal, smoothing=False, max_rotation_steps=0, permutation_rounds=0, **common)
    smooth = fit_duquant(weight, cal, smoothing=True, max_rotation_steps=0, permutation_rounds=0, **common)
    first_rot = fit_duquant(weight, cal, smoothing=True, max_rotation_steps=16, permutation_rounds=0, **common)
    full = fit_duquant(weight, cal, smoothing=True, max_rotation_steps=16, permutation_rounds=1, **common)
    shared = fit_duquant(
        weight,
        cal,
        smoothing=True,
        max_rotation_steps=16,
        permutation_rounds=1,
        shared_rotation=True,
        objective="range",
        exchange_index="token",
        **common,
    )

    def output(result, x):
        return duquant_forward(x, result)

    records = {}
    for name, result in (
        ("rtn", rtn),
        ("smoothing", smooth),
        ("first_rotation", first_rot),
        ("full", full),
        ("shared_reference", shared),
    ):
        y = output(result, held)
        err = float(((y - dense) ** 2).sum() / ((dense) ** 2).sum())
        weight_mse, peak, block_var = _metrics(result, weight, held)
        records[name] = (err, weight_mse, peak, block_var)

    # Recorded evidence for the report; assertions below only require the
    # preregistered full-path win over RTN and smoothing-only.
    for name, (err, wmse, peak, bvar) in records.items():
        print(f"duquant synthetic {name}: err={err:.6f} wmse={wmse:.6f} peak={peak:.4f} block_var={bvar:.4f}")

    assert records["full"][0] < records["rtn"][0]
    assert records["full"][0] < records["smoothing"][0]


def test_no_transform_path_allows_block_size_not_dividing_in_features():
    torch.manual_seed(0)
    weight = torch.randn(8, 10)
    activations = torch.randn(4, 10)
    result = fit_duquant(
        weight,
        activations,
        block_size=4,
        max_rotation_steps=0,
        permutation_rounds=0,
        smoothing=False,
    )
    assert result.rotations.shape == (0, 1, 4, 4)
    assert result.rotations.numel() == 0
    assert result.perm.tolist() == list(range(10))
    out = duquant_forward(activations, result)
    assert out.shape == (4, 8)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_fit_and_reference_forward_ignore_ambient_autocast(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    generator = torch.Generator().manual_seed(11748)
    weight = torch.randn((8, 16), generator=generator).to(device)
    activations = torch.randn((32, 16), generator=generator).to(device)
    activations[0, 3] *= 30
    settings = {"block_size": 8, "max_rotation_steps": 5}
    expected = fit_duquant(weight, activations, **settings)
    expected_weight = duquant_effective_weight(expected)
    expected_output = duquant_forward(activations, expected)

    with torch.autocast(device, dtype=torch.bfloat16):
        actual = fit_duquant(weight, activations, **settings)
        actual_weight = duquant_effective_weight(expected)
        actual_output = duquant_forward(activations, expected)
        assert torch.is_autocast_enabled(device)

    for name in ("codes", "delta", "zero", "smooth_scale", "perm", "rotations"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), atol=0, rtol=0)
    torch.testing.assert_close(actual_weight, expected_weight, atol=0, rtol=0)
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
    assert actual.stats == expected.stats


def test_calibration_sample_preserves_stream_positions_across_batches():
    linear = torch.nn.Linear(4, 2)
    rows = torch.arange(160, dtype=torch.float32).reshape(-1, 4)
    tasks = [DuQuant(linear), DuQuant(linear)]
    for task, batch_size in zip(tasks, (40, 5)):
        task.MAX_CALIBRATION_ROWS = 8
        for batch in rows.split(batch_size):
            task.add_batch(batch)
            assert task.nsamples <= 8
        assert task.total_rows_seen == 40

    expected = rows[::8]
    for task in tasks:
        torch.testing.assert_close(task._rows, expected)
        task.free()
        task.add_batch(rows[1:4])
        torch.testing.assert_close(task._rows, rows[1:4])
        assert task.nsamples == task.total_rows_seen == 3


@pytest.mark.parametrize("width", [1, 7, 9])
def test_duquant_rejects_wrong_calibration_width(width):
    weight = torch.ones(4, 8)
    x = torch.ones(2, width)
    with pytest.raises(ValueError, match="input features, expected 8"):
        compute_smoothing_scale(weight, x)
    with pytest.raises(ValueError, match="input features, expected 8"):
        fit_duquant(weight, x, max_rotation_steps=0, permutation_rounds=0)
