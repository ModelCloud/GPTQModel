# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GPTVQ solver math, codec replay, and layer task tests."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization import gptvq as solver
from gptqmodel.quantization import gptvq_codec as codec
from gptqmodel.quantization.gptvq import (
    GPTVQ,
    GPTVQQuantResult,
    gptvq_apply_compensation,
    gptvq_distance_weights,
    gptvq_weighted_mean_update,
    mahalanobis_initialize,
    select_gptvq_indices,
    solve_gptvq_weight,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _qcfg(**overrides):
    values = {
        "bits": 2,
        "damp_percent": 0.01,
        "damp_auto_increment": 0.0,
        "group_size": 2048,
        "group_rows": 8,
        "group_columns": 256,
        "vector_size": 2,
        "index_bits": 4,
        "kmeans_iters": 5,
        "block_size": 128,
        "layout_version": codec.GPTVQ_LAYOUT_VERSION,
        "fallback": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("device", DEVICES)
def test_distance_weights_match_inverse_hessian_diagonal(device):
    u_factor = torch.diag(
        torch.tensor([0.5, 1.0], dtype=torch.float64, device=device)
    )
    weights = gptvq_distance_weights(u_factor)
    expected = torch.tensor([4.0, 1.0], dtype=torch.float64, device=device)
    assert torch.equal(weights, expected)

    a = torch.tensor(
        [[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]],
        dtype=torch.float64,
        device=device,
    )
    identity = torch.eye(3, dtype=torch.float64, device=device)
    p = torch.linalg.solve(a, identity)
    u3 = torch.linalg.cholesky(p, upper=True)
    weights3 = gptvq_distance_weights(u3)
    oracle = 1.0 / torch.diagonal(p)
    assert torch.allclose(weights3, oracle, atol=1e-12, rtol=0.0)


def test_distance_weights_reject_invalid_factor():
    with pytest.raises(ValueError):
        gptvq_distance_weights(torch.eye(2, dtype=torch.int64))
    with pytest.raises(ValueError):
        gptvq_distance_weights(torch.ones((2, 3), dtype=torch.float64))
    bad = torch.eye(2, dtype=torch.float64)
    bad[0, 1] = float("nan")
    with pytest.raises(ValueError):
        gptvq_distance_weights(bad)
    zero_column = torch.diag(torch.tensor([0.0, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError):
        gptvq_distance_weights(zero_column)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_and_reference_weights_select_different_centroids(device):
    a = torch.diag(torch.tensor([4.0, 1.0], dtype=torch.float64, device=device))
    p_oracle = torch.linalg.solve(a, torch.eye(2, dtype=torch.float64, device=device))
    p_diag = torch.diagonal(p_oracle)
    paper_weights = 1.0 / p_diag

    u_factor = torch.linalg.cholesky(p_oracle, upper=True)
    assert torch.allclose(
        gptvq_distance_weights(u_factor), paper_weights, atol=1e-15, rtol=0.0
    )
    reference_weights = 1.0 / torch.diagonal(u_factor)
    assert torch.allclose(
        reference_weights,
        torch.tensor([2.0, 1.0], dtype=torch.float64, device=device),
        atol=1e-15,
        rtol=0.0,
    )

    vectors = torch.zeros((1, 2), dtype=torch.float64, device=device)
    candidates = torch.tensor(
        [[1.0, 0.0], [0.0, math.sqrt(3.0)]],
        dtype=torch.float64,
        device=device,
    )
    paper_idx, paper_dist = select_gptvq_indices(
        vectors, candidates, paper_weights.reshape(1, 2)
    )
    reference_idx, reference_dist = select_gptvq_indices(
        vectors, candidates, reference_weights.reshape(1, 2)
    )
    paper_oracle = [4.0 * 1.0 * 1.0 + 1.0 * 0.0, 4.0 * 0.0 + 1.0 * 3.0]
    reference_oracle = [2.0 * 1.0, 1.0 * 3.0]
    assert int(paper_idx.item()) == 1
    assert int(reference_idx.item()) == 0
    assert float(paper_dist.item()) == pytest.approx(paper_oracle[1], abs=1e-12)
    assert float(reference_dist.item()) == pytest.approx(
        reference_oracle[0], abs=1e-12
    )


@pytest.mark.parametrize("device", DEVICES)
def test_select_weighted_assignment_and_tie_order(device):
    vectors = torch.tensor([[0.0, 0.0]], dtype=torch.float64, device=device)
    centroids = torch.tensor(
        [[1.0, 0.0], [0.0, 2.0]], dtype=torch.float64, device=device
    )
    idx_unit, dist_unit = select_gptvq_indices(
        vectors, centroids, torch.tensor([[1.0, 1.0]], dtype=torch.float64, device=device)
    )
    idx_scaled, dist_scaled = select_gptvq_indices(
        vectors, centroids, torch.tensor([[9.0, 1.0]], dtype=torch.float64, device=device)
    )
    assert int(idx_unit.item()) == 0
    assert float(dist_unit.item()) == 1.0
    assert int(idx_scaled.item()) == 1
    assert float(dist_scaled.item()) == 4.0

    # Broadcastable weights of shape [d] and [N, d] agree.
    idx_broadcast, dist_broadcast = select_gptvq_indices(
        vectors, centroids, torch.tensor([9.0, 1.0], dtype=torch.float64, device=device)
    )
    assert int(idx_broadcast.item()) == 1
    assert torch.equal(dist_broadcast, dist_scaled)

    # Exact ties resolve to the lowest centroid index.
    tie_vectors = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device=device)
    tie_centroids = torch.tensor(
        [[0.0, 0.0], [2.0, 0.0]], dtype=torch.float64, device=device
    )
    weights = torch.tensor([[1.0, 1.0]], dtype=torch.float64, device=device)
    tie_idx, tie_dist = select_gptvq_indices(tie_vectors, tie_centroids, weights)
    assert int(tie_idx.item()) == 0
    assert float(tie_dist.item()) == 1.0

    # Identical centroids and signed zeros still pick the first index.
    zero_vectors = torch.tensor([[0.0, -0.0]], dtype=torch.float64, device=device)
    zero_centroids = torch.tensor(
        [[0.0, 0.0], [0.0, -0.0]], dtype=torch.float64, device=device
    )
    zero_idx, zero_dist = select_gptvq_indices(
        zero_vectors, zero_centroids, torch.tensor([[1.0, 1.0]], dtype=torch.float64, device=device)
    )
    assert int(zero_idx.item()) == 0
    assert float(zero_dist.item()) == 0.0

    # Batched leading dimensions and broadcast weights.
    batched_vectors = torch.tensor(
        [[[0.0, 0.0]], [[2.0, 0.0]]], dtype=torch.float64, device=device
    )
    batched_centroids = torch.tensor(
        [[[1.0, 0.0], [0.0, 2.0]], [[3.0, 0.0], [0.0, 2.0]]],
        dtype=torch.float64,
        device=device,
    )
    batched_weights = torch.tensor(
        [[[1.0, 1.0]], [[1.0, 1.0]]], dtype=torch.float64, device=device
    )
    batch_idx, batch_dist = select_gptvq_indices(
        batched_vectors, batched_centroids, batched_weights
    )
    assert batch_idx.dtype == torch.int64
    assert batch_idx.tolist() == [[0], [0]]
    assert batch_dist.tolist() == [[1.0], [1.0]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator covariance fallback")
def test_covariance_inverse_fallback_preserves_device_and_precision(monkeypatch):
    monkeypatch.setattr(solver, "try_gpu", lambda *args: None)
    matrix = torch.tensor([[2, 1], [1, 1]], dtype=torch.float64, device="cuda")
    inverse, info = solver._covariance_inv_ex(matrix)
    assert inverse.device == info.device == matrix.device
    assert inverse.dtype == matrix.dtype
    assert info.item() == 0
    expected = matrix.new_tensor([[1, -1], [-1, 2]])
    assert torch.equal(inverse, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_mahalanobis_initialize_stable_ties_and_singular_covariance(device):
    # All four cardinal points have equal Mahalanobis distance.  Stable
    # sorting keeps input order; evenly spaced ranks select all of them.
    vectors = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
        dtype=torch.float64,
        device=device,
    )
    centroids = mahalanobis_initialize(vectors, 4)
    assert centroids.shape == (4, 2)
    assert torch.equal(centroids, vectors)
    two = mahalanobis_initialize(vectors, 2)
    expected_two = torch.stack((vectors[0], vectors[3]))
    assert torch.equal(two, expected_two)

    # Batched and single inputs agree.
    batched = torch.stack((vectors, vectors * 2.0))
    batched_centroids = mahalanobis_initialize(batched, 4)
    assert torch.equal(batched_centroids[0], vectors)
    assert torch.equal(batched_centroids[1], vectors * 2.0)
    single_centroids = mahalanobis_initialize(vectors, 4)
    assert torch.equal(single_centroids, centroids)

    # Degenerate covariance (all identical vectors) falls back to identity.
    repeated = torch.full((32, 2), 3.5, dtype=torch.float64, device=device)
    repeated_centroids = mahalanobis_initialize(repeated, 16)
    assert repeated_centroids.shape == (16, 2)
    assert torch.equal(
        repeated_centroids, torch.full((16, 2), 3.5, dtype=torch.float64, device=device)
    )
    zero_vectors = torch.zeros((16, 2), dtype=torch.float64, device=device)
    zero_centroids = mahalanobis_initialize(zero_vectors, 4)
    assert torch.equal(zero_centroids, torch.zeros((4, 2), dtype=torch.float64, device=device))

    # Collinear input makes the covariance matrix singular in one axis.
    axis = torch.arange(16, dtype=torch.float64, device=device)
    collinear = torch.stack((axis, torch.zeros_like(axis)), dim=-1)
    collinear_centroids = mahalanobis_initialize(collinear, 4)
    assert collinear_centroids.shape == (4, 2)
    assert torch.isfinite(collinear_centroids).all()
    second = mahalanobis_initialize(collinear, 4)
    assert torch.equal(collinear_centroids, second)
    for row in range(4):
        assert torch.any(
            (collinear == collinear_centroids[row]).all(dim=-1)
        )

    # Batched collinear input agrees with single calls.
    batched_collinear = torch.stack((collinear, collinear * 2.0))
    batched_result = mahalanobis_initialize(batched_collinear, 4)
    assert torch.equal(batched_result[0], collinear_centroids)
    assert torch.equal(batched_result[1], mahalanobis_initialize(collinear * 2.0, 4))

    with pytest.raises(ValueError):
        mahalanobis_initialize(torch.tensor([[float("nan"), 0.0]], device=device))
    with pytest.raises(ValueError):
        mahalanobis_initialize(vectors, 0)


def test_weighted_mean_update_components_and_empty_clusters():
    vectors = torch.tensor(
        [[[0.0, 0.0], [2.0, 2.0]]], dtype=torch.float64
    )
    assignments = torch.tensor([[0, 0]], dtype=torch.int64)
    weights = torch.tensor([[[1.0, 3.0], [3.0, 1.0]]], dtype=torch.float64)
    centroids = gptvq_weighted_mean_update(
        vectors, assignments, weights, n_centroids=16
    )
    assert centroids.shape == (1, 16, 2)
    assert torch.allclose(
        centroids[0, 0],
        torch.tensor([1.5, 0.5], dtype=torch.float64),
        atol=0.0,
        rtol=0.0,
    )
    assert torch.equal(centroids[0, 1:], torch.zeros((15, 2), dtype=torch.float64))

    # Weights shaped [N, d] broadcast across leading batch dimensions.
    batched_vectors = vectors.expand(2, -1, -1).clone()
    batched_assignments = assignments.expand(2, -1)
    flat_weights = weights[0]
    broadcast = gptvq_weighted_mean_update(
        batched_vectors,
        batched_assignments,
        flat_weights,
        n_centroids=16,
    )
    assert torch.equal(broadcast[0], centroids[0])
    assert torch.equal(broadcast[1], centroids[0])

    # Small positive weights retain their exact mean; zero-weight coordinates are zero.
    tiny = gptvq_weighted_mean_update(
        torch.tensor([[[1.0, 1.0]]], dtype=torch.float64),
        torch.tensor([[0]], dtype=torch.int64),
        torch.tensor([[[1e-12, 0.0]]], dtype=torch.float64),
        n_centroids=4,
    )
    assert torch.allclose(
        tiny[0, 0], torch.tensor([1.0, 0.0], dtype=torch.float64), atol=0.0, rtol=0.0
    )
    assert torch.equal(tiny[0, 1:], torch.zeros((3, 2), dtype=torch.float64))

    with pytest.raises(ValueError):
        gptvq_weighted_mean_update(
            vectors,
            torch.tensor([[16, 0]], dtype=torch.int64),
            weights,
            n_centroids=16,
        )
    with pytest.raises(ValueError):
        gptvq_weighted_mean_update(
            vectors,
            torch.tensor([[0.0, 0.0]], dtype=torch.float64),
            weights,
            n_centroids=16,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_compensation_uses_upper_factor_not_joint_solution(device):
    a = torch.tensor(
        [[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]],
        dtype=torch.float64,
        device=device,
    )
    identity = torch.eye(3, dtype=torch.float64, device=device)
    p = torch.linalg.solve(a, identity)
    u_factor = torch.linalg.cholesky(p, upper=True)
    assert torch.allclose(u_factor.transpose(0, 1) @ u_factor, p, atol=1e-12)

    normalized_errors = torch.tensor(
        [[1.0 / u_factor[0, 0].item(), 0.0]],
        dtype=torch.float64,
        device=device,
    )
    work = torch.zeros((1, 3), dtype=torch.float64, device=device)
    gptvq_apply_compensation(work, u_factor, normalized_errors, 0, 2, 2, 3)
    assert work[0, 2].item() == pytest.approx(-1.0 / 3.0, abs=1e-12)

    # The exact joint update for fixed error (1, 0) is zero.
    p_jj = p[:2, :2]
    p_jt = p[:2, 2]
    error = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
    joint = torch.linalg.solve(p_jj, p_jt)
    exact_update = -(error @ joint)
    assert abs(float(exact_update.item())) < 1e-10
    assert abs(float(work[0, 2].item()) - float(exact_update.item())) > 0.3

    # A no-op target interval leaves the work tensor untouched.
    unchanged = torch.tensor([[4.0, 5.0, 6.0]], dtype=torch.float64, device=device)
    gptvq_apply_compensation(unchanged, u_factor, normalized_errors, 0, 2, 3, 3)
    assert torch.equal(
        unchanged,
        torch.tensor([[4.0, 5.0, 6.0]], dtype=torch.float64, device=device),
    )

    with pytest.raises(ValueError):
        gptvq_apply_compensation(
            torch.zeros((1, 3), dtype=torch.float64, device=device),
            u_factor,
            torch.zeros((1, 1), dtype=torch.float64, device=device),
            0,
            2,
            2,
            3,
        )
    with pytest.raises(ValueError):
        gptvq_apply_compensation(
            torch.zeros((1, 3), dtype=torch.float64, device=device),
            u_factor,
            normalized_errors,
            0,
            4,
            2,
            3,
        )


def _exact_centers(dtype=torch.float32):
    return torch.tensor(
        [
            [127.0, 1.0],
            [100.0, 2.0],
            [80.0, 4.0],
            [60.0, 8.0],
            [40.0, 16.0],
            [20.0, 32.0],
            [10.0, 48.0],
            [5.0, 64.0],
            [-5.0, 80.0],
            [-10.0, 96.0],
            [-20.0, 100.0],
            [-40.0, 105.0],
            [-60.0, 110.0],
            [-80.0, 115.0],
            [-100.0, 120.0],
            [-127.0, 127.0],
        ],
        dtype=dtype,
    )


def _exact_weight(device, rows=8, cols=256, dtype=torch.float32):
    centers = _exact_centers(dtype).to(device)
    pairs = cols // 2
    weight = torch.zeros((rows, cols), dtype=dtype, device=device)
    for row in range(rows):
        for pair in range(pairs):
            index = (row * pairs + pair) % 16
            weight[row, 2 * pair : 2 * pair + 2] = centers[index]
    return weight


@pytest.mark.parametrize("device", DEVICES)
def test_solve_single_group_low_error_fixture(device):
    weight = _exact_weight(device)
    hessian = torch.eye(256, dtype=torch.float32, device=device)
    result = solve_gptvq_weight(weight, hessian, kmeans_iters=0)
    assert result.indices.shape == (1, 512)
    assert result.codebook.shape == (1, 16, 2)
    assert result.codebook_scale.shape == (1,)
    assert result.quantized_weight.shape == (8, 256)
    assert result.stats["loss"] == 0.0
    assert torch.equal(result.quantized_weight, weight)
    assert result.bits == 2
    assert result.group_size == 2048
    assert result.group_rows == 8
    assert result.group_columns == 256
    assert result.vector_size == 2
    assert result.index_bits == 4
    assert result.layout_version == codec.GPTVQ_LAYOUT_VERSION
    assert result.stats["group_count"] == 1
    assert result.stats["bpw"] == 2.140625
    payload = (
        result.indices.numel() * result.indices.element_size()
        + result.codebook.numel() * result.codebook.element_size()
        + result.codebook_scale.numel() * result.codebook_scale.element_size()
    )
    assert payload == 548


@pytest.mark.parametrize("device", DEVICES)
def test_solve_preserves_codebook_under_calibration_rescaling(device):
    weight = _exact_weight(device)
    hessian = torch.eye(256, dtype=torch.float32, device=device)
    control = solve_gptvq_weight(weight, hessian, kmeans_iters=1, damp_percent=0.0)
    small = solve_gptvq_weight(weight, hessian * 2.0**-50, kmeans_iters=1, damp_percent=0.0)

    assert torch.equal(control.quantized_weight, weight)
    assert torch.equal(small.indices, control.indices)
    assert torch.equal(small.codebook, control.codebook)
    assert torch.equal(small.codebook_scale, control.codebook_scale)
    assert torch.equal(small.quantized_weight, weight)


@pytest.mark.parametrize("device", DEVICES)
def test_solve_single_group_random_replay_and_loss(device):
    generator = torch.Generator(device="cpu").manual_seed(1234)
    weight = torch.randn((8, 256), generator=generator).to(device)
    x = torch.randn((256, 24), generator=generator).to(device)
    hessian = (x @ x.transpose(0, 1)) / 24.0 + 0.02 * torch.eye(256, device=device)
    weight_before = weight.clone()
    hessian_before = hessian.clone()
    result = solve_gptvq_weight(weight, hessian, kmeans_iters=5, name="unit")
    assert result.indices.dtype == torch.uint8
    assert result.codebook.dtype == torch.int8
    assert result.codebook_scale.dtype == torch.float32
    assert result.quantized_weight.dtype == torch.float32
    assert torch.isfinite(result.quantized_weight).all()
    assert torch.equal(weight, weight_before)
    assert torch.equal(hessian, hessian_before)

    replayed = codec.decode_gptvq_weight(
        result.indices,
        result.codebook,
        result.codebook_scale,
        out_features=8,
        in_features=256,
        dtype=torch.float32,
    )
    assert torch.equal(replayed, result.quantized_weight)

    residual = weight.to(torch.float64) - result.quantized_weight.to(torch.float64)
    hessian_f64 = hessian.to(torch.float64)
    loss_oracle = 0.5 * (residual * (residual @ hessian_f64.T)).sum().item()
    assert result.stats["loss"] == pytest.approx(loss_oracle, rel=1e-10, abs=1e-10)
    assert result.stats["damp"] == pytest.approx(0.01)
    assert result.stats["layout_version"] == codec.GPTVQ_LAYOUT_VERSION
    assert result.stats["group_count"] == 1
    assert result.stats["bpw"] == 2.140625
    assert result.stats["name"] == "unit"


@pytest.mark.parametrize("device", DEVICES)
def test_solve_multi_group_16x512_payload_and_replay(device):
    generator = torch.Generator(device="cpu").manual_seed(99)
    weight = torch.randn((16, 512), generator=generator).to(device)
    x = torch.randn((512, 8), generator=generator).to(device)
    hessian = (x @ x.transpose(0, 1)) / 8.0 + 0.05 * torch.eye(512, device=device)
    result = solve_gptvq_weight(weight, hessian, kmeans_iters=2)
    assert result.indices.shape == (4, 512)
    assert result.codebook.shape == (4, 16, 2)
    assert result.codebook_scale.shape == (4,)
    assert result.stats["group_count"] == 4
    assert result.stats["bpw"] == 2.140625
    payload = (
        result.indices.numel() * result.indices.element_size()
        + result.codebook.numel() * result.codebook.element_size()
        + result.codebook_scale.numel() * result.codebook_scale.element_size()
    )
    assert payload == 2192
    replayed = codec.decode_gptvq_weight(
        result.indices,
        result.codebook,
        result.codebook_scale,
        out_features=16,
        in_features=512,
        dtype=torch.float32,
    )
    assert torch.equal(replayed, result.quantized_weight)


@pytest.mark.parametrize("device", DEVICES)
def test_solve_float64_zero_and_dead_column_handling(device):
    generator = torch.Generator(device="cpu").manual_seed(7)
    weight64 = torch.randn((8, 256), generator=generator).to(
        device=device, dtype=torch.float64
    )
    hessian64 = torch.eye(256, dtype=torch.float64, device=device)
    result64 = solve_gptvq_weight(weight64, hessian64, kmeans_iters=2)
    assert result64.quantized_weight.dtype == torch.float64
    assert "float64" in result64.stats["work_dtype"]
    assert torch.equal(
        codec.decode_gptvq_weight(
            result64.indices,
            result64.codebook,
            result64.codebook_scale,
            out_features=8,
            in_features=256,
            dtype=torch.float64,
        ),
        result64.quantized_weight,
    )

    zeros = torch.zeros((8, 256), dtype=torch.float32, device=device)
    identity = torch.eye(256, dtype=torch.float32, device=device)
    zero_result = solve_gptvq_weight(zeros, identity, kmeans_iters=3)
    assert torch.equal(zero_result.quantized_weight, zeros)
    assert torch.equal(
        zero_result.codebook, torch.zeros_like(zero_result.codebook)
    )
    assert torch.equal(
        zero_result.codebook_scale, torch.ones_like(zero_result.codebook_scale)
    )
    assert zero_result.stats["loss"] == 0.0
    zero_again = solve_gptvq_weight(zeros, identity, kmeans_iters=3)
    assert torch.equal(zero_again.indices, zero_result.indices)
    assert torch.equal(zero_again.codebook, zero_result.codebook)

    # The first 128 input columns are calibration-dead.
    weight = torch.randn((8, 256), generator=generator).to(device)
    hessian = torch.eye(256, device=device)
    hessian[:128, :128] = 0.0
    weight_before = weight.clone()
    hessian_before = hessian.clone()
    dead_result = solve_gptvq_weight(weight, hessian, kmeans_iters=3)
    assert torch.equal(weight, weight_before)
    assert torch.equal(hessian, hessian_before)
    assert torch.equal(
        dead_result.quantized_weight[:, :128],
        torch.zeros((8, 128), device=device),
    )
    assert torch.isfinite(dead_result.quantized_weight).all()

    # Entirely dead Hessian: weight columns are zeroed and the solve is finite.
    all_dead = torch.zeros((256, 256), dtype=torch.float32, device=device)
    dead_zero = solve_gptvq_weight(weight, all_dead, kmeans_iters=2)
    assert torch.equal(
        dead_zero.quantized_weight, torch.zeros((8, 256), device=device)
    )
    assert dead_zero.stats["loss"] == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_solve_rejects_invalid_inputs(device):
    weight = torch.randn((8, 256), device=device)
    hessian = torch.eye(256, device=device)

    with pytest.raises(ValueError):
        solve_gptvq_weight(torch.zeros(256, device=device), hessian)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight.to(torch.int32), hessian)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, torch.eye(255, device=device))
    bad_weight = weight.clone()
    bad_weight[0, 0] = float("nan")
    with pytest.raises(ValueError):
        solve_gptvq_weight(bad_weight, hessian)
    bad_hessian = hessian.clone()
    bad_hessian[0, 0] = float("inf")
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, bad_hessian)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, hessian, group_rows=4)
    with pytest.raises(ValueError):
        solve_gptvq_weight(torch.randn((9, 256), device=device), torch.eye(256, device=device))
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, hessian, vector_size=4)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, hessian, index_bits=2)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, hessian, kmeans_iters=-1)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, hessian, block_size=0)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, hessian, damp_percent=-0.1)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, hessian, damp_auto_increment=-0.5)
    with pytest.raises(ValueError):
        solve_gptvq_weight(weight, hessian, work_dtype=torch.float16)


def test_gptvq_task_hessian_merge_snapshot_and_adopt():
    torch.manual_seed(11)
    qcfg = _qcfg(kmeans_iters=2)
    layer = nn.Linear(256, 8, bias=False)
    task = GPTVQ(layer, qcfg)
    x = torch.randn(6, 256)
    task.add_batch(x[:2])
    task.add_batch(x[2:4])
    task.add_batch(x[4:])
    assert task.nsamples == 6
    assert task.fwd_counter == 3
    hessian = task.materialize_hessian()
    expected = 2.0 * (x.transpose(0, 1) @ x) / 6.0
    assert hessian.dtype == torch.float32
    assert hessian.shape == (256, 256)
    assert torch.allclose(hessian, expected, atol=1e-5, rtol=1e-5)
    assert task.H is not None
    assert torch.equal(task.H, hessian)
    snapshot = task.snapshot_hessian()
    assert torch.equal(snapshot, hessian)

    # Snapshot leaves live chunks untouched; materialize consumes them.
    second = GPTVQ(nn.Linear(256, 8, bias=False), qcfg)
    x2 = torch.randn(4, 256)
    second.add_batch(x2)
    snap2 = second.snapshot_hessian()
    assert second.nsamples == 4
    hessian2 = second.materialize_hessian()
    assert torch.equal(snap2, hessian2)
    assert torch.allclose(
        hessian2, 2.0 * (x2.transpose(0, 1) @ x2) / 4.0, atol=1e-5, rtol=1e-5
    )
    x3 = torch.randn(3, 256)
    second.add_batch(x3)
    merged = second.materialize_hessian()
    expected3 = 2.0 * (
        x2.transpose(0, 1) @ x2 + x3.transpose(0, 1) @ x3
    ) / 7.0
    assert torch.allclose(merged, expected3, atol=1e-5, rtol=1e-5)

    follower = GPTVQ(nn.Linear(256, 8, bias=False), qcfg)
    follower.adopt_hessian_from(second)
    assert follower.nsamples == second.nsamples
    assert follower.fwd_counter == second.fwd_counter
    assert torch.equal(follower.materialize_hessian(), second.snapshot_hessian())

    weighted = GPTVQ(nn.Linear(256, 8, bias=False), qcfg)
    xw = torch.randn(5, 256)
    rw = torch.rand(5) + 0.5
    weighted.add_batch(xw, row_weights=rw)
    scaled = xw * rw.sqrt().unsqueeze(1)
    expected_w = 2.0 * (scaled.transpose(0, 1) @ scaled) / 5.0
    assert torch.allclose(
        weighted.materialize_hessian(), expected_w, atol=1e-5, rtol=1e-5
    )

    with pytest.raises(ValueError):
        weighted.add_batch(torch.randn(2, 255))
    bad = torch.randn(2, 256)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        weighted.add_batch(bad)
    with pytest.raises(ValueError):
        weighted.add_batch(xw, row_weights=torch.full((5,), -1.0))


def test_gptvq_task_quantize_fallback_free_and_conv1d():
    torch.manual_seed(21)
    qcfg = _qcfg(kmeans_iters=1)
    layer = nn.Linear(256, 8, bias=False)
    task = GPTVQ(layer, qcfg)
    x = torch.randn(4, 256)
    task.add_batch(x)
    result, duration, loss = task.quantize()
    assert isinstance(result, GPTVQQuantResult)
    assert result.quantized_weight.dtype == layer.weight.dtype
    assert result.quantized_weight.shape == (8, 256)
    assert torch.isfinite(result.quantized_weight).all()
    assert result.stats["fallback"] is False
    assert result.stats["nsamples"] == 4
    assert result.stats["duration"] == duration
    assert loss == result.stats["loss"]
    assert task.quant_result is result
    task.free()
    assert task.H is None
    assert torch.equal(
        task.materialize_hessian(), torch.zeros((256, 256), dtype=torch.float32)
    )

    # Fallback ignores a missing Hessian and uses identity damping.
    fallback_task = GPTVQ(nn.Linear(256, 8, bias=False), qcfg)
    fallback_task.fallback = 1.0
    fb_result, _, fb_loss = fallback_task.quantize()
    assert fb_result.stats["fallback"] is True
    assert math.isfinite(fb_loss)
    assert torch.isfinite(fb_result.quantized_weight).all()

    direct = GPTVQ(nn.Linear(256, 8, bias=False), qcfg)
    direct.fallback = 10.0
    direct.nsamples = 4
    direct_weight = torch.randn(8, 256)
    direct_result, direct_loss = direct.quantize_weight(direct_weight, None)
    assert direct_result.stats["fallback"] is True
    assert math.isfinite(direct_loss)

    half_task = GPTVQ(nn.Linear(256, 8), qcfg)
    half_weight = torch.randn(8, 256)
    half_result, _ = half_task.quantize_weight(
        half_weight, torch.eye(256), target_dtype=torch.float16
    )
    assert half_result.quantized_weight.dtype == torch.float16

    from gptqmodel_torch.conv1d import Conv1D

    conv_task = GPTVQ(Conv1D(8, 256), qcfg)
    assert conv_task.rows == 8
    assert conv_task.columns == 256
    conv_task.add_batch(torch.randn(3, 256))
    conv_result, _, conv_loss = conv_task.quantize()
    assert conv_result.quantized_weight.shape == (8, 256)
    assert math.isfinite(conv_loss)


@pytest.mark.parametrize("dtype,count", [(torch.uint8, 256), (torch.int8, 128)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_weighted_mean_update_compact_assignment_boundary(dtype, count, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    indices = torch.tensor([0, count - 1, 0], dtype=dtype, device=device)
    vectors = torch.tensor([[1.0, 4.0], [3.0, 8.0], [5.0, 6.0]], device=device)
    weights = torch.ones_like(vectors)
    actual = gptvq_weighted_mean_update(vectors, indices, weights, n_centroids=count)
    expected = vectors.new_zeros(count, 2)
    expected[0] = (vectors[0] + vectors[2]) / 2
    expected[-1] = vectors[1]
    assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="out of range"):
        gptvq_weighted_mean_update(vectors, indices, weights, n_centroids=count - 1)
