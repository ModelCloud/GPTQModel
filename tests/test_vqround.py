# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VQRound config surface, independent FP64 math and GPTQ packing tests.

The reference helpers in this file deliberately avoid production helpers:
they widen to float64 and recompute residual initialization, rectified sigmoid
transforms and k-means assignment from scratch.
"""

import math

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization import vqround as vqround_mod
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    METHOD_SUPPORTED_BITS,
    QUANT_METHOD_FORMAT_MAPPING,
    MSEConfig,
    QuantizeConfig,
    VQRoundConfig,
    resolve_quant_format,
)
from gptqmodel.quantization.vqround import (
    VQRound,
    VQRoundGrid,
    assemble_codes,
    decode_codes,
    harden_rounding,
    hessian_residual_init,
    inverse_rectified_sigmoid,
    kmeans_centroids,
    nearest_centroid_labels,
    rectified_sigmoid,
    rtn_residual_init,
    vector_quantize_rounding,
    vqround_solve,
)


# ---------------------------------------------------------------------------
# Independent reference helpers
# ---------------------------------------------------------------------------


def _ref_rectified_sigmoid(value, gamma=-0.1, zeta=1.1):
    value = value.double()
    sigmoid = 1.0 / (1.0 + torch.exp(-value))
    return (gamma + (zeta - gamma) * sigmoid).clamp(0.0, 1.0)


def _ref_inverse_rectified_sigmoid(value, gamma=-0.1, zeta=1.1):
    value = value.double()
    return torch.log((value - gamma) / (zeta - value))


def _ref_hessian_residual_init(weight, factor, scale, zero, maxq, lo=0, hi=None):
    """Direct FP64 column sweep; the weight is snapshotted before propagation."""

    hi = maxq if hi is None else hi
    w = weight.double().clone()
    s = scale.double().reshape(-1, 1)
    z = zero.double().reshape(-1, 1)
    f = factor.double()
    rows, columns = w.shape
    base = torch.empty_like(w)
    residual = torch.empty_like(w)
    for column in range(columns):
        current = w[:, column]
        u = current / s[:, 0]
        b = torch.floor(u)
        code = torch.clamp(torch.round(u) + z[:, 0], lo, hi)
        q = s[:, 0] * (code - z[:, 0])
        err = (current - q) / f[column, column]
        base[:, column] = b
        residual[:, column] = torch.clamp(u - b - err / s[:, 0], 0.0, 1.0)
        if column + 1 < columns:
            w[:, column + 1 :] -= err.unsqueeze(1) * f[column, column + 1 :].unsqueeze(0)
    return base, residual


def _ref_kmeans_step(vectors, centers):
    """Brute-force nearest-center labels with lowest-index tie resolution."""

    v = vectors.double()
    c = centers.double()
    labels = []
    for row in v:
        distances = ((c - row) ** 2).sum(dim=1)
        minimum = distances.min()
        tied = (distances == minimum).nonzero().flatten()
        labels.append(int(tied[0]))
    return torch.tensor(labels, dtype=torch.int64)


def _make_layer(weight):
    layer = nn.Linear(
        weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype, device=weight.device
    )
    layer.weight.data.copy_(weight)
    return layer.eval()


def _grid(start, end, *, scale, zero, maxq, code_lo=None, code_hi=None):
    return VQRoundGrid(
        start=start,
        end=end,
        scale=scale,
        zero=zero,
        maxq=maxq,
        code_lo=code_lo,
        code_hi=code_hi,
    )


def _fixed_grid(rows, columns, scale_value=0.5, zero_value=2.0, maxq=7, lo=None, hi=None):
    scale = torch.full((rows,), scale_value, dtype=torch.float64)
    zero = torch.full((rows,), zero_value, dtype=torch.float64)
    code_lo = None if lo is None else torch.full((rows,), float(lo), dtype=torch.float64)
    code_hi = None if hi is None else torch.full((rows,), float(hi), dtype=torch.float64)
    return _grid(
        0, columns, scale=scale, zero=zero, maxq=maxq, code_lo=code_lo, code_hi=code_hi
    )


def _upper_inverse_factor(hessian, damp_percent):
    h = hessian.double()
    damp = float(damp_percent) * torch.diagonal(h).mean()
    h = h + damp * torch.eye(h.shape[0], dtype=torch.float64)
    chol = torch.linalg.cholesky(h)
    inverse = torch.cholesky_inverse(chol)
    return torch.linalg.cholesky(inverse).T


# ---------------------------------------------------------------------------
# Config and dispatch
# ---------------------------------------------------------------------------


def test_vqround_method_metadata_and_format_mapping():
    assert METHOD.VQROUND.value == "vqround"
    assert METHOD_SUPPORTED_BITS[METHOD.VQROUND] == (2, 3, 4, 5, 6, 7, 8)
    assert QUANT_METHOD_FORMAT_MAPPING[METHOD.VQROUND] == {
        FORMAT.GPTQ,
        FORMAT.GPTQ_V2,
        FORMAT.GPTQ_P,
        FORMAT.MARLIN,
        FORMAT.BITBLAS,
    }
    assert resolve_quant_format(FORMAT.GPTQ, METHOD.VQROUND) == FORMAT.GPTQ
    assert resolve_quant_format(FORMAT.GPTQ_P, METHOD.VQROUND) == FORMAT.GPTQ_P


def test_vqround_config_defaults():
    cfg = VQRoundConfig()
    assert cfg.method is METHOD.VQROUND
    assert cfg.format is FORMAT.GPTQ
    assert cfg.bits == 4
    assert cfg.group_size == -1
    assert cfg.sym is False
    assert cfg.desc_act is False
    assert cfg.vector_dim == 8
    assert cfg.codebook_size == 4096
    assert cfg.kmeans_iters == 100
    assert cfg.initialization == "gptq"
    assert cfg.rounding_gamma == pytest.approx(-0.1)
    assert cfg.rounding_zeta == pytest.approx(1.1)
    assert cfg.damp_percent == pytest.approx(0.01)
    assert cfg.damp_auto_increment == pytest.approx(0.0)
    assert cfg.export_quant_method() is METHOD.GPTQ
    assert isinstance(cfg.mse, MSEConfig)
    assert cfg.mse.norm == pytest.approx(0.0)


def test_vqround_config_roundtrip_keeps_method_and_export_split():
    cfg = VQRoundConfig(
        bits=3,
        group_size=32,
        sym=True,
        vector_dim=4,
        codebook_size=16,
        kmeans_iters=5,
        initialization="rtn",
        rounding_gamma=-0.2,
        rounding_zeta=1.2,
        desc_act=True,
        offload=OffloadConfig(enabled=False),
    )
    payload = cfg.to_dict()
    assert payload["method"] == "vqround"
    assert payload["quant_method"] == "gptq"
    assert payload["format"] == "gptq"
    meta = payload["meta"]
    assert meta["vector_dim"] == 4
    assert meta["codebook_size"] == 16
    assert meta["kmeans_iters"] == 5
    assert meta["initialization"] == "rtn"
    assert meta["rounding_gamma"] == pytest.approx(-0.2)
    assert meta["rounding_zeta"] == pytest.approx(1.2)

    rebuilt = QuantizeConfig.from_quant_config(payload)
    assert isinstance(rebuilt, VQRoundConfig)
    assert rebuilt.method is METHOD.VQROUND
    assert rebuilt.vector_dim == 4
    assert rebuilt.codebook_size == 16
    assert rebuilt.kmeans_iters == 5
    assert rebuilt.initialization == "rtn"
    assert rebuilt.rounding_gamma == pytest.approx(-0.2)
    assert rebuilt.rounding_zeta == pytest.approx(1.2)
    assert rebuilt.desc_act is True
    assert rebuilt.export_quant_method() is METHOD.GPTQ


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vector_dim": 0},
        {"vector_dim": True},
        {"codebook_size": 0},
        {"codebook_size": True},
        {"kmeans_iters": 0},
        {"kmeans_iters": True},
        {"initialization": "unknown"},
        {"rounding_gamma": 0.0},
        {"rounding_gamma": float("nan")},
        {"rounding_zeta": 0.0},
        {"rounding_zeta": float("inf")},
        {"rounding_gamma": 1.0, "rounding_zeta": 0.5},
    ],
)
def test_vqround_config_rejects_invalid_solver_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        VQRoundConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"activation": "w4afp8"},
        {"mock_quantization": True},
        {"gptaq": {}},
        {"foem": {}},
        {"g2ptq": {}},
        {"jointq": {}},
        {"magr": True},
        {"moequant": {}},
        {"gsq": {"enabled": True}},
        {"gsq_training": {"enabled": True}},
        {"static_groups": True},
        {"act_group_aware": True},
        {"damp_auto_increment": 0.01},
    ],
)
def test_vqround_config_rejects_unsupported_combinations(kwargs):
    with pytest.raises((ValueError, TypeError)):
        VQRoundConfig(**kwargs)


def test_vqround_dynamic_options_are_validated_and_cloned():
    from gptqmodel.looper.gptq_processor import clone_gptq_config_for_module

    config = VQRoundConfig(
        dynamic={
            "down_proj": {
                "vector_dim": 4,
                "codebook_size": 16,
                "kmeans_iters": 7,
                "initialization": "rtn",
                "rounding_gamma": -0.2,
                "rounding_zeta": 1.2,
                "desc_act": True,
                "mse": 1.5,
                "damp_percent": 0.0,
            }
        }
    )
    resolved = clone_gptq_config_for_module(config, "down_proj")
    assert resolved.method is METHOD.VQROUND
    assert resolved.vector_dim == 4
    assert resolved.codebook_size == 16
    assert resolved.kmeans_iters == 7
    assert resolved.initialization == "rtn"
    assert resolved.rounding_gamma == pytest.approx(-0.2)
    assert resolved.rounding_zeta == pytest.approx(1.2)
    assert resolved.desc_act is True
    assert resolved.mse.norm == pytest.approx(1.5)
    assert resolved.damp_percent == pytest.approx(0.0)

    with pytest.raises(ValueError, match=r"dynamic\['down_proj'\]\.vector_dim"):
        VQRoundConfig(dynamic={"down_proj": {"vector_dim": 0}})
    with pytest.raises(ValueError, match=r"dynamic\['down_proj'\]\.initialization"):
        VQRoundConfig(dynamic={"down_proj": {"initialization": "unknown"}})
    with pytest.raises(ValueError, match=r"dynamic\['down_proj'\]\.magr"):
        VQRoundConfig(dynamic={"down_proj": {"magr": True}})


def test_vqround_packing_and_run_plan_reuse_gptq_contract():
    from gptqmodel._quant_methods import EXPORTED_QUANT_METHOD_NAMES
    from gptqmodel.models.quantization_run_plan import _CALIBRATED_PRIMARY, ProcessorStep
    from gptqmodel.utils.packing import _normalize_method

    assert _normalize_method("vqround") is METHOD.GPTQ
    assert _normalize_method(METHOD.VQROUND) is METHOD.GPTQ
    assert _CALIBRATED_PRIMARY[METHOD.VQROUND] is ProcessorStep.GPTQ
    assert EXPORTED_QUANT_METHOD_NAMES["vqround"] == "gptq"


# ---------------------------------------------------------------------------
# Rectified sigmoid and vector-quantized rounding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rectified_sigmoid_roundtrip_and_clipping(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    residual = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=device, dtype=torch.float32)
    alpha = inverse_rectified_sigmoid(residual)
    restored = rectified_sigmoid(alpha)
    torch.testing.assert_close(restored, residual, rtol=1e-6, atol=1e-6)

    far = torch.tensor([-100.0, 0.0, 100.0], device=device)
    clipped = rectified_sigmoid(far)
    assert float(clipped[0]) == pytest.approx(0.0)
    assert float(clipped[1]) == pytest.approx(0.5)
    assert float(clipped[2]) == pytest.approx(1.0)


def test_kmeans_centroids_matches_bruteforce_fixed_point():
    vectors = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]], dtype=torch.float32
    )
    centers, labels = kmeans_centroids(vectors, codebook_size=2, iters=8)
    expected_labels = _ref_kmeans_step(vectors, centers)
    assert torch.equal(labels.cpu(), expected_labels)
    for cluster in range(2):
        members = vectors[labels == cluster]
        assert members.numel() > 0
        torch.testing.assert_close(
            centers[cluster].double(),
            members.double().mean(dim=0),
            rtol=0,
            atol=1e-6,
        )
    assert centers.shape == (2, 2) and labels.shape == (4,)


def test_nearest_centroid_labels_do_not_save_distance_tiles_for_backward():
    vectors = torch.tensor([[0.0, 1.0], [3.0, 2.0], [1.0, 1.0]], requires_grad=True)
    centers = torch.tensor([[0.0, 1.0], [2.0, 1.0]], requires_grad=True)
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tensor.shape)
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        labels = nearest_centroid_labels(vectors, centers, chunk_elements=4)
    assert labels.tolist() == [0, 1, 0]
    assert not saved_shapes


def test_kmeans_centroids_labels_match_returned_centers_after_one_step():
    vectors = torch.tensor([[0.0, 0.0], [0.0, 10.0], [1.0, 0.0]])
    centers, labels = kmeans_centroids(vectors, codebook_size=2, iters=1)
    expected = _ref_kmeans_step(vectors, centers)
    assert torch.equal(labels.cpu(), expected)


def test_kmeans_centroids_initialization_and_determinism():
    torch.manual_seed(11)
    vectors = torch.randn(17, 3, dtype=torch.float32)
    first = kmeans_centroids(vectors, codebook_size=5, iters=4)
    second = kmeans_centroids(vectors, codebook_size=5, iters=4)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("chunk_elements", [1, 64])
@pytest.mark.parametrize("codebook_size", [1, 2])
def test_kmeans_centroid_mean_keeps_rounding_sign_after_cancellation(device, chunk_elements, codebook_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    vectors = torch.tensor([[-2.0, 0.0], [-2.0**-24, 0.0], [2.0, 0.0], [0.0, 10.0]], device=device)
    centers, _ = kmeans_centroids(vectors, codebook_size=codebook_size, iters=1, chunk_elements=chunk_elements)
    first_cluster = vectors if codebook_size == 1 else vectors[:3]
    expected = first_cluster.double().mean(dim=0, keepdim=True).float()
    if codebook_size == 2:
        expected = torch.cat((expected, vectors[3:]))
    torch.testing.assert_close(centers, expected, rtol=0, atol=0)
    assert not harden_rounding(centers)[0, 0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nearest_centroid_labels_breaks_ties_by_lowest_index(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    centers = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], device=device)
    vectors = torch.tensor([[1.0, 0.0], [0.0, 0.0], [2.0, 0.0]], device=device)
    labels = nearest_centroid_labels(vectors, centers)
    # The first vector is equidistant to every center: lowest index wins.
    assert labels.tolist() == [0, 0, 1]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("scale", [1e20, 1e-30, torch.finfo(torch.float32).max / 2, 2.0**-149])
def test_nearest_centroid_labels_extreme_fp32_distances(device, scale):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    centers = torch.tensor([[0, 2 * scale], [0, scale], [0, -scale]], dtype=torch.float32)
    vectors = torch.tensor([[0, 0], [0, -scale]], dtype=torch.float32)
    expected = _ref_kmeans_step(vectors, centers)
    assert expected.tolist() == [1, 2]
    labels = nearest_centroid_labels(vectors.to(device), centers.to(device), chunk_elements=3)
    assert torch.equal(labels.cpu(), expected)


def test_nearest_centroid_labels_bounds_widened_vector_tiles():
    vectors = torch.arange(15, dtype=torch.float32).unsqueeze(1).expand(-1, 9)
    centers = vectors[[0, -1]]
    chunk_elements = 48

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        labels = nearest_centroid_labels(vectors, centers, chunk_elements=chunk_elements)

    assert torch.equal(labels, _ref_kmeans_step(vectors, centers))
    budget_bytes = chunk_elements * vectors.element_size()
    assert max(event.cpu_memory_usage for event in profile.events() if event.name == "aten::_to_copy") <= budget_bytes


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nearest_centroid_labels_preserve_exact_matches_and_real_ties(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    low = 1.0
    high = 1.0 + 2**-17
    vectors = torch.tensor([[high], [(low + high) / 2]], device=device)
    for endpoints, expected in (([low, high], [1, 0]), ([high, low], [0, 0])):
        centers = torch.tensor(endpoints, device=device).unsqueeze(1)
        assert nearest_centroid_labels(vectors, centers).tolist() == expected


def test_vqround_inverse_sigmoid_preserves_finite_endpoint_near_one():
    residual = torch.tensor([0.0, 0.5, 1.0])
    zeta = 1.0 + 2**-40
    encoded = inverse_rectified_sigmoid(residual, gamma=-0.1, zeta=zeta)
    expected = _ref_inverse_rectified_sigmoid(residual, gamma=-0.1, zeta=zeta)
    torch.testing.assert_close(encoded.double(), expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_kmeans_centroids_tie_and_device_parity(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    vectors = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=torch.float32, device=device
    )
    cpu_centers, cpu_labels = kmeans_centroids(vectors.cpu(), codebook_size=2, iters=6)
    centers, labels = kmeans_centroids(vectors, codebook_size=2, iters=6)
    torch.testing.assert_close(centers.cpu(), cpu_centers, rtol=0, atol=1e-6)
    assert torch.equal(labels.cpu(), cpu_labels)
    assert labels[1].item() == 0


@pytest.mark.parametrize(
    "vectors,kwargs",
    [
        (torch.zeros(2, 3), {"codebook_size": 3, "iters": 2}),
        (torch.zeros(4, 3), {"codebook_size": 0, "iters": 2}),
        (torch.zeros(4, 3), {"codebook_size": 2, "iters": 0}),
        (torch.tensor([[0.0, float("nan")]]), {"codebook_size": 1, "iters": 1}),
        (torch.zeros(0, 3), {"codebook_size": 1, "iters": 1}),
        (torch.zeros(4), {"codebook_size": 1, "iters": 1}),
    ],
)
def test_kmeans_centroids_rejects_invalid_inputs(vectors, kwargs):
    with pytest.raises(ValueError):
        kmeans_centroids(vectors, **kwargs)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_vqround_half_tie_hardens_up(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    half = torch.tensor(0.5, dtype=dtype, device=device)
    residual = torch.stack((half.nextafter(half - 1), half, half.nextafter(half + 1)))
    result = vector_quantize_rounding(
        residual, vector_dim=3, codebook_size=1, kmeans_iters=1
    )
    assert harden_rounding(result.alpha).tolist() == [0, 1, 1]


def test_vector_quantize_rounding_preserves_shape_and_padding():
    residual = torch.tensor([[0.0, 0.5, 1.0], [0.25, 0.75, 0.4]], dtype=torch.float32)
    result = vector_quantize_rounding(
        residual, vector_dim=4, codebook_size=2, kmeans_iters=4
    )
    assert result.alpha.shape == residual.shape
    assert result.centers.shape[0] == 2
    assert result.centers.shape[1] == 4
    assert result.labels.numel() == math.ceil(residual.numel() / 4)
    # Residual 0 maps below alpha=0, residual 1 maps above it, 0.5 exactly to 0.
    assert float(result.alpha[0, 0]) < 0.0
    assert float(result.alpha[0, 2]) > 0.0
    assert float(result.alpha[0, 1]) == pytest.approx(0.0, abs=1e-6)


def test_vector_quantize_rounding_rejects_k_larger_than_vectors():
    residual = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        vector_quantize_rounding(
            residual, vector_dim=4, codebook_size=3, kmeans_iters=1
        )


def test_harden_rounding_zero_rounds_up_and_saturation():
    alpha = torch.tensor([-1.0, -1e-7, 0.0, 1e-7, 1.0])
    hard = harden_rounding(alpha)
    assert hard.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_assemble_and_decode_codes_clamp_to_grid_bounds():
    rows, columns = 2, 3
    grid = _fixed_grid(rows, columns, scale_value=0.5, zero_value=2.0, maxq=7, lo=1, hi=5)
    base = torch.tensor([[-5.0, 0.0, 10.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    rounding = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.5, 1.0]], dtype=torch.float32)
    codes = assemble_codes(base, rounding, [grid])
    assert float(codes.min()) >= 1.0 and float(codes.max()) <= 5.0
    assert torch.equal(codes[0], torch.tensor([1.0, 3.0, 5.0]))
    decoded = decode_codes(codes, [grid])
    torch.testing.assert_close(decoded, 0.5 * (codes - 2.0), rtol=0, atol=1e-7)


# ---------------------------------------------------------------------------
# Hessian-aware and ordinary residual initialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_hessian_residual_init_matches_fp64_oracle(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    torch.manual_seed(17)
    rows, columns = 3, 6
    weight = torch.randn(rows, columns, dtype=torch.float64) * 0.7
    x = torch.randn(11, columns, dtype=torch.float64)
    hessian = x.t() @ x + 0.7 * torch.eye(columns, dtype=torch.float64)
    factor = _upper_inverse_factor(hessian, damp_percent=0.1)
    scale = torch.tensor([0.3, 0.4, 0.5], dtype=torch.float64)

    grid = _grid(
        0, columns, scale=scale, zero=torch.tensor([2.0, 1.0, 3.0], dtype=torch.float64),
        maxq=7,
    )
    expected_base, expected_residual = _ref_hessian_residual_init(
        weight, factor, scale, grid.zero, maxq=7
    )
    actual_base, actual_residual = hessian_residual_init(
        weight.to(device).float(),
        factor.to(device).float(),
        [VQRoundGrid(
            start=0, end=columns,
            scale=scale.float().to(device),
            zero=torch.tensor([2.0, 1.0, 3.0]).to(device),
            maxq=7,
        )],
        blocksize=2,
    )
    torch.testing.assert_close(
        actual_base.cpu().double(), expected_base, rtol=1e-6, atol=1e-5
    )
    torch.testing.assert_close(
        actual_residual.cpu().double(), expected_residual, rtol=1e-5, atol=1e-5
    )


def test_hessian_residual_init_block_boundaries_agree():
    torch.manual_seed(23)
    rows, columns = 4, 9
    weight = torch.randn(rows, columns) * 0.8
    x = torch.randn(20, columns)
    hessian = x.t() @ x + 0.2 * torch.eye(columns)
    factor = _upper_inverse_factor(hessian, 0.05).float()
    grid = _grid(
        0,
        columns,
        scale=torch.full((rows,), 0.25),
        zero=torch.full((rows,), 3.0),
        maxq=15,
    )
    base1, res1 = hessian_residual_init(weight, factor, [grid], blocksize=1)
    base3, res3 = hessian_residual_init(weight, factor, [grid], blocksize=3)
    base9, res9 = hessian_residual_init(weight, factor, [grid], blocksize=9)
    for base in (base3, base9):
        assert torch.equal(base, base1)
    for residual in (res3, res9):
        torch.testing.assert_close(residual, res1, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("blocksize", [1, 4, 9])
def test_hessian_residual_init_is_scale_invariant(device, blocksize):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    torch.manual_seed(53)
    rows, columns = 4, 9
    weight = torch.randn(rows, columns, dtype=torch.float64) * 0.8
    x = torch.randn(17, columns, dtype=torch.float64)
    hessian = x.t() @ x + 0.3 * torch.eye(columns, dtype=torch.float64)
    factor = _upper_inverse_factor(hessian, 0.1).float().to(device)
    scale = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    zero = torch.tensor([2.0, 1.0, 3.0, 0.0], dtype=torch.float64)
    factor_scale = 10.0

    base1, res1 = hessian_residual_init(
        weight.float().to(device),
        factor,
        [
            VQRoundGrid(
                start=0,
                end=columns,
                scale=scale.float().to(device),
                zero=zero.float().to(device),
                maxq=7,
            )
        ],
        blocksize=blocksize,
    )
    base10, res10 = hessian_residual_init(
        (weight * factor_scale).float().to(device),
        factor,
        [
            VQRoundGrid(
                start=0,
                end=columns,
                scale=(scale * factor_scale).float().to(device),
                zero=zero.float().to(device),
                maxq=7,
            )
        ],
        blocksize=blocksize,
    )
    torch.testing.assert_close(base10, base1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(res10, res1, rtol=1e-5, atol=1e-5)


def test_rtn_residual_init_is_floor_and_clamped_fraction():
    weight = torch.tensor([[-0.7, 0.0, 1.9], [2.1, -3.2, 0.4]], dtype=torch.float32)
    scale = torch.tensor([0.5, 0.5], dtype=torch.float32)
    zero = torch.tensor([4.0, 4.0], dtype=torch.float32)

    def column_grid(start, end):
        return VQRoundGrid(
            start=start,
            end=end,
            scale=scale,
            zero=zero,
            maxq=7,
        )

    grids = [column_grid(0, 1), column_grid(1, 2), column_grid(2, 3)]
    base, residual = rtn_residual_init(weight, grids)
    expected_u = weight / scale.unsqueeze(1)
    expected_base = torch.floor(expected_u)
    assert torch.equal(base, expected_base)
    assert float(residual.min()) >= 0.0
    assert float(residual.max()) <= 1.0
    torch.testing.assert_close(residual, expected_u - expected_base, rtol=0, atol=1e-7)


# ---------------------------------------------------------------------------
# Solver integration and packing contract
# ---------------------------------------------------------------------------


def _run_vqround(weight, x, qcfg):
    layer = _make_layer(weight)
    solver = VQRound(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    return solver, solver.quantize()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("block_size", [1, 2])
def test_vqround_solver_codes_are_scale_invariant(device, block_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    weight = torch.tensor([[39 / 128, -77 / 256]], device=device)
    factor = torch.tensor([[0.5, 0.25], [0.0, 2.0]], device=device)
    # The first quotient is 2 + 7/16. Its weight-space feedback subtracts
    # 7/256 from the next weight, making the second quotient -2 + 11/16.
    # The corrected residuals are 0 and 27/32. With one shared centroid and
    # symmetric sigmoid bounds, their mean logit is negative, so both round down.
    expected_codes = torch.tensor([[4.0, 1.0]], device=device)
    expected_weight = torch.tensor([[0.25, -0.5]], device=device)
    for multiplier in (1.0, 4.0):
        grids = [
            _grid(
                0, 1,
                scale=torch.tensor([0.125 * multiplier], device=device),
                zero=torch.tensor([2.0], device=device),
                maxq=7,
            ),
            _grid(
                1, 2,
                scale=torch.tensor([0.25 * multiplier], device=device),
                zero=torch.tensor([3.0], device=device),
                maxq=7,
            ),
        ]
        result = vqround_solve(
            weight * multiplier,
            grids=grids,
            factor=factor,
            block_size=block_size,
            vector_dim=1,
            codebook_size=1,
            kmeans_iters=4,
        )
        torch.testing.assert_close(result.codes, expected_codes, rtol=0, atol=0)
        torch.testing.assert_close(result.quantized, expected_weight * multiplier, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_vqround_solver_uses_configured_devices():
    torch.manual_seed(29)
    weight = torch.randn(8, 16, device="cuda") * 0.5
    x = torch.randn(32, 16, device="cuda")
    qcfg = VQRoundConfig(
        bits=4,
        group_size=8,
        sym=False,
        vector_dim=4,
        codebook_size=16,
        kmeans_iters=4,
        offload=OffloadConfig(enabled=False),
    )
    _, result = _run_vqround(weight, x, qcfg)
    quantized, scale, zero, g_idx, duration, avg_loss, damp, nsamples = result
    assert quantized.device.type == "cuda"
    assert math.isfinite(float(avg_loss))
    assert nsamples == 32
    assert torch.isfinite(quantized).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_vqround_solver_cpu_and_cuda_agree():
    torch.manual_seed(31)
    weight = torch.randn(6, 8, dtype=torch.float32) * 0.5
    x = torch.randn(16, 8, dtype=torch.float32)

    qcfg = VQRoundConfig(
        bits=4,
        group_size=4,
        sym=False,
        vector_dim=2,
        codebook_size=4,
        kmeans_iters=5,
        desc_act=True,
        offload=OffloadConfig(enabled=False),
    )
    _, cpu_result = _run_vqround(weight, x, qcfg)
    _, gpu_result = _run_vqround(weight.cuda(), x.cuda(), qcfg)
    for cpu_tensor, gpu_tensor in zip(cpu_result[:4], gpu_result[:4]):
        torch.testing.assert_close(
            gpu_tensor.cpu().to(cpu_tensor.dtype),
            cpu_tensor,
            rtol=1e-5,
            atol=1e-5,
        )
    assert cpu_result[5] == pytest.approx(gpu_result[5], rel=1e-5, abs=1e-6)


def test_vqround_solver_output_satisfies_gptq_packing_contract():
    torch.manual_seed(37)
    weight = torch.randn(8, 12, dtype=torch.float32) * 0.6
    x = torch.randn(20, 12, dtype=torch.float32)

    qcfg = VQRoundConfig(
        bits=4,
        group_size=4,
        sym=False,
        vector_dim=2,
        codebook_size=4,
        kmeans_iters=5,
        desc_act=True,
        offload=OffloadConfig(enabled=False),
    )
    solver, result = _run_vqround(weight, x, qcfg)
    quantized, scale, zero, g_idx, duration, avg_loss, damp, nsamples = result
    assert quantized.shape == weight.shape
    assert scale.shape == (8, 3) and zero.shape == (8, 3)
    assert g_idx.shape == (12,) and g_idx.dtype == torch.int32
    assert set(g_idx.tolist()) == {0, 1, 2}
    assert math.isfinite(float(avg_loss))
    assert nsamples == 20
    assert damp == pytest.approx(0.01)
    # The packer recovers codes from the returned reconstruction.
    group_for_column = g_idx.long()
    column_scale = scale[:, group_for_column]
    column_zero = zero[:, group_for_column]
    codes = torch.round(quantized / column_scale) + column_zero
    assert float(codes.min()) >= 0.0
    assert float(codes.max()) <= 15.0
    torch.testing.assert_close(
        quantized, column_scale * (codes - column_zero), rtol=1e-5, atol=1e-4
    )
    assert not hasattr(solver, "codebook")
    assert not hasattr(solver, "labels")


def test_vqround_grouped_columns_map_to_group_grids():
    torch.manual_seed(39)
    weight = torch.randn(6, 8) * 0.5
    x = torch.randn(24, 8)
    qcfg = VQRoundConfig(
        bits=4,
        group_size=4,
        sym=False,
        vector_dim=2,
        codebook_size=4,
        kmeans_iters=4,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    _, result = _run_vqround(weight, x, qcfg)
    quantized, scale, zero, g_idx = result[:4]
    assert scale.shape == (6, 2)
    assert zero.shape == (6, 2)
    assert g_idx.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]

    for column in range(8):
        group = int(g_idx[column].item())
        col_scale = scale[:, group : group + 1]
        col_zero = zero[:, group : group + 1]
        col_weight = quantized[:, column : column + 1]
        codes = torch.round(col_weight / col_scale) + col_zero
        assert float(codes.min()) >= 0.0
        assert float(codes.max()) <= 15.0
        torch.testing.assert_close(
            col_weight, col_scale * (codes - col_zero), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize(("device", "tied"), [("cpu", False), ("cpu", True), ("cuda", True)])
def test_vqround_desc_act_restores_g_idx_and_columns(device, tied):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")

    torch.manual_seed(53)
    weight = torch.randn(4, 8) * 0.5
    if tied:
        x = torch.diag(torch.tensor([1.0, 2.0] * 4))
        expected_g_idx = torch.tensor([1, 0] * 4, dtype=torch.int32)
    else:
        x = torch.randn(24, 8)
        x[:, 0] *= 8.0
        x[:, 5] *= 4.0
        column_order = sorted(
            range(x.shape[1]), key=lambda col: -x[:, col].square().sum().item()
        )
        expected_g_idx = torch.empty(8, dtype=torch.int32)
        expected_g_idx[column_order] = torch.arange(8, dtype=torch.int32) // 4
    qcfg = VQRoundConfig(
        bits=4,
        group_size=4,
        sym=False,
        desc_act=True,
        vector_dim=2,
        codebook_size=4,
        kmeans_iters=4,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    _, result = _run_vqround(weight.to(device), x.to(device), qcfg)
    quantized, scale, zero, g_idx = result[:4]

    assert torch.equal(g_idx.cpu(), expected_g_idx)
    for column, group in enumerate(expected_g_idx.tolist()):
        col_scale = scale[:, group : group + 1]
        col_zero = zero[:, group : group + 1]
        col_weight = quantized[:, column : column + 1]
        codes = torch.round(col_weight / col_scale) + col_zero
        torch.testing.assert_close(
            col_weight, col_scale * (codes - col_zero), rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize("desc_act", [False, True])
def test_vqround_loss_matches_projection_on_observed_columns(desc_act):
    weight = torch.tensor([[-1.0, 0.8, 2.0, 0.3], [0.4, -0.5, 0.8, -1.2]])
    x = torch.tensor([[1.0, 0.0, 2.0, 1.0], [3.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 2.0]])
    config = VQRoundConfig(
        bits=3, desc_act=desc_act, vector_dim=1, codebook_size=1, kmeans_iters=2,
        rounding_gamma=-2.0, offload=OffloadConfig(enabled=False),
    )
    _, result = _run_vqround(weight, x, config)
    quantized, _, _, _, _, loss, _, samples = result

    # This rounding policy produces nonzero values on the unobserved column.
    # Neither those values nor the factorization placeholder affect X @ W.T.
    assert (quantized[:, 1] != 0).all()
    error = x.double() @ (weight.double() - quantized.double()).T
    assert loss == pytest.approx(error.square().sum().item() / samples, rel=1e-6)


def test_vqround_nonfinite_residual_uses_rtn_fallback(monkeypatch):
    weight = torch.tensor([[-1.0, 0.7, 2.0, 0.3], [0.4, -0.5, 0.8, -1.2]])
    x = torch.eye(4)
    config = VQRoundConfig(
        bits=3, vector_dim=2, codebook_size=2, kmeans_iters=2, offload=OffloadConfig(enabled=False),
    )
    _, healthy = _run_vqround(weight, x, config)
    assert math.isfinite(healthy[5])

    solver = VQRound(_make_layer(weight), qcfg=config)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)

    def invalid_factor(hessian):
        factor = torch.eye(hessian.shape[0], device=hessian.device)
        factor[1, 1] = 0.0
        return factor, config.damp_percent

    monkeypatch.setattr(solver, "hessian_inverse", invalid_factor)
    result = solver.quantize(blocksize=2)
    assert result[5].startswith("fallback(rtn)")
    for tensor in result[:3]:
        assert torch.isfinite(tensor).all()
    assert solver.H is None
    assert torch.equal(solver.take_replay_pack().replay, result[0])


def test_vqround_solver_matches_unpadded_tensor_parallel_columns():
    torch.manual_seed(59)
    weight = torch.tensor([[-1.0, 0.0, 0.5, 1.0], [-0.4, 0.3, -0.2, 0.8]])
    x = torch.randn(16, 4)
    qcfg = VQRoundConfig(
        bits=4,
        group_size=-1,
        sym=False,
        vector_dim=2,
        codebook_size=4,
        kmeans_iters=4,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    _, expected = _run_vqround(weight, x, qcfg)

    layer = _make_layer(weight)
    layer._tp_pad_info = {"pad_cols": 4}
    solver = VQRound(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    actual = solver.quantize()

    for observed, reference in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    assert actual[5] == expected[5]


def test_vqround_solver_ignores_ambient_autocast():
    torch.manual_seed(61)
    weight = torch.tensor([[0.13, -0.38, 1.07, 0.57], [0.52, 0.23, -0.91, 0.75]])
    x = torch.tensor(
        [[1.0, 0.7, 0.0, 0.35], [0.4, -0.2, 1.0, 0.81], [0.4, 0.1, 0.2, -0.62]]
    )
    qcfg = VQRoundConfig(
        bits=3,
        group_size=2,
        sym=False,
        vector_dim=2,
        codebook_size=4,
        kmeans_iters=4,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    _, expected = _run_vqround(weight, x, qcfg)

    layer = _make_layer(weight)
    solver = VQRound(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = solver.quantize()

    for observed, reference in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    assert actual[5] == expected[5]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("desc_act", [False, True])
def test_vqround_oom_retry_preserves_dead_column_neutralization(monkeypatch, desc_act):
    torch.manual_seed(67)
    weight = torch.randn(3, 8)
    x = torch.randn(16, 8)
    x[:, 3] = 0.0
    qcfg = VQRoundConfig(
        bits=4,
        group_size=4,
        sym=False,
        desc_act=desc_act,
        vector_dim=2,
        codebook_size=4,
        kmeans_iters=4,
        damp_percent=0.1,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    _, expected = _run_vqround(weight, x, qcfg)

    layer = _make_layer(weight.cuda())
    solver = VQRound(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x.cuda(), None)

    calls = []
    solve = vqround_mod.vqround_solve

    def fail_once(*args, **kwargs):
        calls.append(args[0].device.type)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("injected allocation failure")
        return solve(*args, **kwargs)

    monkeypatch.setattr(vqround_mod, "vqround_solve", fail_once)
    actual = solver.quantize()
    assert calls == ["cuda", "cpu"]
    for observed, reference in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(
            observed.cpu().to(reference.dtype), reference, rtol=1e-5, atol=1e-5
        )
    assert actual[5] == pytest.approx(expected[5], rel=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_vqround_solver_retries_only_allocation_failures(monkeypatch):
    torch.manual_seed(41)
    weight = torch.randn(3, 8)
    x = torch.randn(16, 8)
    qcfg = VQRoundConfig(
        bits=4,
        group_size=4,
        vector_dim=2,
        codebook_size=4,
        kmeans_iters=2,
        damp_percent=0.1,
        offload=OffloadConfig(enabled=False),
    )
    _, expected = _run_vqround(weight, x, qcfg)
    layer = _make_layer(weight.cuda())
    solver = VQRound(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x.cuda(), None)

    calls = []
    solve = vqround_mod.vqround_solve

    def fail_once(*args, **kwargs):
        calls.append(args[0].device.type)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("injected allocation failure")
        return solve(*args, **kwargs)

    monkeypatch.setattr(vqround_mod, "vqround_solve", fail_once)
    actual = solver.quantize()
    assert calls == ["cuda", "cpu"]
    assert actual[0].device == layer.weight.device
    for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
        torch.testing.assert_close(
            actual_tensor.cpu(), expected_tensor, rtol=1e-5, atol=1e-5
        )
    assert actual[5] == pytest.approx(expected[5], rel=1e-5)
    assert solver.H is None


def test_vqround_solver_rejects_non_vqround_config():
    layer = _make_layer(torch.randn(4, 8))
    from gptqmodel.quantization.config import GPTQConfig

    with pytest.raises(ValueError):
        VQRound(layer, GPTQConfig(bits=4, group_size=-1, offload=OffloadConfig(enabled=False)))


def test_vqround_rtn_initialization_and_k_equal_to_vectors_hardening():
    """With K == L the codebook is the identity, so rounding is R >= 0.5."""

    torch.manual_seed(43)
    rows, columns = 4, 8
    weight = torch.randn(rows, columns, dtype=torch.float32) * 0.4
    x = torch.randn(12, columns, dtype=torch.float32)

    qcfg = VQRoundConfig(
        bits=4,
        group_size=-1,
        sym=False,
        vector_dim=4,
        codebook_size=(rows * columns) // 4,
        kmeans_iters=3,
        initialization="rtn",
        offload=OffloadConfig(enabled=False),
    )
    _, result = _run_vqround(weight, x, qcfg)
    quantized, scale, zero = result[0], result[1], result[2]
    assert scale.shape == (rows, 1)
    # The solver fits the grid on the weight, then rounds from residual >= 0.5.
    grid = _grid(
        0,
        columns,
        scale=scale.reshape(rows),
        zero=zero.reshape(rows),
        maxq=15,
    )
    base, residual = rtn_residual_init(weight, [grid])
    rounding = (residual >= 0.5).float()
    expected_codes = assemble_codes(base, rounding, [grid])
    expected = decode_codes(expected_codes, [grid])
    torch.testing.assert_close(quantized, expected, rtol=1e-5, atol=1e-5)
