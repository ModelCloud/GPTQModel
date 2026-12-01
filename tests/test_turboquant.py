# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the clean-room TurboQuant KV-cache quantizer.

The expected values come from the paper's closed forms and from independent
quadrature/linear-algebra oracles, not from the implementation's own helpers.
"""

import dataclasses
import math

import pytest
import torch
from transformers import DynamicCache, LlamaConfig

from gptqmodel.utils.turboquant import (
    TurboQuantConfig,
    TurboQuantDynamicCache,
    TurboQuantLayer,
    _beta_pdf,
    _dequantize_mse,
    _dequantize_prod,
    _hadamard,
    _lloyd_max_centroids,
    _pack_codes,
    _qjl_inverse,
    _qjl_project,
    _quantize_mse,
    _quantize_prod,
    _rotate,
    _sign_values,
    _unpack_codes,
    _unrotate,
    make_turboquant_cache,
)


# Classic Lloyd-Max MSE constants for a unit-variance Gaussian.  The paper's
# coordinate distribution converges to it as the dimension grows; the paper
# prints the same sequence rounded to 0.36, 0.117, 0.03 and 0.009.
_GAUSSIAN_LLOYD_MSE = (0.3634, 0.1175, 0.03454, 0.009497)


def _beta_density(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Independent Beta(d) coordinate density on [-1, 1]."""

    coefficient = math.exp(
        math.lgamma(dim / 2.0)
        - 0.5 * math.log(math.pi)
        - math.lgamma((dim - 1) / 2.0)
    )
    return coefficient * (1.0 - x.square()).clamp_min(0.0).pow((dim - 3) / 2.0)


def _dense_hadamard(dim: int) -> torch.Tensor:
    """Recursive Sylvester construction, independent of ``_hadamard``."""

    matrix = torch.ones(1, 1, dtype=torch.float64)
    while matrix.shape[0] < dim:
        matrix = torch.cat(
            (
                torch.cat((matrix, matrix), dim=1),
                torch.cat((matrix, -matrix), dim=1),
            ),
            dim=0,
        )
    assert matrix.shape == (dim, dim)
    return matrix


def _config(**overrides) -> LlamaConfig:
    values = {
        "vocab_size": 32,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "max_position_embeddings": 64,
    }
    values.update(overrides)
    return LlamaConfig(**values)


def _states(batch=2, heads=2, length=10, dim=64, dtype=torch.float32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    shape = (batch, heads, length, dim)
    return (
        torch.randn(shape, generator=generator, dtype=dtype),
        torch.randn(shape, generator=generator, dtype=dtype),
    )


def _make_cache(config=None, key_bits=4, value_bits=3):
    return make_turboquant_cache(
        config or _config(),
        TurboQuantConfig(key_bits=key_bits, value_bits=value_bits),
    )


def _materialize(cache, key, value, layer=0):
    return cache.update(key, value, layer)


def test_config_defaults_and_validation():
    config = TurboQuantConfig()
    assert (config.key_bits, config.value_bits) == (4, 4)
    assert config.use_qjl is True
    assert config.seed == 0
    assert config.codebook == "beta"
    assert TurboQuantConfig(codebook=" Gaussian ").codebook == "gaussian"

    with pytest.raises(TypeError):
        TurboQuantConfig(key_bits=True)
    with pytest.raises(TypeError):
        TurboQuantConfig(key_bits=4.0)
    with pytest.raises(ValueError):
        TurboQuantConfig(key_bits=1)
    with pytest.raises(ValueError):
        TurboQuantConfig(value_bits=5)
    with pytest.raises(TypeError):
        TurboQuantConfig(use_qjl=1)
    with pytest.raises(TypeError):
        TurboQuantConfig(seed=1.5)
    with pytest.raises(ValueError):
        TurboQuantConfig(codebook="uniform")
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.key_bits = 3


def test_codebook_matches_paper_closed_forms():
    dim = 128
    positive, _ = _lloyd_max_centroids(dim, 1, "beta")
    assert len(positive) == 2
    # The paper's moderate-dimension approximation is +-sqrt(2/pi)/sqrt(d).
    assert positive[1] == pytest.approx(math.sqrt(2.0 / math.pi) / math.sqrt(dim), rel=5e-3)

    centroids, bounds = _lloyd_max_centroids(dim, 2, "beta")
    # {+-0.453/sqrt(d), +-1.51/sqrt(d)} in the paper.
    assert centroids[2] == pytest.approx(0.453 / math.sqrt(dim), rel=1e-2)
    assert centroids[3] == pytest.approx(1.51 / math.sqrt(dim), rel=1e-2)
    assert centroids[0] == -centroids[3]
    assert centroids[1] == -centroids[2]
    assert bounds[0] == pytest.approx((centroids[0] + centroids[1]) / 2.0)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_codebook_is_a_lloyd_max_fixed_point(bits):
    dim = 128
    centroids, bounds = _lloyd_max_centroids(dim, bits, "beta")
    levels = 1 << bits
    assert len(centroids) == levels
    assert len(bounds) == levels - 1
    assert list(centroids) == sorted(centroids)
    for index in range(levels):
        assert centroids[index] == pytest.approx(-centroids[levels - 1 - index], abs=1e-12)

    grid = torch.linspace(-1.0, 1.0, 200_001, dtype=torch.float64)
    density = _beta_density(grid, dim)
    edges = torch.tensor([-1.0, *bounds, 1.0], dtype=torch.float64)
    total_mass = torch.trapezoid(density, grid)
    assert float(total_mass) == pytest.approx(1.0, abs=1e-9)

    distortion = 0.0
    for index, centroid in enumerate(centroids):
        left, right = float(edges[index]), float(edges[index + 1])
        cell = (grid >= left) & (grid <= right)
        cell_x = grid[cell]
        cell_pdf = density[cell]
        mass = torch.trapezoid(cell_pdf, cell_x)
        moment = torch.trapezoid(cell_x * cell_pdf, cell_x)
        # Every centroid is the conditional mean of its Voronoi cell.
        assert float(moment / mass) == pytest.approx(centroid, abs=1e-5)
        distortion += float(torch.trapezoid((cell_x - centroid).square() * cell_pdf, cell_x))

    # D_mse = d * C(f_X, b), close to the Gaussian Lloyd-Max constants.
    assert dim * distortion == pytest.approx(_GAUSSIAN_LLOYD_MSE[bits - 1], rel=0.03)


def test_hadamard_matches_dense_oracle():
    generator = torch.Generator().manual_seed(7)
    for dim in (8, 16, 32):
        x = torch.randn(3, 5, dim, generator=generator)
        expected = x.double() @ _dense_hadamard(dim).t()
        actual = _hadamard(x)
        assert actual.dtype == torch.float32
        assert torch.allclose(actual.double(), expected, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError):
        _hadamard(torch.randn(4, 12))


def test_rotation_and_qjl_are_orthogonal():
    dim = 32
    generator = torch.Generator().manual_seed(11)
    signs = torch.tensor(_sign_values(dim, 3), dtype=torch.float32)
    x = torch.randn(4, 3, dim, generator=generator)
    y = torch.randn(4, 3, dim, generator=generator)

    rotated = _rotate(x, signs)
    assert torch.allclose(_unrotate(rotated, signs), x, atol=1e-5, rtol=1e-5)
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert torch.allclose(
        (rotated * _rotate(y, signs)).sum(-1), (x * y).sum(-1), atol=1e-4, rtol=1e-4
    )

    # The unnormalized QJL sketch is H D, so its inverse is D H and the pair
    # composes to ``dim`` times the identity.
    assert torch.allclose(_qjl_inverse(_qjl_project(x, signs), signs), dim * x, atol=1e-4)
    assert torch.allclose(
        (x * _qjl_project(y, signs)).sum(-1),
        (_qjl_inverse(x, signs) * y).sum(-1),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [0, 1, 7, 8, 9, 16, 17, 31, 32, 65])
def test_pack_unpack_roundtrip(bits, width):
    generator = torch.Generator().manual_seed(bits * 100 + width)
    codes = torch.randint(0, 1 << bits, (2, 3, width), generator=generator, dtype=torch.int64)
    packed = _pack_codes(codes, bits)
    assert packed.dtype == torch.uint8
    # Codes are padded to a whole eight-code group before packing.
    assert packed.shape[-1] == ((width + 7) // 8) * bits
    unpacked = _unpack_codes(packed, bits, width)
    assert torch.equal(unpacked, codes)

    if width:
        endpoints = torch.tensor(
            [[0] * width, [(1 << bits) - 1] * width], dtype=torch.int64
        )
        assert torch.equal(_unpack_codes(_pack_codes(endpoints, bits), bits, width), endpoints)


def test_packed_byte_layout():
    # Eight 3-bit codes form one little-endian 24-bit group.
    codes = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0]], dtype=torch.int64)
    assert _pack_codes(codes, 3).tolist() == [[0xD1, 0x58, 0x1F]]
    # Eight 1-bit signs pack into one byte, least significant bit first.
    signs = torch.tensor([[1, 0, 1, 0, 0, 0, 1, 0]], dtype=torch.int64)
    assert _pack_codes(signs, 1).tolist() == [[0x45]]
    assert _pack_codes(torch.zeros(1, 9, dtype=torch.int64), 2).tolist() == [[0, 0, 0, 0]]


def test_mse_quantizer_matches_nearest_centroid():
    dim = 64
    bits = 3
    generator = torch.Generator().manual_seed(19)
    x = torch.randn(4, 3, dim, generator=generator)
    centroids, bounds = _lloyd_max_centroids(dim, bits, "beta")
    signs = torch.tensor(_sign_values(dim, 0), dtype=torch.float32)
    indices, norm, reconstruction = _quantize_mse(
        x, bits, torch.tensor(centroids), torch.tensor(bounds), signs
    )

    unit = x / x.norm(dim=-1, keepdim=True)
    rotated = (unit * signs) @ _dense_hadamard(dim).float().t() / math.sqrt(dim)
    expected = (rotated.unsqueeze(-1) - torch.tensor(centroids)).abs().argmin(dim=-1)
    assert torch.equal(indices, expected)
    assert torch.allclose(norm, x.norm(dim=-1), atol=1e-6)

    dequantized = _dequantize_mse(indices, norm, torch.tensor(centroids), signs)
    assert torch.allclose(dequantized, reconstruction * norm.unsqueeze(-1), atol=1e-6)
    assert torch.allclose(dequantized.norm(dim=-1), norm, rtol=0.1, atol=1e-5)

    zeros = torch.zeros(2, dim)
    zero_indices, zero_norm, zero_reconstruction = _quantize_mse(
        zeros, bits, torch.tensor(centroids), torch.tensor(bounds), signs
    )
    assert torch.equal(zero_norm, torch.zeros(2))
    assert torch.count_nonzero(_dequantize_mse(zero_indices, zero_norm, torch.tensor(centroids), signs)) == 0


@pytest.mark.parametrize("bits", [3, 4])
def test_prod_inner_product_is_unbiased(bits):
    dim = 64
    generator = torch.Generator().manual_seed(23 + bits)
    x = torch.randn(2048, dim, generator=generator)
    x = x / x.norm(dim=-1, keepdim=True)
    query = torch.randn(dim, generator=generator)
    query = query / query.norm()
    centroids, bounds = _lloyd_max_centroids(dim, bits - 1, "beta")
    mse_signs = torch.tensor(_sign_values(dim, 0), dtype=torch.float32)
    qjl_signs = torch.tensor(_sign_values(dim, 1), dtype=torch.float32)

    indices, norm, residual_norm, qjl = _quantize_prod(
        x,
        bits,
        torch.tensor(centroids),
        torch.tensor(bounds),
        mse_signs,
        qjl_signs,
    )
    assert torch.all(residual_norm >= 0)
    reconstructed = _dequantize_prod(
        indices,
        norm,
        residual_norm,
        qjl,
        torch.tensor(centroids),
        mse_signs,
        qjl_signs,
    )
    error = (reconstructed * query).sum(-1) - (x * query).sum(-1)
    assert float(error.mean().abs()) < 0.01
    assert float(error.std()) < 0.05


def test_cache_chunk_invariance_and_shapes():
    cache = _make_cache()
    key, value = _states()
    first = _materialize(cache, key[:, :, :6], value[:, :, :6])
    assert cache.get_seq_length() == 6
    assert first[0].shape == (2, 2, 6, 64)
    assert first[0].dtype == torch.float32

    second = _materialize(cache, key[:, :, 6:], value[:, :, 6:])
    assert cache.get_seq_length() == 10
    assert second[0].shape == (2, 2, 10, 64)
    assert torch.equal(second[0], cache.layers[0].materialize()[0])
    assert cache.get_mask_sizes(3, 0) == (13, 0)

    one_shot = _make_cache()
    expected = _materialize(one_shot, key, value)
    assert torch.equal(second[0], expected[0])
    assert torch.equal(second[1], expected[1])
    assert len(list(iter(cache))) == 2

    cache.reset()
    assert cache.get_seq_length() == 0
    assert cache.layers[0].is_initialized is False
    fresh_key, fresh_value = _states(batch=1, heads=2, length=3, dim=64, seed=5)
    reset_output = _materialize(cache, fresh_key, fresh_value)
    assert reset_output[0].shape == (1, 2, 3, 64)
    with pytest.raises(ValueError):
        cache.crop(1)


def test_cache_batch_operations_match_fresh_caches():
    key, value = _states(batch=3, heads=2, length=4, dim=64)

    reordered = _make_cache()
    _materialize(reordered, key, value)
    reordered.reorder_cache(torch.tensor([2, 0, 1]))
    expected = _make_cache()
    _materialize(expected, key[[2, 0, 1]], value[[2, 0, 1]])
    assert torch.equal(reordered.layers[0].materialize()[0], expected.layers[0].materialize()[0])

    repeated = _make_cache()
    _materialize(repeated, key, value)
    repeated.batch_repeat_interleave(2)
    expected = _make_cache()
    _materialize(expected, key.repeat_interleave(2, dim=0), value.repeat_interleave(2, dim=0))
    assert torch.equal(repeated.layers[0].materialize()[0], expected.layers[0].materialize()[0])
    assert repeated.layers[0].batch_size == 6

    selected = _make_cache()
    _materialize(selected, key, value)
    selected.batch_select_indices(torch.tensor([1, 0]))
    expected = _make_cache()
    _materialize(expected, key[[1, 0]], value[[1, 0]])
    assert torch.equal(selected.layers[0].materialize()[0], expected.layers[0].materialize()[
        0
    ])
    assert selected.layers[0].batch_size == 2


def test_cache_storage_accounting():
    cache = _make_cache()
    key, value = _states(batch=2, heads=2, length=10, dim=64)
    _materialize(cache, key, value)
    # Per [batch, head, token] vector: 3-bit key codes (24 B), key norm (2 B),
    # residual norm (2 B), 1-bit QJL sketch (8 B), 3-bit value codes (24 B)
    # and value norm (2 B).
    per_vector = 24 + 2 + 2 + 8 + 24 + 2
    assert cache.storage_bytes() == 2 * 2 * 10 * per_vector
    dense = 2 * 2 * 10 * 64 * 4 * 2
    assert cache.storage_bytes() < dense


def test_cache_dtype_and_shape_contracts():
    config = _config()
    cache = _make_cache(config)
    key, value = _states(dtype=torch.bfloat16)
    output = _materialize(cache, key, value)
    assert output[0].dtype == torch.bfloat16
    assert output[1].dtype == torch.bfloat16
    with pytest.raises(ValueError):
        _materialize(cache, key.float(), value.float())
    with pytest.raises(ValueError):
        _materialize(cache, key, value[:, :, :5])

    wrong_head = _make_cache(config)
    bad_key, bad_value = _states(dim=48)
    with pytest.raises(ValueError):
        _materialize(wrong_head, bad_key, bad_value)


def test_cache_rejects_unsupported_layouts_and_options():
    with pytest.raises(ValueError):
        TurboQuantDynamicCache(_config(), None)
    with pytest.raises(ValueError):
        TurboQuantDynamicCache(_config(), TurboQuantConfig(), offloading=True)
    assert type(make_turboquant_cache(_config(), None)) is DynamicCache

    sliding = _config(
        layer_types=["sliding_attention", "sliding_attention"],
        sliding_window=8,
    )
    with pytest.raises(ValueError):
        make_turboquant_cache(sliding, TurboQuantConfig())

    linear = _config(layer_types=["linear_attention", "linear_attention"])
    with pytest.raises(ValueError):
        make_turboquant_cache(linear, TurboQuantConfig())

    hybrid = _config(layer_types=["hybrid", "hybrid"])
    with pytest.raises(ValueError):
        make_turboquant_cache(hybrid, TurboQuantConfig())



def test_layer_flags_and_shared_state():
    config = TurboQuantConfig(key_bits=4, value_bits=3, seed=9)
    cache = make_turboquant_cache(_config(), config)
    assert isinstance(cache.layers[0], TurboQuantLayer)
    assert cache.layers[0].is_compileable is False
    assert cache.layers[0].is_croppable is False
    assert cache.layers[0].is_sliding is False
    assert cache.layers[0].state is cache.layers[1].state
    assert cache.layers[0].state.config is config


def test_signs_are_deterministic_per_seed():
    assert _sign_values(16, 0) == _sign_values(16, 0)
    assert _sign_values(16, 0) != _sign_values(16, 1)
    assert set(_sign_values(16, 0)) == {-1, 1}


def test_beta_pdf_normalizes():
    grid = torch.linspace(-1.0, 1.0, 100_001, dtype=torch.float64)
    for dim in (8, 64, 128):
        assert float(torch.trapezoid(_beta_pdf(grid, dim), grid)) == pytest.approx(1.0, abs=1e-9)
