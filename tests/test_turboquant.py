# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the clean-room TurboQuant KV-cache quantizer.

The expected values come from the paper's closed forms and from independent
quadrature/linear-algebra oracles, not from the implementation's own helpers.
"""

# GPU=-1

import dataclasses
import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import KVBitsConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig
from gptqmodel.models.ports.runtime import DynamicCache
from gptqmodel.utils.turboquant import (
    TurboQuantConfig,
    TurboQuantDynamicCache,
    TurboQuantLayer,
    _beta_pdf,
    _channel_mean,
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
        TurboQuantConfig(bits=KVBitsConfig(key_bits, value_bits)),
    )


def _materialize(cache, key, value, layer=0):
    return cache.update(key, value, layer)


def test_config_defaults_and_validation():
    config = TurboQuantConfig()
    assert (config.bits.key, config.bits.value) == (4, 4)
    assert config.use_qjl is True
    assert config.seed == 0
    assert config.codebook == "beta"
    assert config.center_keys is True
    assert config.center_min_tokens == 16
    assert TurboQuantConfig(codebook=" Gaussian ").codebook == "gaussian"

    with pytest.raises(ValueError):
        TurboQuantConfig(bits=KVBitsConfig(key=True))
    with pytest.raises(ValueError):
        TurboQuantConfig(bits=KVBitsConfig(key=4.0))
    with pytest.raises(TypeError):
        TurboQuantConfig(center_keys=1)
    with pytest.raises(TypeError):
        TurboQuantConfig(center_min_tokens=True)
    with pytest.raises(ValueError):
        TurboQuantConfig(center_min_tokens=0)
    with pytest.raises(ValueError):
        TurboQuantConfig(bits=KVBitsConfig(key=1))
    with pytest.raises(ValueError):
        TurboQuantConfig(bits=KVBitsConfig(value=5))
    with pytest.raises(TypeError):
        TurboQuantConfig(use_qjl=1)
    with pytest.raises(TypeError):
        TurboQuantConfig(seed=1.5)
    with pytest.raises(ValueError):
        TurboQuantConfig(codebook="uniform")
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.bits.key = 3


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


def _iter_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


class _LiveStorageBytes(TorchDispatchMode):
    """Track the peak of distinct tensor storages allocated by the block."""

    def __init__(self):
        self.storages = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            try:
                storage = tensor.untyped_storage()
            except (AttributeError, RuntimeError):
                continue
            key = (storage.data_ptr(), storage.nbytes())
            self.storages.setdefault(key, []).append(weakref.ref(tensor))
        for key, refs in list(self.storages.items()):
            alive = [ref for ref in refs if ref() is not None]
            if alive:
                self.storages[key] = alive
            else:
                del self.storages[key]
        self.peak = max(self.peak, sum(size for _, size in self.storages))
        return output


def test_hadamard_matches_dense_oracle():
    generator = torch.Generator().manual_seed(7)
    for dim in (8, 16, 32):
        x = torch.randn(3, 5, dim, generator=generator)
        expected = x.double() @ _dense_hadamard(dim).t()
        actual = _hadamard(x)
        assert actual.dtype == torch.float32
        assert torch.allclose(actual.double(), expected, atol=1e-5, rtol=1e-5)

    strided = torch.randn(4, 16)[:, ::2]
    assert not strided.is_contiguous()
    expected = strided.double() @ _dense_hadamard(8).t()
    assert torch.allclose(_hadamard(strided).double(), expected, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError):
        _hadamard(torch.randn(4, 12))


def test_hadamard_reuses_two_fp32_buffers():
    x = torch.randn(1, 2, 256, 64, dtype=torch.float16)
    tracker = _LiveStorageBytes()
    with tracker:
        actual = _hadamard(x)
    output_bytes = actual.numel() * actual.element_size()
    # One output and one ping-pong buffer; the previous butterfly materialized
    # separate sum, difference and concatenation tensors at every stage.
    assert tracker.peak <= 2 * output_bytes


@pytest.mark.parametrize("width", [64, 128])
def test_rotate_reuses_private_signed_product(width):
    x = torch.randn(1, 2, 256, width)
    signs = torch.randn(width).sign()
    original = x.clone(), signs.clone()
    expected = _hadamard(x * signs) / math.sqrt(width)
    tracker = _LiveStorageBytes()
    with tracker:
        actual = _rotate(x, signs)
    assert tracker.peak <= 2 * actual.nbytes
    assert torch.equal(actual, expected)
    assert torch.equal(x, original[0])
    assert torch.equal(signs, original[1])


def test_hadamard_keeps_autograd_path():
    x = torch.randn(2, 8, requires_grad=True)
    y = _hadamard(x)
    assert y.requires_grad
    y.sum().backward()
    expected = torch.zeros(2, 8)
    expected[:, 0] = 8.0
    assert torch.equal(x.grad, expected)


def test_unpack_codes_writes_final_buffer_once():
    for bits in (1, 2, 3, 4):
        codes = torch.randint(0, 1 << bits, (1, 2, 256, 64), dtype=torch.int64)
        packed = _pack_codes(codes, bits)
        tracker = _LiveStorageBytes()
        with tracker:
            actual = _unpack_codes(packed, bits, codes.shape[-1])
        assert torch.equal(actual, codes)
        output_bytes = actual.numel() * actual.element_size()
        # Allow the output, one packed word per eight codes and shift metadata.
        # A widened byte plane surviving the word reduction exceeds this budget.
        assert tracker.peak <= output_bytes + output_bytes // 8 + 128, tracker.peak


def test_materialize_does_not_overlap_key_and_value_unpack():
    key = torch.randn(1, 2, 32, 64)
    value = torch.randn(1, 2, 32, 64)
    cache = _make_cache(key_bits=4, value_bits=3)
    _materialize(cache, key, value)
    tracker = _LiveStorageBytes()
    with tracker:
        keys, values = cache.layers[0].materialize()
    output_bytes = (
        keys.numel() * keys.element_size() + values.numel() * values.element_size()
    )
    # Baseline unpacked both key and value indices and kept both dense scratch
    # buffers alive together (~6x output bytes).
    assert tracker.peak <= 3.5 * output_bytes, tracker.peak


def test_inplace_dequant_paths_keep_autograd():
    signs = torch.tensor(_sign_values(8, 0), dtype=torch.float32)
    for fn in (_unrotate, _qjl_inverse):
        x = torch.randn(2, 8, requires_grad=True)
        y = fn(x, signs)
        assert y.requires_grad
        y.sum().backward()
        assert x.grad is not None

    indices = torch.randint(0, 4, (2, 2, 4, 8))
    rms = torch.randn(2, 2, 4, requires_grad=True)
    residual_norm = torch.randn(2, 2, 4)
    qjl = torch.randint(0, 2, (2, 2, 4, 8), dtype=torch.uint8)
    centroids = torch.linspace(-1.0, 1.0, 4, dtype=torch.float32)
    output = _dequantize_prod(
        indices, rms, residual_norm, qjl, centroids, signs, signs
    )
    assert output.requires_grad
    output.sum().backward()
    assert rms.grad is not None and torch.isfinite(rms.grad).all()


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
    codebook = torch.tensor(centroids)
    indices, rms, unit = _quantize_mse(x, torch.tensor(bounds), signs)
    hadamard = _dense_hadamard(dim)
    norm = x.double().norm(dim=-1, keepdim=True)
    expected_unit = x.double() / norm
    rotated = (expected_unit * signs) @ hadamard.t() / math.sqrt(dim)
    expected = (rotated.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
    assert torch.equal(indices, expected)
    torch.testing.assert_close(unit.double(), expected_unit, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(rms.double(), norm.squeeze(-1) / math.sqrt(dim), atol=1e-7, rtol=1e-6)

    dequantized = _dequantize_mse(indices, rms, codebook, signs)
    reconstruction = (codebook[expected].double() @ hadamard) * signs / math.sqrt(dim)
    torch.testing.assert_close(dequantized.double(), reconstruction * norm, atol=1e-6, rtol=1e-6)

    zeros = torch.zeros(2, dim)
    zero_indices, zero_rms, _ = _quantize_mse(zeros, torch.tensor(bounds), signs)
    assert torch.equal(zero_rms, torch.zeros(2))
    assert torch.count_nonzero(_dequantize_mse(zero_indices, zero_rms, codebook, signs)) == 0


@pytest.mark.parametrize("bits", [3, 4])
def test_prod_inner_product_error_on_gaussian_inputs(bits):
    dim = 64
    generator = torch.Generator().manual_seed(23 + bits)
    x = torch.randn(2048, dim, generator=generator)
    x = x / x.norm(dim=-1, keepdim=True)
    query = torch.randn(dim, generator=generator)
    query = query / query.norm()
    centroids, bounds = _lloyd_max_centroids(dim, bits - 1, "beta")
    mse_signs = torch.tensor(_sign_values(dim, 0), dtype=torch.float32)
    qjl_signs = torch.tensor(_sign_values(dim, 1), dtype=torch.float32)

    indices, rms, residual_norm, qjl = _quantize_prod(
        x,
        torch.tensor(centroids),
        torch.tensor(bounds),
        mse_signs,
        qjl_signs,
    )
    assert torch.all(residual_norm >= 0)
    reconstructed = _dequantize_prod(
        indices,
        rms,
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


def test_cache_can_append_after_reorder_changes_batch_size():
    cache = _make_cache()
    key, value = _states(batch=3, length=5)
    indices = torch.tensor([2, 0])
    _materialize(cache, key[:, :, :4], value[:, :, :4])
    cache.reorder_cache(indices)
    keys, values = _materialize(cache, key[indices, :, 4:], value[indices, :, 4:])

    assert cache.batch_size == 2
    assert cache.get_seq_length() == 5
    expected_keys, expected_values = _materialize(_make_cache(), key[indices], value[indices])
    torch.testing.assert_close(keys, expected_keys, rtol=0, atol=0)
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)


def test_cache_empty_batch_selection_and_reset():
    cache = _make_cache()
    key, value = _states(batch=3, length=4)
    assert cache.batch_size == -1
    _materialize(cache, key, value)

    cache.batch_select_indices(torch.empty(0, dtype=torch.long))
    keys, values = _materialize(cache, key[:0, :, :1], value[:0, :, :1])
    assert cache.batch_size == 0
    assert keys.shape == values.shape == (0, 2, 5, 64)

    cache.reset()
    assert cache.batch_size == -1
    assert cache.get_seq_length() == 0
    assert _materialize(cache, key[:1], value[:1])[0].shape == (1, 2, 4, 64)


def test_cache_early_initialized_batch_operations():
    cache = _make_cache()
    cache.early_initialization(2, 2, 64, torch.float32, torch.device("cpu"))
    cache.batch_repeat_interleave(2)
    cache.batch_select_indices(torch.tensor([3, 0, 0]))
    key, value = _states(batch=3, length=1)
    for layer in range(len(cache)):
        keys, values = _materialize(cache, key, value, layer=layer)
        assert keys.shape == values.shape == (3, 2, 1, 64)
    assert cache.batch_size == 3


def test_cache_rejects_mismatched_value_dtype_before_append():
    cache = _make_cache()
    key, value = _states(dtype=torch.float16)
    with pytest.raises(ValueError, match="matching key/value dtypes"):
        _materialize(cache, key, value.float())
    assert cache.get_seq_length() == 0
    assert not cache.layers[0].is_initialized
    keys, values = _materialize(cache, key, value)
    assert keys.dtype == values.dtype == torch.float16
    with pytest.raises(ValueError, match="matching key/value dtypes"):
        _materialize(cache, key, value.float())
    assert cache.get_seq_length() == key.shape[-2]


def test_cache_does_not_retain_autograd_graph():
    key, value = _states(length=2)
    key.requires_grad_()
    value.requires_grad_()
    cache = _make_cache()
    keys, values = _materialize(cache, key, value)
    assert not keys.requires_grad and not values.requires_grad
    assert all(tensor.grad_fn is None for tensor in cache.layers[0]._chunks[0].values())
    expected = _materialize(_make_cache(), key.detach(), value.detach())
    torch.testing.assert_close(keys, expected[0])
    torch.testing.assert_close(values, expected[1])


@pytest.mark.parametrize(
    ("dtype", "large", "small"),
    [
        (torch.float16, 2.0**15, 2.0**-22),
        (torch.bfloat16, 2.0**100, 2.0**-100),
        (torch.float32, 2.0**100, 2.0**-100),
    ],
)
def test_cache_preserves_scale_for_large_and_small_vectors(dtype, large, small):
    # The large FP16 vector has an L2 norm above the FP16 finite range.
    # The FP32/BF16 scale factors also overflow or underflow a direct FP32 square.
    vector = torch.tensor([1, -1, 1, 1, -1, 1, 0.5, -0.5], dtype=dtype).reshape(1, 1, 1, 8)
    limit = torch.finfo(dtype).max
    baseline = vector.expand(1, 1, 5, 8).clone()
    factors = torch.tensor([large, small, limit, 1, 0], dtype=dtype).reshape(1, 1, 5, 1)
    scaled = baseline * factors
    assert torch.isfinite(scaled).all()
    assert scaled[..., :4, :].count_nonzero() == 32
    oracle = _materialize(_make_cache(), baseline.float(), -baseline.float())
    cache = _make_cache()
    keys, values = _materialize(cache, scaled, -scaled)

    assert keys.dtype == values.dtype == dtype
    assert torch.isfinite(keys).all() and torch.isfinite(values).all()
    for actual, reference in zip((keys, values), oracle):
        wide = reference.double() * factors.double()
        # The FP32 reference is rounded at unit scale before the test
        # multiplies by the largest finite value. Compare within FP32 error.
        rtol = 1e-6 if dtype == torch.float32 else 0
        torch.testing.assert_close(actual, wide.clamp(-limit, limit).to(dtype), atol=0, rtol=rtol)
    expected_rms = scaled.double().square().mean(dim=-1).sqrt()
    for field in ("k_rms", "v_rms"):
        torch.testing.assert_close(
            cache.layers[0]._chunks[0][field].double(), expected_rms, atol=0, rtol=1e-6
        )


@pytest.mark.parametrize(
    ("non_finite", "check"),
    [
        (float("inf"), torch.isposinf),
        (float("-inf"), torch.isneginf),
        (float("nan"), torch.isnan),
    ],
)
def test_channel_mean_preserves_non_finite_values(non_finite, check):
    # Channel 0 contains a non-finite token; channel 1 stays finite and is
    # unaffected by the per-channel guard.
    x = torch.tensor(
        [[non_finite, 1.0], [2.0, 3.0]], dtype=torch.float32
    ).reshape(1, 1, 2, 2)
    mean = _channel_mean(x)
    assert check(mean[0, 0, 0])
    assert torch.isfinite(mean[0, 0, 1])
    torch.testing.assert_close(mean[0, 0, 1], torch.tensor(2.0))


def test_channel_mean_keeps_finite_values_finite():
    limit = torch.finfo(torch.float32).max
    x = torch.full((1, 1, 16, 1), limit, dtype=torch.float32)
    mean = _channel_mean(x)
    assert torch.isfinite(mean).all()
    assert float(mean.item()) == limit


@pytest.mark.parametrize(
    ("non_finite", "check"),
    [
        (float("inf"), torch.isposinf),
        (float("-inf"), torch.isneginf),
        (float("nan"), torch.isnan),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cache_key_mean_does_not_clamp_non_finite_values(dtype, non_finite, check):
    key = torch.ones((1, 1, 16, 8), dtype=dtype)
    key[0, 0, 0, 0] = non_finite
    value = torch.zeros_like(key)
    cache = make_turboquant_cache(
        _config(), TurboQuantConfig(bits=KVBitsConfig(4, 4), center_min_tokens=1)
    )
    keys, values = _materialize(cache, key, value)

    mu_k = cache.layers[0]._mu_k
    assert mu_k is not None
    assert check(mu_k[0, 0, 0])
    assert torch.isfinite(mu_k[0, 0, 1:]).all()
    # A non-finite mean must reach every token in the channel instead of being
    # saturated to a finite value and producing finite garbage for the rest.
    assert torch.isnan(keys[:, :, 1:, :]).all()
    assert torch.isfinite(values).all()


@pytest.mark.parametrize(
    ("dtype", "level"),
    [
        (torch.bfloat16, 65280.0),
        (torch.bfloat16, 65536.0),
        (torch.float32, 65519.0),
        (torch.float32, 65520.0),
        (torch.float32, -65520.0),
        (torch.float32, 1e38),
        (torch.float16, 65504.0),
    ],
)
def test_cache_centered_keys_stay_finite_at_large_finite_values(dtype, level):
    # A finite key mean can exceed FP16's 65504 limit, and a constant FP32 value
    # near 1e38 overflows a direct FP32 sum over 16 tokens.
    key, value = _states(batch=1, heads=1, length=16, dim=64, dtype=dtype, seed=23)
    key = torch.full_like(key, level)
    expected_mu = key.double().mean(dim=-2)
    cache = make_turboquant_cache(
        _config(), TurboQuantConfig(bits=KVBitsConfig(4, 4))
    )
    keys, values = _materialize(cache, key, value)

    mu_k = cache.layers[0]._mu_k
    assert mu_k is not None
    assert mu_k.dtype == torch.float32
    assert torch.isfinite(mu_k).all()
    torch.testing.assert_close(mu_k.double(), expected_mu, rtol=1e-6, atol=0)
    assert torch.isfinite(keys).all() and torch.isfinite(values).all()

    # A finite query must produce finite attention logits that match the dense
    # keys. Centering is a shift, so constant keys reconstruct exactly.
    query = torch.full((1, 1, 1, 64), 2.0**-8, dtype=torch.float64)
    reference = query @ key.double().transpose(-1, -2) / math.sqrt(64)
    actual = query @ keys.double().transpose(-1, -2) / math.sqrt(64)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=0)


def test_cache_key_mean_preserves_signal_after_large_values_cancel():
    tokens = torch.tensor([1e38, -1e38, 2.0**-30, 0.0], dtype=torch.float32).repeat(4)
    key = tokens.view(1, 1, 16, 1).expand(1, 1, 16, 8)
    cache = _make_cache()
    _materialize(cache, key, torch.zeros_like(key))

    mean = cache.layers[0]._mu_k
    expected = math.fsum(tokens.tolist()) / tokens.numel()
    torch.testing.assert_close(mean, torch.full_like(mean, expected), rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_qjl", [False, True])
def test_cache_centered_decode_preserves_the_range_of_the_residual(dtype, use_qjl):
    dim = 8
    limit = torch.finfo(dtype).max
    prefill = torch.full((1, 1, 16, dim), -limit, dtype=dtype)
    decode = torch.full((1, 1, 3, dim), limit, dtype=dtype)
    decode[..., 1, :] *= 0.75
    decode[..., 2, :] = -limit * (1.0 - 2.0**-7)
    policy = TurboQuantConfig(use_qjl=use_qjl)

    cache = make_turboquant_cache(_config(), policy)
    _materialize(cache, prefill, torch.zeros_like(prefill))
    keys, _ = _materialize(cache, decode, torch.zeros_like(decode))

    # A binary rescaling preserves the rotation and code selection. At this
    # amplitude the reference can reconstruct and restore the mean in FP32
    # with the ordinary RMS. Widen before rescaling back.
    factor = 2.0**-10
    reference_cache = make_turboquant_cache(_config(), policy)
    _materialize(
        reference_cache, prefill.float() * factor, torch.zeros_like(prefill, dtype=torch.float32)
    )
    reference, _ = _materialize(
        reference_cache, decode.float() * factor, torch.zeros_like(decode, dtype=torch.float32)
    )
    expected = (reference.double() / factor).clamp(-limit, limit).to(dtype)

    # The first two vectors exceed FP32's range with distinct magnitudes.
    # The third uses the ordinary RMS in the same chunk.
    centered = decode.double() - prefill.double().mean(dim=-2, keepdim=True)
    assert centered[..., :2, :].min() > torch.finfo(torch.float32).max
    assert centered[..., 2, :].abs().max() < torch.finfo(torch.float32).max / (8 * dim)
    torch.testing.assert_close(keys, expected, rtol=1e-6, atol=0)
    query = torch.full((1, 1, 1, dim), 0.125, dtype=torch.float64)
    actual_logits = query @ keys[..., -3:, :].double().transpose(-1, -2)
    expected_logits = query @ expected[..., -3:, :].double().transpose(-1, -2)
    assert expected_logits[..., 0] > expected_logits[..., 1]
    torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-6, atol=0)


def test_cache_centered_keys_stay_finite_when_centering_exceeds_fp32_range():
    # The frozen mean of 15 negative and one positive BF16 maximum is negative;
    # subtracting it from the positive maximum exceeds the FP32 finite range.
    dtype = torch.bfloat16
    limit = torch.finfo(dtype).max
    key = torch.empty((1, 1, 16, 64), dtype=dtype)
    key[:, :, :1, :] = limit
    key[:, :, 1:, :] = -limit
    value = torch.zeros_like(key)
    cache = make_turboquant_cache(
        _config(), TurboQuantConfig(bits=KVBitsConfig(4, 4))
    )
    keys, values = _materialize(cache, key, value)

    assert cache.layers[0]._mu_k is not None
    assert torch.isfinite(cache.layers[0]._mu_k).all()
    assert torch.isfinite(keys).all() and torch.isfinite(values).all()


def test_cache_can_retry_after_materialization_fails(monkeypatch):
    from gptqmodel.utils import turboquant

    cache = _make_cache()
    key, value = _states(length=5)
    _materialize(cache, key[:, :, :4], value[:, :, :4])
    snapshot = cache.layers[0].materialize()
    storage_bytes = cache.storage_bytes()

    def fail_decode(*args, **kwargs):
        raise RuntimeError("injected decode failure")

    with monkeypatch.context() as patch:
        patch.setattr(turboquant, "_dequantize_mse", fail_decode)
        with pytest.raises(RuntimeError, match="injected decode failure"):
            _materialize(cache, key[:, :, 4:], value[:, :, 4:])
    assert cache.get_seq_length() == 4
    assert cache.storage_bytes() == storage_bytes
    for actual, before in zip(cache.layers[0].materialize(), snapshot):
        torch.testing.assert_close(actual, before, rtol=0, atol=0)

    output = _materialize(cache, key[:, :, 4:], value[:, :, 4:])
    for actual, expected in zip(output, _materialize(_make_cache(), key, value)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cache_without_qjl_stores_only_mse_payload():
    cache = make_turboquant_cache(_config(), TurboQuantConfig(bits=KVBitsConfig(4, 3), use_qjl=False))
    key, value = _states(batch=1, heads=1, length=1, dim=64)
    keys, values = _materialize(cache, key, value)
    assert keys.shape == values.shape == key.shape
    assert cache.storage_bytes() == 32 + 24 + 8


def test_cache_storage_accounting():
    cache = _make_cache()
    key, value = _states(batch=2, heads=2, length=10, dim=64)
    _materialize(cache, key, value)
    # Per vector: 3-bit key codes (24 B), key RMS (4 B), residual norm (2 B),
    # 1-bit QJL sketch (8 B), 3-bit value codes (24 B), and value RMS (4 B).
    per_vector = 24 + 4 + 2 + 8 + 24 + 4
    assert cache.storage_bytes() == 2 * 2 * 10 * per_vector
    dense = 2 * 2 * 10 * 64 * 4 * 2
    assert cache.storage_bytes() < dense


def test_cache_centered_keys_remove_a_constant_channel_offset():
    key, value = _states(batch=1, heads=2, length=32, dim=64, seed=3)
    offset = torch.randn(1, 2, 1, 64, generator=torch.Generator().manual_seed(21)) * 8.0
    key = key + offset

    plain = make_turboquant_cache(
        _config(), TurboQuantConfig(bits=KVBitsConfig(4, 4), center_keys=False)
    )
    centered = _make_cache(key_bits=4, value_bits=4)
    plain_keys, _ = _materialize(plain, key, value)
    centered_keys, _ = _materialize(centered, key, value)

    plain_error = (plain_keys.float() - key).abs()
    centered_error = (centered_keys.float() - key).abs()
    assert float(centered_error.mean()) < 0.5 * float(plain_error.mean())
    assert float(centered_error.max()) < float(plain_error.max())
    expected_mu = key.double().mean(dim=-2)
    assert centered.layers[0]._mu_k.dtype == torch.float32
    torch.testing.assert_close(
        centered.layers[0]._mu_k.double(), expected_mu, rtol=1e-6, atol=1e-6
    )


def test_cache_key_mean_is_frozen_after_the_first_chunk():
    cache = make_turboquant_cache(
        _config(), TurboQuantConfig(bits=KVBitsConfig(4, 3), center_min_tokens=1)
    )
    key, value = _states(batch=1, heads=2, length=24, dim=64, seed=7)
    _materialize(cache, key[:, :, :8], value[:, :, :8])
    mu_k = cache.layers[0]._mu_k.clone()
    torch.testing.assert_close(
        mu_k.double(), key[:, :, :8].double().mean(dim=-2), rtol=1e-6, atol=1e-6
    )

    _materialize(cache, key[:, :, 8:] + 50.0, value[:, :, 8:])
    torch.testing.assert_close(cache.layers[0]._mu_k, mu_k, rtol=0, atol=0)


def test_cache_short_first_chunk_disables_centering():
    key, value = _states(batch=2, heads=2, length=8, dim=64, seed=9)
    centered = _make_cache()
    _materialize(centered, key, value)
    assert centered.layers[0]._mu_k is None
    assert centered.layers[0]._center_applied is False

    plain = make_turboquant_cache(
        _config(), TurboQuantConfig(bits=KVBitsConfig(4, 3), center_keys=False)
    )
    plain_keys, plain_values = _materialize(plain, key, value)
    torch.testing.assert_close(centered.layers[0].materialize()[0], plain_keys, rtol=0, atol=0)
    torch.testing.assert_close(centered.layers[0].materialize()[1], plain_values, rtol=0, atol=0)

    # The first chunk decides for the lifetime of the cache.
    long_key, long_value = _states(batch=2, heads=2, length=24, dim=64, seed=10)
    _materialize(centered, long_key, long_value)
    assert centered.layers[0]._mu_k is None
    assert centered.layers[0]._center_applied is False


def test_cache_center_keys_can_be_disabled():
    cache = make_turboquant_cache(
        _config(), TurboQuantConfig(bits=KVBitsConfig(4, 3), center_keys=False)
    )
    key, value = _states(batch=1, heads=1, length=32, dim=64, seed=11)
    _materialize(cache, key, value)
    assert cache.layers[0]._mu_k is None
    assert cache.layers[0]._center_applied is False


def test_cache_centered_storage_includes_the_frozen_mean():
    cache = _make_cache()
    key, value = _states(batch=2, heads=2, length=20, dim=64, seed=13)
    _materialize(cache, key, value)
    per_vector = 24 + 4 + 2 + 8 + 24 + 4
    mu_bytes = 2 * 2 * 64 * 4
    assert cache.storage_bytes() == 2 * 2 * 20 * per_vector + mu_bytes


def test_cache_center_keys_batch_operations_match_fresh_caches():
    key, value = _states(batch=3, heads=2, length=20, dim=64, seed=15)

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

    selected = _make_cache()
    _materialize(selected, key, value)
    selected.batch_select_indices(torch.tensor([1, 0]))
    expected = _make_cache()
    _materialize(expected, key[[1, 0]], value[[1, 0]])
    assert torch.equal(selected.layers[0].materialize()[0], expected.layers[0].materialize()[
        0
    ])


def test_cache_rollback_restores_the_frozen_mean(monkeypatch):
    from gptqmodel.utils import turboquant

    cache = _make_cache()
    key, value = _states(batch=1, heads=2, length=32, dim=64, seed=17)
    _materialize(cache, key[:, :, :16], value[:, :, :16])
    mu_k = cache.layers[0]._mu_k.clone()

    def fail_decode(*args, **kwargs):
        raise RuntimeError("injected decode failure")

    with monkeypatch.context() as patch:
        patch.setattr(turboquant, "_dequantize_mse", fail_decode)
        with pytest.raises(RuntimeError, match="injected decode failure"):
            _materialize(cache, key[:, :, 16:], value[:, :, 16:])

    assert cache.get_seq_length() == 16
    torch.testing.assert_close(cache.layers[0]._mu_k, mu_k, rtol=0, atol=0)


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



def test_cache_rejects_unsupported_geometry_before_update():
    for config, match in (
        (_config(layer_types=["linear_attention", "full_attention"]), "linear-attention"),
        (_config(head_dim=24), "power-of-two head_dim"),
        (_config(kv_lora_rank=16), "MLA"),
    ):
        with pytest.raises(ValueError, match=match):
            _make_cache(config)


def test_cache_rejects_prepopulated_dense_data():
    key, value = _states(length=2)
    with pytest.raises(ValueError, match="prepopulated"):
        TurboQuantDynamicCache(_config(), TurboQuantConfig(), ddp_cache_data=[(key, value)])


def test_codebook_and_rotation_signs_use_cpu_under_a_default_device_scope():
    with torch.device("meta"):
        centroids, _ = _lloyd_max_centroids(32, 3, "gaussian")
        signs = _sign_values(32, 401)
    assert all(math.isfinite(value) for value in centroids)
    assert len(centroids) == 8
    assert len(signs) == 32
    assert set(signs) == {-1, 1}


def test_layer_flags_and_shared_state():
    config = TurboQuantConfig(bits=KVBitsConfig(4, 3), seed=9)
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


def test_mse_releases_fp32_scratch_before_bucketize():
    x = torch.randn(1, 2, 256, 64, dtype=torch.float16)
    bounds = torch.linspace(-0.25, 0.25, 7)
    signs = torch.ones(64)
    tracker = _LiveStorageBytes()
    with tracker:
        indices, rms, unit = _quantize_mse(x, bounds, signs)
    assert torch.equal(indices, torch.bucketize(_hadamard(unit) / 8, bounds))
    torch.testing.assert_close(rms, x.float().square().mean(-1).sqrt())
    # Unit vectors, rotated values and int64 indices, plus per-row norms.
    assert tracker.peak <= 17 * x.numel()


def test_qjl_quantization_reuses_private_butterfly_buffers():
    x = torch.randn(1, 2, 256, 64, dtype=torch.float16)
    centroids = torch.linspace(-0.25, 0.25, 8)
    bounds = (centroids[1:] + centroids[:-1]) / 2
    signs = torch.randn(64).sign()
    sketch = torch.randn(64).sign()
    indices, rms, unit = _quantize_mse(x, bounds, signs)
    residual = unit - _hadamard(centroids[indices]) * signs / 8
    expected_bits = (_hadamard(residual * sketch) > 0).byte()
    tracker = _LiveStorageBytes()
    with tracker:
        actual = _quantize_prod(x, centroids, bounds, signs, sketch)
    assert torch.equal(actual[0], indices)
    assert torch.equal(actual[1], rms)
    assert torch.equal(actual[2], residual.square().sum(dim=-1).sqrt())
    assert torch.equal(actual[3], expected_bits)
    # INT64 indices, three FP32 planes and per-row statistics.
    assert tracker.peak <= 21 * x.numel(), tracker.peak


@pytest.mark.parametrize("use_qjl", [False, True])
def test_append_packs_key_before_quantizing_values(use_qjl):
    policy = TurboQuantConfig(bits=KVBitsConfig(4, 3), use_qjl=use_qjl)
    layer = make_turboquant_cache(_config(), policy).layers[0]
    key, value = _states(length=256, dtype=torch.float16)
    layer.lazy_initialization(key, value)
    tracker = _LiveStorageBytes()
    with tracker:
        layer._append(key, value)
    indices, rms, _ = _quantize_mse(value, layer._value_bounds, layer._mse_signs)
    assert torch.equal(layer._chunks[0]["v_indices"], _pack_codes(indices, 3))
    assert torch.equal(layer._chunks[0]["v_rms"], rms)
    # QJL also needs the FP32 projection while generating the key sketch.
    budget = 33 if use_qjl else 22
    assert tracker.peak <= budget * key.numel(), tracker.peak


def test_materialize_qjl_preserves_all_sketch_bytes():
    cache = _make_cache()
    _materialize(cache, *_states(length=16))
    layer = cache.layers[0]
    chunk = layer._chunks[0]
    packed = chunk["k_qjl"]
    packed.copy_(torch.arange(packed.numel()).byte().view_as(packed))
    expected = _dequantize_prod(
        _unpack_codes(chunk["k_indices"], 3, 64),
        chunk["k_rms"],
        chunk["k_residual_norm"].float(),
        _unpack_codes(packed, 1, 64),
        layer._key_centroids,
        layer._mse_signs,
        layer._qjl_signs,
    )
    if layer._mu_k is not None:
        expected.add_(layer._mu_k.unsqueeze(-2))
    assert torch.equal(layer.materialize()[0], expected)


def test_mse_replay_reuses_gathered_centroids():
    indices = torch.arange(8).repeat(256, 8)
    centroids = torch.arange(-4, 4).float()
    rms = torch.ones(256)
    signs = torch.tensor([1.0, -1.0]).repeat(32)
    tracker = _LiveStorageBytes()
    with tracker:
        actual = _dequantize_mse(indices, rms, centroids, signs)
    expected = centroids[indices].double() @ _dense_hadamard(64).t()
    assert torch.equal(actual, expected * signs)
    assert torch.equal(centroids, torch.arange(-4, 4).float())
    assert tracker.peak <= 2 * actual.nbytes, tracker.peak


@pytest.mark.parametrize("use_qjl", [False, True])
def test_materialize_releases_indices_after_gather(use_qjl):
    config = TurboQuantConfig(bits=KVBitsConfig(4, 3), use_qjl=use_qjl)
    layer = make_turboquant_cache(_config(), config).layers[0]
    key, value = _states(length=256, dtype=torch.float16)
    expected = layer.update(key, value)
    tracker = _LiveStorageBytes()
    with tracker:
        actual = layer.materialize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The dense FP32 key may overlap the INT64 value indices and gathered
    # FP32 centroids, but the indices must be gone by the inverse rotation.
    assert tracker.peak <= 17 * key.numel(), tracker.peak


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_materialize_releases_fp32_keys_before_value_gather(dtype):
    key, value = _states(length=128, dtype=dtype)
    cache = _make_cache()
    expected = _materialize(cache, key, value)
    with _LiveStorageBytes() as tracker:
        actual = cache.layers[0].materialize()
    for result, reference in zip(actual, expected):
        assert result.dtype == dtype
        assert torch.equal(result, reference)
    # Allow 2 bytes for finished keys, 8 for value indices, 4 for
    # gathered centroids and 1 for per-vector metadata and packed views.
    assert tracker.peak <= 15 * key.numel()
