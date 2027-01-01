# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tetra quantizer, rotation and configuration coverage."""

import math
import sys
import weakref

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import OffloadConfig
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    TETRA_EXPORT_FORMATS,
    Fallback,
    TetraConfig,
)
from gptqmodel.quantization.tetra import (
    Tetra,
    TetraRotation,
    _pack_codes,
    fit_gain_centroids,
    recover_damped_hessian_factor,
)
from gptqmodel.quantization.tetra_codec import (
    TETRA_MAX_ROTATION_K,
    tetra_rotation_factors,
)


def _spd(width: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(width, width, generator=generator)
    return matrix @ matrix.t() / width + torch.eye(width)


@pytest.mark.parametrize("width", (24, 48, 120, 125, 576))
def test_rotation_is_orthogonal(width):
    rotation = TetraRotation(width, seed=7)
    identity = torch.eye(width)
    forward = rotation.apply_rows(identity)
    torch.testing.assert_close(forward @ forward.t(), identity, rtol=1e-5, atol=1e-5)
    # apply_rows is Q @ x^T; unrotate_rows is Q^T.
    vector = torch.randn(width)
    torch.testing.assert_close(rotation.unrotate_rows(rotation.apply_rows(vector)), vector, rtol=1e-5, atol=1e-5)
    # Q H Q^T keeps symmetry and the trace.
    hessian = _spd(width, 3)
    rotated = rotation.rotate_hessian(hessian)
    torch.testing.assert_close(rotated, rotated.t(), rtol=1e-5, atol=1e-5)
    assert math.isclose(float(rotated.trace()), float(hessian.trace()), rel_tol=1e-5)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_tetra_butterfly_preserves_finite_normalized_coefficients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    config = TetraConfig()
    rotation = TetraRotation(64, config.rotation_seed).to(torch.device(device))
    weight = rotation.signs.expand(2, 64).clone() * 2.0**123
    expected = torch.zeros_like(weight)
    expected[:, 0] = 2.0**126
    task = Tetra(nn.Linear(64, 2, bias=False, device=device), config)
    task.nsamples = 64
    calibration = torch.eye(64, device=device)
    ordinary, _ = task.quantize_weight(weight / 2.0**123, calibration, target_dtype=torch.float32)

    actual, loss = task.quantize_weight(weight, calibration, target_dtype=torch.float32)
    torch.testing.assert_close(rotation.apply_rows(weight), expected, rtol=0, atol=0)
    torch.testing.assert_close(rotation.unrotate_rows(expected), weight, rtol=0, atol=0)
    torch.testing.assert_close(actual.codes, ordinary.codes, rtol=0, atol=0)
    assert torch.isfinite(actual.row_scales).all()
    assert loss < 1e-12
    ordinary_rows = torch.randn((2, 64), generator=torch.Generator().manual_seed(9062)).to(device)
    mixed = rotation.apply_rows(torch.cat((weight, ordinary_rows)))
    torch.testing.assert_close(mixed[:2], expected, rtol=0, atol=0)
    torch.testing.assert_close(mixed[2:], rotation.apply_rows(ordinary_rows), rtol=0, atol=0)
    hessian = calibration * 2.0**127
    torch.testing.assert_close(rotation.rotate_hessian(hessian), hessian, rtol=0, atol=0)


def test_rotation_shape_and_power_of_two_split():
    rotation = TetraRotation(576, seed=1)
    assert rotation.m == 64
    assert rotation.k == 9
    assert rotation.signs.shape == (576,)
    assert rotation.small.shape == (9, 9)
    rotation = TetraRotation(24, seed=1)
    assert rotation.m == 8 and rotation.k == 3


@pytest.mark.parametrize("width", (1, 2, 3, 5, 7, 24, 576, 1008))
def test_rotation_supported_widths_stay_small(width):
    m, k = tetra_rotation_factors(width)
    assert width == m * k
    assert k <= TETRA_MAX_ROTATION_K

    rotation = TetraRotation(width, seed=11)
    assert (rotation.m, rotation.k) == (m, k)
    assert rotation.small.shape == (k, k)


def test_rotation_factors_bound_the_odd_part():
    # 4080 = 16 * 255 is the largest odd factor the rotation accepts; 4096 is
    # a power of two and needs no dense factor at all.
    assert TETRA_MAX_ROTATION_K == 255
    assert tetra_rotation_factors(4080) == (16, 255)
    assert tetra_rotation_factors(4096) == (4096, 1)


def test_rotation_accepts_the_maximum_odd_factor():
    rotation = TetraRotation(255, seed=3)
    assert (rotation.m, rotation.k) == (1, 255)
    assert rotation.small.shape == (255, 255)
    identity = torch.eye(255)
    forward = rotation.apply_rows(identity)
    torch.testing.assert_close(forward @ forward.t(), identity, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("width", (257, 511, 1023, 4095))
def test_rotation_rejects_an_oversized_odd_factor(width):
    with pytest.raises(ValueError, match=rf"in_features={width} has odd rotation factor k="):
        TetraRotation(width, seed=7)


def test_rejected_rotation_never_runs_qr(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("TetraRotation ran QR for a rejected width")

    monkeypatch.setattr(torch.linalg, "qr", fail)
    with pytest.raises(ValueError, match="odd rotation factor"):
        TetraRotation(4095, seed=7)


def test_quantizer_rejects_an_oversized_odd_factor_before_calibration():
    layer = nn.Linear(4095, 4, bias=False)
    with pytest.raises(ValueError, match=r"Tetra: `Linear`.*odd rotation factor"):
        Tetra(layer, TetraConfig(search_effort="fast", offload=OffloadConfig(enabled=False)))


def test_gain_centroids_are_sorted_and_positive():
    torch.manual_seed(0)
    weight = torch.randn(64, 240)
    row_scales = torch.sqrt((weight * weight).sum(dim=1) / 10.0)
    centroids = fit_gain_centroids(weight, row_scales)
    assert centroids.shape == (2,)
    assert bool((centroids > 0).all())
    assert float(centroids[0]) <= float(centroids[1])


def test_gain_centroids_are_reproducible_above_sample_limit():
    torch.manual_seed(0)
    weight = torch.randn(64, 2400)
    row_scales = torch.sqrt((weight * weight).sum(dim=1) / 100.0)
    sample_limit = 128
    # 64 * (2400 // 24) = 6400 gains, so the fit must take the sample branch.
    assert weight.numel() // 24 > sample_limit

    first = fit_gain_centroids(weight, row_scales, sample_limit=sample_limit)
    # A different global RNG state must not change a deterministic fit.
    torch.manual_seed(1234)
    second = fit_gain_centroids(weight, row_scales, sample_limit=sample_limit)

    assert torch.equal(first, second)


def _fit_gain_centroids_reference(
    weight: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    block: int = 24,
    iters: int = 10,
    sample_limit: int = 262144,
) -> torch.Tensor:
    """The whole-layer float64 fit this helper must reproduce exactly."""

    rows, columns = weight.shape
    nblocks = columns // block
    blocks = weight[:, : nblocks * block].reshape(rows, nblocks, block)
    norms = torch.sqrt((blocks.to(torch.float64) ** 2).sum(dim=-1))
    gains = (norms / row_scales.to(torch.float64).clamp_min(1e-12).unsqueeze(1)).reshape(-1)
    gains = gains[torch.isfinite(gains) & (gains > 0)]
    gains, _ = torch.sort(gains, stable=True)
    if gains.numel() > sample_limit:
        index = (
            (2 * torch.arange(sample_limit, dtype=torch.int64, device=gains.device) + 1)
            * gains.numel()
        ) // (2 * sample_limit)
        gains = gains[index]
    centroids = torch.stack(
        (
            gains[gains.numel() // 4],
            gains[(3 * gains.numel()) // 4],
        )
    )
    for _ in range(iters):
        assignment = (gains.unsqueeze(1) - centroids.unsqueeze(0)).abs().argmin(dim=1)
        for index in range(2):
            mask = assignment == index
            if bool(mask.any()):
                centroids[index] = gains[mask].mean()
        centroids, _ = torch.sort(centroids, stable=True)
    return centroids.to(torch.float32)


@pytest.mark.parametrize("shape", ((33, 2423), (96, 2400), (2000, 2400)))
def test_gain_centroids_match_the_whole_layer_fp64_fit(shape):
    rows, columns = shape
    torch.manual_seed(rows * 31 + columns)
    weight = torch.randn(rows, columns)
    row_scales = weight.square().mean(dim=1).sqrt().clamp_min(1e-12)
    # A small limit makes the sampled branch run on every fixture; the 2000-row
    # case also spans several norm chunks.
    expected = _fit_gain_centroids_reference(weight, row_scales, sample_limit=1000)
    actual = fit_gain_centroids(weight, row_scales, sample_limit=1000)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_gain_centroids_only_resolve_each_cluster_length_once(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    weights = torch.ones((2, 48), device=device)
    weights[1].mul_(3)
    row_scales = torch.ones(2, device=device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        centroids = fit_gain_centroids(weights, row_scales, iters=3)

    root = math.sqrt(24)
    expected = torch.tensor([root, 3 * root], device=device)
    torch.testing.assert_close(centroids, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        fit_gain_centroids(weights[:1], row_scales[:1], iters=3), expected[0].expand(2), rtol=0, atol=0
    )
    assert all(event.key != "aten::_local_scalar_dense" for event in profile.key_averages())


def test_gain_centroid_fit_preserves_fp64_weights():
    weight = torch.linspace(-2.0, 3.0, 147, dtype=torch.float64).reshape(49, 3).t()
    original = weight.clone()
    row_scales = torch.tensor([0.25, 1.0, 2.0], dtype=torch.float64)
    expected = _fit_gain_centroids_reference(original, row_scales)

    actual = fit_gain_centroids(weight, row_scales)

    assert torch.equal(weight, original)
    assert torch.equal(actual, expected)
    assert torch.equal(fit_gain_centroids(weight, row_scales), expected)


def test_gain_centroid_fit_broadcasts_shared_scale_across_chunks(monkeypatch):
    monkeypatch.setattr("gptqmodel.quantization.tetra._BLOCK_GAIN_CHUNK_BYTES", 2 * 24 * 8)
    weight = torch.linspace(-2.0, 3.0, 147).reshape(3, 49)
    row_scales = torch.tensor([2.0])

    expected = _fit_gain_centroids_reference(weight, row_scales)
    actual = fit_gain_centroids(weight, row_scales)

    assert torch.equal(actual, expected)


def _iter_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


class _LargestFloat64Allocation(TorchDispatchMode):
    def __init__(self):
        self.largest = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            if tensor.dtype == torch.float64 and tensor._base is None:
                self.largest = max(self.largest, tensor.numel())
        return output


class _FullPlaneAllocationCounter(TorchDispatchMode):
    def __init__(self, elements: int):
        self.elements = elements
        self.count = 0
        self.seen_storages = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self.seen_storages:
                continue
            self.seen_storages.add(ptr)
            if storage.nbytes() >= self.elements * tensor.element_size():
                self.count += 1
        return output


def _reference_butterfly(x):
    n = x.shape[-1]
    width = 1
    while width < n:
        x = x.reshape(*x.shape[:-1], n // (2 * width), 2, width)
        left = x[..., 0, :]
        right = x[..., 1, :]
        x = torch.stack((left + right, left - right), dim=-2)
        x = x.reshape(*x.shape[:-3], n)
        width *= 2
    return x / math.sqrt(n)


def _reference_apply_rows(rotation, weight):
    shape = weight.shape
    x = weight.reshape(-1, rotation.n) * rotation.signs
    x = x.reshape(x.shape[0], rotation.k, rotation.m)
    x = _reference_butterfly(x)
    if rotation.k > 1:
        x = x.transpose(1, 2) @ rotation.small.t()
        x = x.transpose(1, 2)
    return x.reshape(shape)


def _reference_unrotate_rows(rotation, weight):
    shape = weight.shape
    x = weight.reshape(-1, rotation.n)
    x = x.reshape(x.shape[0], rotation.k, rotation.m)
    if rotation.k > 1:
        x = x.transpose(1, 2) @ rotation.small
        x = x.transpose(1, 2)
    x = _reference_butterfly(x)
    x = x.reshape(x.shape[0], rotation.n) * rotation.signs
    return x.reshape(shape)


def test_gain_centroid_fit_does_not_stage_the_whole_layer_in_float64():
    rows, columns = 512, 24000
    torch.manual_seed(17)
    weight = torch.randn(rows, columns)
    row_scales = weight.square().mean(dim=1).sqrt().clamp_min(1e-12)
    packed_elements = rows * (columns // 24) * 24

    counter = _LargestFloat64Allocation()
    with counter:
        fit_gain_centroids(weight, row_scales)

    # The pre-fix fit allocated a float64 copy of every packed element (and its
    # square).  The chunked reduction must stay below one whole-layer cast.
    assert counter.largest < packed_elements


def test_gain_centroid_fit_bounds_float64_scratch_for_wide_rows(monkeypatch):
    chunk_elements = 4 * 24
    monkeypatch.setattr("gptqmodel.quantization.tetra._BLOCK_GAIN_CHUNK_BYTES", chunk_elements * 8)
    weight = torch.linspace(-2.0, 3.0, 363).reshape(3, 121)
    row_scales = torch.tensor([0.25, 1.0, 2.0])
    expected = _fit_gain_centroids_reference(weight, row_scales, sample_limit=7)

    counter = _LargestFloat64Allocation()
    with counter:
        actual = fit_gain_centroids(weight, row_scales, sample_limit=7)

    assert counter.largest <= chunk_elements
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_tetra_packs_little_endian_words_without_wide_shift_passes(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    words = torch.tensor(
        [[0xFEDCBA987654, -1, 0], [0x123456789ABC, 0x8000FFFF0001, -0x800000000000]],
        device=device, dtype=torch.int64,
    )
    for layout in (words, words.T, words[:1, :1]):
        expected = torch.tensor([
            [list((int(word) & ((1 << 48) - 1)).to_bytes(6, "little")) for word in row]
            for row in layout.tolist()
        ], device=device, dtype=torch.uint8)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            packed = _pack_codes(layout)
        torch.testing.assert_close(packed, expected, rtol=0, atol=0)
        assert packed.is_contiguous()
        assert packed.data_ptr() != layout.data_ptr()
        if sys.byteorder == "little":
            assert not any("right_shift" in event.key or "rshift" in event.key for event in profile.key_averages())


def test_quantize_weight_shapes_and_tail():
    width, height = 120, 32
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 64
    result, loss = task.quantize_weight(layer.weight.data.float(), _spd(width, 5))
    assert result.codes.shape == (height, width // 24, 6)
    assert result.codes.dtype == torch.uint8
    assert result.row_scales.shape == (height,)
    assert result.gain_centroids.shape == (2,)
    assert result.tail.shape == (height, 0)
    assert result.rotation_signs.shape == (width,)
    # width 120 = 8 * 15, so the small orthogonal block is 15 x 15.
    assert result.rotation_small.shape == (15, 15)
    assert result.quantized_weight.shape == (height, width)
    assert result.quantized_weight.dtype == torch.float32
    assert 0.0 <= loss < 1.0
    # The packed bytes reproduce the stored words.
    words = torch.zeros((height, width // 24), dtype=torch.int64)
    for index in range(6):
        words |= result.codes[..., index].to(torch.int64) << (8 * index)
    assert torch.equal(_pack_codes(words), result.codes)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("method", ["tetra", "llvq"])
def test_pack_reuses_decoded_feedback_for_replay(device, fallback, method, monkeypatch):
    from gptqmodel.looper.llvq_processor import LLVQ
    from gptqmodel.quantization.config import CodeBookSearchConfig, LLVQConfig

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(9178)
    weight = torch.randn((8, 65), generator=generator).to(device)
    hessian = _spd(65, 67).to(device)
    layer = nn.Linear(65, 8, bias=False, device=device)
    if method == "llvq":
        task = LLVQ(layer, LLVQConfig(codebook_search=CodeBookSearchConfig("fast")))
    else:
        task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 64
    if fallback:
        task.nsamples = 1
        task.fallback = Fallback()
        task.expected_nsamples = 10000.0

    decode = task.decode_words
    processed_words = []

    def record(words, *args):
        processed_words.append(words.numel())
        return decode(words, *args)

    monkeypatch.setattr(task, "decode_words", record)
    actual, _ = task.quantize_weight(weight, hessian, target_dtype=torch.float32)

    # Reconstruct using only the persisted fields, assembling the packed
    # little-endian words independently of the quantizer's working buffer.
    bytes_ = actual.codes.to(device=device, dtype=torch.int64)
    words = sum(bytes_[..., byte] << (8 * byte) for byte in range(6))
    row_scales = actual.row_scales.to(device).unsqueeze(1).expand_as(words)
    decoded, _ = decode(
        words.reshape(-1), row_scales.reshape(-1), actual.gain_centroids.to(device), task.codec_tables(weight.device)
    )
    rotated = torch.cat((decoded.reshape(8, 48), actual.tail.to(device)), dim=1)
    _, rotation = task._prepare_rotation(weight)
    expected = rotation.unrotate_rows(rotated)
    assert torch.equal(actual.quantized_weight, expected)
    assert actual.stats["fallback"] is fallback
    # Without Hessian feedback the independent blocks are encoded and decoded
    # together; the compensated path still visits one block at a time.
    assert processed_words == ([16] if fallback else [8, 8])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("method", ["tetra", "llvq"])
def test_lattice_fallback_batches_independent_blocks(device, method, monkeypatch):
    """Without Hessian feedback every 24-column block is independent."""

    from gptqmodel.looper.llvq_processor import LLVQ
    from gptqmodel.quantization.config import CodeBookSearchConfig, LLVQConfig

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(9181)
    width, height = 72, 8  # three 24-column blocks
    weight = torch.randn((height, width), generator=generator).to(device)
    layer = nn.Linear(width, height, bias=False, device=device)
    if method == "llvq":
        task = LLVQ(layer, LLVQConfig(codebook_search=CodeBookSearchConfig("fast")))
    else:
        task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.fallback = Fallback()
    task.expected_nsamples = 10000.0
    task.nsamples = 1

    encode_rows = []
    decode_rows = []
    encode = task.encode_blocks
    decode = task.decode_words

    def record_encode(blocks, *args, **kwargs):
        encode_rows.append(int(blocks.shape[0]))
        return encode(blocks, *args, **kwargs)

    def record_decode(words, *args, **kwargs):
        decode_rows.append(int(words.numel()))
        return decode(words, *args, **kwargs)

    monkeypatch.setattr(task, "encode_blocks", record_encode)
    monkeypatch.setattr(task, "decode_words", record_decode)
    result, _ = task.quantize_weight(weight, _spd(width, 17), target_dtype=torch.float32)

    assert encode_rows == [height * 3]
    assert decode_rows == [height * 3]
    assert result.codes.shape == (height, 3, 6)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_lattice_fallback_chunking_preserves_outputs(device, monkeypatch):
    """Block chunks are an execution detail; the quantized result is unchanged."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(9182)
    width, height = 120, 8
    weight = torch.randn((height, width), generator=generator).to(device)
    hessian = _spd(width, 19).to(device)
    layer = nn.Linear(width, height, bias=False, device=device)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.fallback = Fallback()
    task.expected_nsamples = 10000.0
    task.nsamples = 1
    baseline, _ = task.quantize_weight(weight, hessian, target_dtype=torch.float32)

    monkeypatch.setattr("gptqmodel.quantization.tetra._FALLBACK_BLOCK_ROWS", height)
    chunked, _ = task.quantize_weight(weight, hessian, target_dtype=torch.float32)

    for name in ("codes", "row_scales", "gain_centroids", "tail", "quantized_weight"):
        torch.testing.assert_close(getattr(chunked, name), getattr(baseline, name), rtol=0, atol=0)


def test_quantize_weight_keeps_a_remainder_exact():
    width, height = 125, 16
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 64
    result, _ = task.quantize_weight(layer.weight.data.float(), _spd(width, 6))
    assert result.tail.shape == (height, 5)
    rotation = TetraRotation(width, int(task.qcfg.rotation_seed))
    # The tail is never quantized: the rotated reconstruction reproduces the
    # stored tail exactly, and that tail absorbed the earlier block errors.
    quantized_rotated = rotation.apply_rows(result.quantized_weight.float())
    torch.testing.assert_close(
        quantized_rotated[:, width - 5 :], result.tail, rtol=0, atol=1e-5
    )
    assert not torch.equal(result.tail, rotation.apply_rows(layer.weight.data.float())[:, width - 5 :])


def test_tetra_quantize_hands_native_layer_weight_to_solver(monkeypatch):
    layer = nn.Linear(48, 8, bias=False, dtype=torch.float16)
    task = Tetra(
        layer,
        TetraConfig(search_effort="fast", offload=OffloadConfig(enabled=False)),
    )
    task.nsamples = 64
    task.add_batch(torch.randn(64, 48))
    seen = []
    original = task.quantize_weight

    def record(weight, hessian, **kwargs):
        seen.append((weight.dtype, weight.data_ptr(), layer.weight.data.data_ptr()))
        return original(weight, hessian, **kwargs)

    monkeypatch.setattr(task, "quantize_weight", record)
    task.quantize()

    assert seen[0][0] == torch.float16
    # The solver receives a view of the layer weight and creates the single
    # owned FP32 working copy itself.
    assert seen[0][1] == seen[0][2]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("width", "dtype"),
    [
        (120, torch.float32),
        (576, torch.float32),
        (1024, torch.float32),
        (1024, torch.float64),
    ],
)
def test_tetra_rotation_chunking_matches_stack_reference(device, width, dtype, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    torch.manual_seed(width)
    rotation = TetraRotation(width, seed=7).to(torch.device(device))
    # Force several row chunks for both dtypes.
    monkeypatch.setattr(
        "gptqmodel.quantization.tetra._ROTATION_SCRATCH_BYTES",
        2 * width * 8 * 4,
    )
    weight = torch.randn(17, width, device=device, dtype=dtype)
    expected_forward = _reference_apply_rows(rotation, weight)
    expected_inverse = _reference_unrotate_rows(rotation, weight)
    assert torch.equal(rotation.apply_rows(weight), expected_forward)
    assert torch.equal(rotation.unrotate_rows(weight), expected_inverse)
    forward = rotation.apply_rows_(weight.clone())
    inverse = rotation.unrotate_rows_(weight.clone())
    assert torch.equal(forward, expected_forward)
    assert torch.equal(inverse, expected_inverse)

    hessian = torch.randn(width, width, device=device, dtype=dtype)
    hessian = (hessian + hessian.t()) / 2
    expected_hessian = _reference_apply_rows(
        rotation, _reference_apply_rows(rotation, hessian).t()
    ).t()
    assert torch.equal(rotation.rotate_hessian(hessian), expected_hessian)
    inplace = hessian.clone()
    assert torch.equal(rotation.rotate_hessian_(inplace), expected_hessian)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tetra_rotation_bounds_full_matrix_scratch(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    torch.manual_seed(7)
    width = 2048
    rotation = TetraRotation(width, seed=3).to(torch.device(device))
    hessian = torch.randn(width, width, device=device)
    hessian = (hessian + hessian.t()) / 2
    counter = _FullPlaneAllocationCounter(width * width)
    with counter:
        rotated = rotation.rotate_hessian(hessian)
    assert rotated.shape == hessian.shape
    # Only the returned rotated Hessian may be a full-size plane; the two
    # passes and the butterfly stages stay inside the row-chunk budget.
    assert counter.count <= 2


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tetra_hessian_finiteness_scan_checks_every_chunk(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    monkeypatch.setattr("gptqmodel.quantization.tetra._HESSIAN_CHECK_CHUNK_BYTES", 4 * 64 * 4)
    hessian = torch.eye(64, device=device)
    assert Tetra._hessian_is_usable(hessian)
    hessian[-1, -1] = float("nan")
    assert not Tetra._hessian_is_usable(hessian)
    hessian[-1, -1] = float("inf")
    assert not Tetra._hessian_is_usable(hessian)
    hessian[-1, -1] = 1.0
    hessian.zero_()
    assert not Tetra._hessian_is_usable(hessian)


@pytest.mark.parametrize("width", [48, 50])
def test_quantize_returns_compact_cpu_tail(width):
    linear = nn.Linear(width, 4, bias=False)
    task = Tetra(linear, TetraConfig(search_effort="fast", offload=OffloadConfig(enabled=False)))
    result, _ = task.quantize_weight(linear.weight.detach(), _spd(width, 17))

    assert result.tail.shape == (4, width % 24)
    assert result.tail.is_contiguous()
    storage_bytes = result.tail.untyped_storage().nbytes()
    assert storage_bytes == result.tail.numel() * result.tail.element_size()


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_tetra_row_scale_squares_the_owned_normalization_buffer(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    rng = torch.Generator().manual_seed(9062)
    weight = torch.randn((19, 64), generator=rng).to(device)
    weight[0].zero_()
    weight[1].mul_(1e-20)
    config = TetraConfig()
    layer = nn.Linear(64, 19, bias=False, device=device)
    task = Tetra(layer, config)
    task.nsamples = 64
    hessian = torch.eye(64, device=device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        result, _ = task.quantize_weight(weight, hessian, target_dtype=torch.float32)

    rotation = TetraRotation(64, config.rotation_seed).to(torch.device(device))
    packed_input = rotation.apply_rows(weight.double())[:, :48]
    expected = (packed_input.square().sum(dim=1) / 2).sqrt().float()
    expected[0] = 1e-12
    torch.testing.assert_close(result.row_scales, expected.cpu(), rtol=2e-6, atol=0)
    assert all(
        event.key != "aten::square" or event.input_shapes[0] != [19, 48]
        for event in profile.key_averages(group_by_input_shape=True)
    )


def test_quantize_large_finite_weights_retain_their_scale():
    width = 24
    layer = nn.Linear(width, 2, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast", offload=OffloadConfig(enabled=False)))
    weight = torch.arange(1, 2 * width + 1, dtype=torch.float32).reshape(2, width) / 32
    hessian = _spd(width, 42)
    scale = 2.0**70
    baseline, baseline_loss = task.quantize_weight(weight, hessian)
    result, loss = task.quantize_weight(weight * scale, hessian)

    rms = (weight.double() * scale).norm(dim=1).float()
    torch.testing.assert_close(result.row_scales, rms, rtol=1e-6, atol=0)
    torch.testing.assert_close(result.codes, baseline.codes, rtol=0, atol=0)
    torch.testing.assert_close(result.quantized_weight / scale, baseline.quantized_weight, rtol=1e-6, atol=1e-6)
    assert loss == pytest.approx(baseline_loss, rel=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tetra_packed_quiet_row_uses_its_actual_scale(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear

    generator = torch.Generator().manual_seed(8456)
    ordinary = torch.randn(128, 48, generator=generator, device="cpu").to(device) * 0.125
    config = TetraConfig(search_effort="fast", rotation_seed=5, offload=OffloadConfig(enabled=False))
    output = []
    for multiplier in (1.0, 2.0**-48):
        weight = ordinary.clone()
        weight[0] *= multiplier
        weight[1].zero_()
        layer = nn.Linear(48, 128, bias=False, device=device)
        layer.weight.data.copy_(weight)
        task = Tetra(layer, config)
        task.add_batch(torch.eye(48, device=device))
        result, *_ = task.quantize()
        row_scale = weight[0].double().norm().cpu() / math.sqrt(2)
        torch.testing.assert_close(result.row_scales[0].double(), row_scale, atol=0, rtol=1e-6)
        assert torch.count_nonzero(result.quantized_weight[1]) == 0
        kernel = TetraLinear(bits=2, in_features=48, out_features=128, dtype=torch.float32)
        kernel.pack(layer, tetra_result=result)
        x = ordinary[0].unsqueeze(0) / multiplier
        output.append(kernel.to(device)(x)[0, 0])

    assert output[0].abs() > 0.5
    torch.testing.assert_close(output[1], output[0], atol=0, rtol=1e-6)


@pytest.mark.parametrize("tile_rows", [None, 2])
def test_forward_with_input_grad_does_not_save_decoded_weight(tile_rows):
    from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear

    torch.manual_seed(11683)
    width, height = 192, 5
    layer = nn.Linear(width, height, bias=True)
    task = Tetra(
        layer,
        TetraConfig(search_effort="fast", rotation_seed=5, offload=OffloadConfig(enabled=False)),
    )
    task.add_batch(torch.randn(64, width))
    result, *_ = task.quantize()
    module = TetraLinear(
        bits=2,
        in_features=width,
        out_features=height,
        bias=True,
        dtype=torch.float32,
    )
    module.pack(layer, tetra_result=result)
    module = module.eval()
    if tile_rows is not None:
        module.DECODE_TILE_MAX_THREADS = 1 << 20
        module.DECODE_TILE_VALUES = tile_rows * width
    x = torch.randn(2, width, requires_grad=True)
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        out = module(x)
    assert out.numel() > 0
    assert out.grad_fn is None
    assert not out.requires_grad
    assert not saved_shapes
    with torch.no_grad():
        expected = module(x.detach())
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_tetra_reconstruction_loss_scores_original_dead_column_weights(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    rng = torch.Generator().manual_seed(9062)
    weight = torch.randn((8, 64), generator=rng).to(device=device, dtype=dtype) * 0.1
    weight[:, 7] += 8
    source = weight.clone()
    hessian = torch.eye(64, device=device)
    hessian[7, 7] = 0
    task = Tetra(nn.Linear(64, 8, bias=False, device=device), TetraConfig())
    task.nsamples = 64
    result, loss = task.quantize_weight(weight, hessian, target_dtype=torch.float32)
    torch.testing.assert_close(weight, source, rtol=0, atol=0)
    expected = (result.quantized_weight.double() - weight.double()).square().sum() / weight.double().square().sum()
    assert expected > 0.9
    assert loss == pytest.approx(expected.item(), rel=1e-14)
    masked = weight.clone()
    masked[:, 7] = 0
    reference, _ = task.quantize_weight(masked, hessian, target_dtype=torch.float32)
    torch.testing.assert_close(result.codes, reference.codes, rtol=0, atol=0)


def test_dead_hessian_falls_back_to_identity():
    width, height = 48, 8
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 0
    result, loss = task.quantize_weight(
        layer.weight.data.float(), torch.zeros(width, width)
    )
    assert task.fallback_used
    assert math.isfinite(loss)


def test_fallback_threshold_skips_hessian_compensation(monkeypatch):
    width, height = 48, 8
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.fallback = Fallback()
    task.expected_nsamples = 10000.0
    task.nsamples = 1

    calls = []
    original = recover_damped_hessian_factor

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr("gptqmodel.quantization.tetra.recover_damped_hessian_factor", record)
    result, loss = task.quantize_weight(layer.weight.data.float(), _spd(width, 13))

    assert result.stats["fallback"] is True
    assert task.fallback_used is True
    assert calls == []
    assert math.isfinite(loss)
    assert float(result.quantized_weight.abs().max()) > 0

    # The fallback payload must still pack into the Tetra runtime.
    from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear

    module = TetraLinear(bits=2, in_features=width, out_features=height, bias=False)
    module.pack(layer, tetra_result=result)
    x = torch.randn(4, width)
    expected = torch.nn.functional.linear(x, result.quantized_weight.float())
    torch.testing.assert_close(module(x), expected, rtol=1e-5, atol=1e-5)


def test_fallback_threshold_keeps_hessian_path_when_covered(monkeypatch):
    width, height = 48, 8
    layer = nn.Linear(width, height, bias=False)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.fallback = Fallback()
    task.expected_nsamples = 10000.0
    task.nsamples = 9000

    calls = []
    original = recover_damped_hessian_factor

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr("gptqmodel.quantization.tetra.recover_damped_hessian_factor", record)
    result, loss = task.quantize_weight(layer.weight.data.float(), _spd(width, 13))

    assert result.stats["fallback"] is False
    assert task.fallback_used is False
    assert len(calls) == 1
    assert math.isfinite(loss)


def test_tail_absorbs_block_error():
    # The unquantized tail must receive the earlier blocks' error feedback:
    # the Hessian-weighted loss is lower than with the original tail.
    width, height = 125, 16
    layer = nn.Linear(width, height, bias=False)
    weight = layer.weight.data.float()
    hessian = _spd(width, 6)
    task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 64
    result, _ = task.quantize_weight(weight, hessian)
    rotation = TetraRotation(width, int(task.qcfg.rotation_seed))

    rotated_recon = rotation.apply_rows(result.quantized_weight.float()).to(torch.float64)
    rotated_source = rotation.apply_rows(weight).to(torch.float64)
    rotated_hessian = rotation.rotate_hessian(hessian).to(torch.float64)
    delta = rotated_recon - rotated_source

    def weighted_loss(error: torch.Tensor) -> float:
        return float((error @ rotated_hessian * error).sum())

    compensated = weighted_loss(delta)
    uncompensated = weighted_loss(delta.masked_fill(torch.arange(width) >= width - 5, 0.0))
    assert compensated < uncompensated


def test_config_rejects_incompatible_options():
    with pytest.raises(ValueError):
        TetraConfig(bits=4)
    with pytest.raises(ValueError):
        TetraConfig(group_size=128)
    with pytest.raises(ValueError):
        TetraConfig(desc_act=True)
    with pytest.raises(ValueError):
        TetraConfig(sym=False)
    with pytest.raises(ValueError):
        TetraConfig(search_effort="turbo")
    with pytest.raises(ValueError):
        TetraConfig(percdamp=1.5)
    config = TetraConfig()
    assert config.method is METHOD.TETRA
    assert config.format is FORMAT.TETRA
    assert config.bits == 2
    assert FORMAT.TETRA in TETRA_EXPORT_FORMATS
    kwargs = config.quant_linear_init_kwargs()
    assert kwargs["rotation_seed"] == config.rotation_seed
    assert kwargs["search_effort"] == config.search_effort
    assert "topk" not in kwargs


@pytest.mark.parametrize(
    "override", [{"sym": False}, {"desc_act": True}, {"group_size": 32}, {"search_effort": "paper"}],
)
def test_config_rejects_unused_dynamic_overrides(override):
    with pytest.raises(ValueError, match=r"dynamic overrides.*proj"):
        TetraConfig(dynamic={"+:proj": override}, offload=OffloadConfig(enabled=False))


def test_config_allows_dynamic_exclusion():
    config = TetraConfig(dynamic={"-:proj": {}}, offload=OffloadConfig(enabled=False))
    assert config.resolve_module_config("proj").excluded
    assert not config.resolve_module_config("other").excluded


def test_checkpoint_config_drops_legacy_tetra_overrides():
    payload = TetraConfig(offload=OffloadConfig(enabled=False)).to_dict()
    payload["dynamic"] = {
        "+:keep_proj": {"search_effort": "paper"},
        "+:skip_proj": {"percdamp": 0.15},
        "-:skip_proj": {},
    }
    config = TetraConfig.from_quant_config(payload)

    keep = config.resolve_module_config("keep_proj")
    assert not keep.excluded
    assert keep.source_pattern == "+:keep_proj"
    assert keep.get("search_effort", None) is None
    assert config.resolve_module_config("skip_proj").excluded


def test_config_round_trip_preserves_fields():
    config = TetraConfig(search_effort="paper", rotation_seed=99, percdamp=0.02)
    payload = config.to_dict()
    restored = TetraConfig(**payload)
    assert restored.search_effort == "paper"
    assert restored.rotation_seed == 99
    assert restored.percdamp == 0.02


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_config_rejects_a_non_finite_rotation_seed(bad):
    with pytest.raises((ValueError, TypeError, OverflowError)):
        TetraConfig(rotation_seed=bad, offload=OffloadConfig(enabled=False))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("method", ["tetra", "llvq"])
def test_pack_feedback_uses_the_owned_rotated_weights(device, method, monkeypatch):
    from gptqmodel.looper.llvq_processor import LLVQ
    from gptqmodel.quantization.config import CodeBookSearchConfig, LLVQConfig

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    generator = torch.Generator().manual_seed(9209)
    weight = torch.randn((8, 65), generator=generator).to(device)
    original = weight.clone()
    hessian = _spd(65, 19).to(device)
    layer = nn.Linear(65, 8, bias=False, device=device)
    if method == "llvq":
        task = LLVQ(layer, LLVQConfig(codebook_search=CodeBookSearchConfig("fast")))
    else:
        task = Tetra(layer, TetraConfig(search_effort="fast"))
    task.nsamples = 64

    prepare = task._prepare_rotation
    owned_storage = set()
    encode = task.encode_blocks
    first_block_storage = []

    def record_rotation(source, **kwargs):
        rotated, rotation = prepare(source, **kwargs)
        owned_storage.add(rotated.untyped_storage().data_ptr())
        return rotated, rotation

    def record_block(block, *args, **kwargs):
        first_block_storage.append(block.untyped_storage().data_ptr())
        return encode(block, *args, **kwargs)

    monkeypatch.setattr(task, "_prepare_rotation", record_rotation)
    monkeypatch.setattr(task, "encode_blocks", record_block)
    actual, _ = task.quantize_weight(weight, hessian, target_dtype=torch.float32)

    assert torch.equal(weight, original)
    assert torch.isfinite(actual.quantized_weight).all()
    assert len(first_block_storage) == 2
    assert set(first_block_storage) == owned_storage


def test_run_plan_declares_tetra_checkpointing():
    from gptqmodel.models import ProcessorStep
    from gptqmodel.models.quantization_run_plan import QuantizationRunPlan

    config = TetraConfig(offload=OffloadConfig(enabled=False))
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.TETRA,
        pack_backend=None,
        loop_backend=None,
        batch_size=1,
        needs_lora=False,
    )

    assert plan.processors == (ProcessorStep.TETRA,)
    assert plan.checkpoint_supported


def test_save_warning_names_gptqmodel_for_tetra():
    from gptqmodel.models.writer import hf_compat_warnings

    warnings = hf_compat_warnings(TetraConfig(offload=OffloadConfig(enabled=False)), FORMAT.TETRA)
    refused = [message for message in warnings if "GPT-QModel-only layout" in message]

    assert len(refused) == 1
    assert "`GPTQModel.load`" in refused[0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("width", [32, 48])
def test_tetra_quantize_keeps_fp32_rotation_and_codes_under_autocast(device, width, monkeypatch):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA BF16 support")
    generator = torch.Generator().manual_seed(28)
    weight = torch.empty(16, width).uniform_(-0.14, 0.14, generator=generator)
    inputs = torch.randn(128, width, generator=generator)
    inputs[:, :9] += 1.2 * inputs[:, 9:18]
    layer = nn.Linear(width, 16, bias=False, device=device)
    layer.weight.data.copy_(weight)
    inputs = inputs.to(device)
    config = TetraConfig(search_effort="fast", rotation_seed=5, offload=OffloadConfig(enabled=False))
    records = []
    original = TetraRotation.rotate_hessian_

    def validate_rotated_hessian(rotation, hessian):
        source = hessian.clone()
        result = original(rotation, hessian)
        walsh = torch.tensor(
            [[(-1) ** ((i & j).bit_count()) for j in range(rotation.m)] for i in range(rotation.m)],
            dtype=torch.float64,
        )
        basis = torch.kron(
            rotation.small.cpu().double().contiguous(),
            walsh / math.sqrt(rotation.m),
        ) * rotation.signs.cpu().double()
        expected = basis @ source.cpu().double() @ basis.T
        error = (result.cpu().double() - expected).norm() / expected.norm()
        records.append((result.dtype, float(error)))
        return result

    monkeypatch.setattr(TetraRotation, "rotate_hessian_", validate_rotated_hessian)

    def run(autocast):
        solver = Tetra(layer, config)
        solver.add_batch(inputs)
        with torch.autocast(device, enabled=autocast, dtype=torch.bfloat16):
            result, *_ = solver.quantize()
        return result

    expected = run(False)
    actual = run(True)

    assert len(records) == 2
    for dtype, error in records:
        assert dtype == torch.float32
        assert error <= 1e-6
    for attr in ("codes", "row_scales", "gain_centroids", "tail", "quantized_weight"):
        torch.testing.assert_close(getattr(actual, attr), getattr(expected, attr), rtol=0, atol=0)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_tetra_reconstruction_loss_widens_only_bounded_panels(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    rng = torch.Generator().manual_seed(9098)
    weight = torch.randn((329, 64), generator=rng).to(device)
    samples = torch.randn((73, 64), generator=rng).to(device)
    hessian = samples.T @ samples
    task = Tetra(nn.Linear(64, 329, bias=False, device=device), TetraConfig())
    task.nsamples = len(samples)
    counter = _LargestFloat64Allocation()
    with counter:
        result, loss = task.quantize_weight(weight, hessian, target_dtype=torch.float32)

    source = weight.double()
    expected = (result.quantized_weight.double() - source).square().sum() / source.square().sum()
    assert loss == pytest.approx(expected.item(), rel=1e-14)
    assert counter.largest < weight.numel()


@pytest.mark.parametrize("width", [192, 256])
def test_tetra_dequantize_releases_previous_tile(width, monkeypatch):
    from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear

    module = TetraLinear(bits=2, in_features=width, out_features=5, dtype=torch.float32)
    module.codes.random_(256, generator=torch.Generator().manual_seed(43))
    expected = module.dequantize_weight()
    module.DECODE_TILE_VALUES = 2 * width
    decode = module.decode_words
    previous = []

    def tracked_decode(*args, **kwargs):
        assert all(ref() is None for ref in previous)
        blocks, points = decode(*args, **kwargs)
        previous.extend((weakref.ref(blocks), weakref.ref(points)))
        return blocks, points

    monkeypatch.setattr(module, "decode_words", tracked_decode)
    assert torch.equal(module.dequantize_weight(), expected)
    assert len(previous) == 6
