# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch for the Tetra, SqueezeLLM and LLVQ codec paths."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import llvq_codec, squeezellm_codec, tetra_codec


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)


class LiveBytes(TorchDispatchMode):
    """Track the peak bytes of CPU tensors allocated inside one call."""

    def __init__(self):
        super().__init__()
        self._live = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            if tensor.device.type == "cpu" and tensor.numel() > 0:
                storage = tensor.untyped_storage()
                key = (storage.data_ptr(), storage.nbytes())
                self._live.setdefault(key, []).append(weakref.ref(tensor))
        for key, refs in list(self._live.items()):
            alive = [ref for ref in refs if ref() is not None]
            if alive:
                self._live[key] = alive
            else:
                del self._live[key]
        self.peak = max(self.peak, sum(key[1] for key in self._live))
        return output


def _peak_bytes(fn) -> int:
    fn()
    tracker = LiveBytes()
    with tracker:
        result = fn()
    del result
    return tracker.peak


def _tetra_inputs(count: int, seed: int = 17):
    generator = torch.Generator().manual_seed(seed)
    words = torch.randint(0, 1 << 48, (count,), dtype=torch.int64, generator=generator)
    scales = torch.rand(count, generator=generator) * 3 + 0.05
    centroids = torch.tensor([0.6, 1.4])
    return words, scales, centroids, tetra_codec.tetra_tables()


def test_tetra_decode_word_chunk_scratch_is_bounded():
    """A full-width decode must not materialize full-size coordinate scratch."""

    count = 32768
    words, scales, centroids, tables = _tetra_inputs(count)
    peak = _peak_bytes(
        lambda: tetra_codec.tetra_decode_words(words, scales, centroids, tables)
    )
    # The returned point and weight planes are 12 bytes per word.  Before the
    # word/coordinate chunking the decode held another full-size int64 point,
    # three int64 index planes and the scaled float plane (4.7x the output).
    output_bytes = count * tetra_codec.DIM * (8 + 4)
    assert peak <= 3 * output_bytes, f"decode held {peak / output_bytes:.2f}x output bytes"


def test_tetra_encode_chunk_scratch_is_bounded():
    """The trellis search must not retain all candidate path planes."""

    count = 1024
    generator = torch.Generator().manual_seed(19)
    blocks = torch.randn(count, tetra_codec.DIM, generator=generator)
    scales = torch.sqrt((blocks * blocks).sum(dim=1))
    centroids = torch.tensor([0.9, 1.1])
    tables = tetra_codec.tetra_tables()
    peak = _peak_bytes(
        lambda: tetra_codec.tetra_encode_blocks(
            blocks,
            scales,
            centroids,
            tables,
            scale_ratios=(1.0,),
            shrinks=(1.0, 0.7),
        )
    )
    # The previous search built [rows, 2, 2, 64, 16] and [rows, 64, 16]
    # tensors: about 211 MiB here.  The bounded path stays near 90 MiB.
    assert peak <= 120 * 2**20, f"encode peak was {peak / 2**20:.1f} MiB"


def test_squeezellm_pack_codes_chunk_scratch_is_bounded():
    """Packing a full-width layer must not materialize full int64 planes."""

    out_features, in_features = 4096, 4096
    codes = torch.randint(0, 16, (out_features, in_features), dtype=torch.int32)
    peak = _peak_bytes(lambda: squeezellm_codec.pack_codes(codes, 4))
    # The previous path held padded int64 codes, int64 words, unsigned words,
    # signed words and the int32 result together: about 256 MiB here.
    assert peak <= 180 * 2**20, f"pack_codes peak was {peak / 2**20:.1f} MiB"


def test_llvq_column_scales_chunk_scratch_is_bounded():
    """Column equalization must not allocate full normalized and square planes."""

    weight = torch.randn(4096, 2048, dtype=torch.bfloat16)
    peak = _peak_bytes(lambda: llvq_codec.llvq_column_scales(weight))
    # The previous path held abs, normalized and square full-size bf16 planes
    # beside the weight: about 32 MiB here.  Chunked row/column passes stay
    # near 20 MiB.
    assert peak <= 26 * 2**20, f"column scale peak was {peak / 2**20:.1f} MiB"


def test_tetra_decode_chunk_boundaries_match_full(monkeypatch):
    words, scales, centroids, tables = _tetra_inputs(37, seed=23)

    monkeypatch.setattr(tetra_codec, "_DECODE_WORD_BLOCK", 5)
    monkeypatch.setattr(tetra_codec, "_DECODE_POINT_BLOCK", 3)
    weights, points = tetra_codec.tetra_decode_words(
        words, scales, centroids, tables
    )
    fast_weights = tetra_codec.tetra_decode_weights(
        words, scales, centroids, tables
    )
    fast_points, fast_gains = tetra_codec._decode_points(words, tables)

    monkeypatch.setattr(tetra_codec, "_DECODE_WORD_BLOCK", 1000)
    monkeypatch.setattr(tetra_codec, "_DECODE_POINT_BLOCK", 1000)
    ref_weights, ref_points = tetra_codec.tetra_decode_words(
        words, scales, centroids, tables
    )
    ref_fast_weights = tetra_codec.tetra_decode_weights(
        words, scales, centroids, tables
    )
    ref_points_float, ref_gains = tetra_codec._decode_points(words, tables)

    assert torch.equal(points, ref_points)
    assert torch.equal(weights, ref_weights)
    assert torch.equal(fast_weights, ref_fast_weights)
    assert torch.equal(fast_points, ref_points_float)
    assert torch.equal(fast_gains, ref_gains)


def test_tetra_encode_block_chunks_match_full(monkeypatch):
    generator = torch.Generator().manual_seed(29)
    random_blocks = torch.randn(11, tetra_codec.DIM, generator=generator)
    tie_blocks = torch.stack(
        (
            torch.zeros(tetra_codec.DIM),
            torch.ones(tetra_codec.DIM),
            torch.tensor([1.0, -1.0] * (tetra_codec.DIM // 2)),
            torch.tensor([1.0, 0.0, -1.0, 0.0] * (tetra_codec.DIM // 4)),
        )
    )
    blocks = torch.cat((random_blocks, tie_blocks))
    scales = torch.sqrt((blocks * blocks).sum(dim=1))
    centroids = torch.tensor([0.9, 1.1])
    tables = tetra_codec.tetra_tables()

    def encode():
        return tetra_codec.tetra_encode_blocks(
            blocks,
            scales,
            centroids,
            tables,
            scale_ratios=(1.0,),
            shrinks=(1.0, 0.7),
        )

    monkeypatch.setattr(tetra_codec, "_ENCODE_BLOCK_BUDGET", 5)
    monkeypatch.setattr(tetra_codec, "_ENCODE_ROW_BUDGET", 11)
    chunked = encode()
    monkeypatch.setattr(tetra_codec, "_ENCODE_BLOCK_BUDGET", 16384)
    monkeypatch.setattr(tetra_codec, "_ENCODE_ROW_BUDGET", 16384)
    full = encode()
    for expected, actual in zip(full, chunked):
        assert torch.equal(actual, expected)


def test_squeezellm_pack_unpack_chunk_boundaries_match_full(monkeypatch):
    generator = torch.Generator().manual_seed(31)
    cases = (
        (torch.randint(0, 8, (5, 40), generator=generator, dtype=torch.int32), 3),
        (torch.randint(0, 16, (7, 65), generator=generator, dtype=torch.int32), 4),
    )
    for codes, bits in cases:
        monkeypatch.setattr(squeezellm_codec, "_PACK_TILE_VALUES", 13)
        monkeypatch.setattr(squeezellm_codec, "_UNPACK_TILE_VALUES", 7)
        packed = squeezellm_codec.pack_codes(codes, bits)
        unpacked = squeezellm_codec.unpack_codes(
            packed, codes.shape[0], codes.shape[1], bits
        )
        monkeypatch.setattr(squeezellm_codec, "_PACK_TILE_VALUES", 1 << 24)
        monkeypatch.setattr(squeezellm_codec, "_UNPACK_TILE_VALUES", 1 << 24)
        expected_packed = squeezellm_codec.pack_codes(codes, bits)
        expected_unpacked = squeezellm_codec.unpack_codes(
            expected_packed, codes.shape[0], codes.shape[1], bits
        )
        assert torch.equal(packed, expected_packed)
        assert torch.equal(unpacked, expected_unpacked)
        assert torch.equal(unpacked, codes)


def test_llvq_column_scales_chunk_boundaries_match_full(monkeypatch):
    generator = torch.Generator().manual_seed(37)
    weight = torch.randn(17, 11, generator=generator, dtype=torch.bfloat16)
    weight[0] = 0
    weight[:, 3] *= 1e-5
    monkeypatch.setattr(llvq_codec, "_COLUMN_SCALE_ROW_CHUNK", 3)
    monkeypatch.setattr(llvq_codec, "_COLUMN_SCALE_COL_CHUNK", 4)
    chunked = llvq_codec.llvq_column_scales(weight)
    monkeypatch.setattr(llvq_codec, "_COLUMN_SCALE_ROW_CHUNK", 1024)
    monkeypatch.setattr(llvq_codec, "_COLUMN_SCALE_COL_CHUNK", 512)
    full = llvq_codec.llvq_column_scales(weight)

    normalized = weight.abs()
    tiny = torch.finfo(weight.dtype).tiny
    row_peak = normalized.amax(dim=1, keepdim=True)
    live = row_peak[:, 0] != 0
    column_peak = normalized.amax(dim=0)
    normalized.div_(row_peak.clamp_min(tiny))
    normalized.div_(
        normalized.square().mean(dim=1, keepdim=True).sqrt().clamp_min(tiny)
    )
    if not bool(live.all()):
        normalized = normalized[live]
    typical = normalized.median(dim=0).values
    positive = typical[typical > 0]
    reference = positive.median()
    expected = (reference / typical.clamp_min(tiny)).clamp(
        1, llvq_codec.MAX_COLUMN_SCALE
    )
    expected = torch.where(
        (expected >= 2) & (column_peak <= torch.finfo(weight.dtype).max / expected),
        expected,
        1.0,
    )
    assert torch.equal(full, expected)
    assert torch.equal(chunked, expected)


def test_llvq_decode_matches_normalized_oracle():
    tables = llvq_codec.llvq_tables("cpu")
    generator = torch.Generator().manual_seed(41)
    count = 8200  # crosses the CPU decode batch size
    words = torch.randint(
        0, llvq_codec.SHAPE_COUNT, (count,), dtype=torch.int64, generator=generator
    )
    words[0] = 0
    words[-1] = llvq_codec.SHAPE_COUNT - 1
    scales = torch.rand(count, generator=generator) * 4 + 0.05
    gains = torch.tensor([0.6, 1.4])

    decoded, gain = llvq_codec.llvq_decode_words(words, scales, gains, tables)
    shape = words & (llvq_codec.GAIN_BIT - 1)
    coset = torch.searchsorted(tables.offsets[1:], shape, right=True)
    points = llvq_codec._walk(
        tables, coset, rank=shape - tables.offsets[coset]
    ).to(torch.float32)
    direction = torch.nn.functional.normalize(points, dim=1)
    expected = direction * (scales * gains[gain])[:, None]
    assert torch.equal(decoded, expected)
    assert torch.equal(gain, words >> 47)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_tetra_decode_cuda_peak_is_bounded():
    device = torch.device("cuda:0")
    count = 174762
    words, scales, centroids, _ = _tetra_inputs(count)
    words = words.to(device)
    scales = scales.to(device)
    centroids = centroids.to(device)
    tables = tetra_codec.tetra_tables(device)

    def measure(fn):
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del output
        torch.cuda.empty_cache()
        return peak

    peak = measure(
        lambda: tetra_codec.tetra_decode_words(
            words, scales, centroids, tables
        )
    )
    # The previous full-word decode peaked at about 284 MiB for this tile.
    assert peak <= 220 * 2**20, f"CUDA decode peak was {peak / 2**20:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_llvq_decode_cuda_peak_is_bounded():
    device = torch.device("cuda:0")
    tables = llvq_codec.llvq_tables(device)
    generator = torch.Generator(device=device).manual_seed(43)
    count = 174762
    words = torch.randint(
        0, llvq_codec.SHAPE_COUNT, (count,), dtype=torch.int64,
        generator=generator, device=device,
    )
    scales = torch.rand(count, generator=generator, device=device) * 4 + 0.05
    gains = torch.tensor([0.6, 1.4], device=device)

    def measure(fn):
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del output
        torch.cuda.empty_cache()
        return peak

    peak = measure(
        lambda: llvq_codec.llvq_decode_words(words, scales, gains, tables)
    )
    # The previous batch-normalize path peaked near 66 MiB for this tile.
    assert peak <= 48 * 2**20, f"CUDA LLVQ decode peak was {peak / 2**20:.1f} MiB"
