# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded scratch and parity for the EXL3 Python codebook helpers.

The Q4NX/R4NX unpack, decode, pack and Viterbi helpers are used by the torch
EXL3 backend and by the portable encoder fallback.  These tests pin the
chunked implementations against the original whole-tensor arithmetic and
measure peak scratch on CPU and CUDA.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.exllamav3 import q4nx, r4nx


def _devices():
    cases = [pytest.param("cpu", id="cpu", marks=pytest.mark.cpu)]
    if torch.cuda.is_available():
        cases.append(pytest.param("cuda", id="cuda", marks=pytest.mark.cuda))
    return cases


def _cpu_peak_extra_mb(fn, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            fn()
        prof.export_memory_timeline(str(tmp_path / "memory.json"), device="cpu")
        _, sizes = prof.mem_tl._coalesce_timeline("cpu")
    totals = [sum(row) for row in sizes]
    return (max(totals) - totals[0]) / 2**20


def _cuda_peak_extra_mb(fn):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return (peak - baseline) / 2**20


def _reference_unpack(packed):
    kv = packed.shape[-1] // 4
    halves = packed.to(torch.int64) & 0xFFFF
    words = halves[..., 0::2] | (halves[..., 1::2] << 16)
    end = kv * torch.arange(1, 65, device=packed.device)
    index = (end - 1) // 32
    shift = 32 * (index + 1) - end
    previous = torch.where(index > 0, words[..., (index - 1).clamp_min(0)], 0)
    window = (previous << 32) | words[..., index]
    return (window >> shift) & ((1 << (32 - kv)) - 1)


def _reference_decode_q4nx(states):
    product = states * q4nx.Q4NX_MULTIPLIER
    shifts = torch.arange(0, 32, 8, device=states.device)
    octets = product.unsqueeze(-1) >> shifts
    values = ((octets >> 4) & 15) + (octets & 15) - 15
    return values.flatten(-2).float() * q4nx._Q4NX_ALPHA


def _reference_decode_r4nx(states):
    raw = states.to(torch.int64)
    raw = raw & (0xFFFF if states.dtype == torch.int16 else 0xFFFFFFFF)
    product = (raw * r4nx.R4NX_MULTIPLIER) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, 8, dtype=torch.int64, device=states.device)
    octets = (product.unsqueeze(-1) >> shifts) & 0xFF
    levels = torch.where(octets < 128, octets, octets - 256)
    return levels.to(torch.float32) * r4nx.R4NX_ALPHA


def _reference_pack(suffixes, kv):
    device = suffixes.device
    fields = suffixes.to(torch.int64) & ((1 << kv) - 1)
    bit_shifts = torch.arange(kv - 1, -1, -1, dtype=torch.int64, device=device)
    bits = ((fields.unsqueeze(-1) >> bit_shifts) & 1).reshape(-1, 64 * kv)
    words = bits.reshape(-1, 2 * kv, 32)
    word_weights = torch.arange(31, -1, -1, dtype=torch.int64, device=device)
    words = (words * (1 << word_weights)).sum(-1).to(torch.int64)
    low = (words & 0xFFFF).to(torch.int16)
    high = (words >> 16).to(torch.int16)
    return torch.stack((low, high), dim=-1).reshape(-1, 4 * kv)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("kv", [10, 12, 14, 16])
def test_q4nx_chunked_helpers_match_reference(monkeypatch, device, kv):
    """Force many small chunks and compare every element to whole-tensor math."""
    monkeypatch.setattr(q4nx, "_UNPACK_CHUNK_STATES", 128)
    monkeypatch.setattr(q4nx, "_DECODE_CHUNK_STATES", 128)
    generator = torch.Generator().manual_seed(1400 + kv)
    packed = torch.randint(
        -32768, 32767, (5, 7, 4 * kv), dtype=torch.int16, generator=generator
    ).to(device)
    # A non-contiguous leading slice must take the same path.
    for tiles in (packed, packed[::2]):
        actual = q4nx.unpack_q4nx_states(tiles)
        expected = _reference_unpack(tiles)
        assert torch.equal(actual, expected)
        decoded = q4nx.decode_q4nx_states(actual)
        assert torch.equal(decoded, _reference_decode_q4nx(actual))
        assert torch.equal(q4nx.decode_q4nx_states(actual[:, ::2]), _reference_decode_q4nx(actual[:, ::2]))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("shape", [(0,), (17,), (0, 64), (4, 64), (3, 5, 64)])
def test_q4nx_decode_shapes(device, shape):
    states = torch.zeros(shape, dtype=torch.int64, device=device)
    out = q4nx.decode_q4nx_states(states)
    expected_shape = (*shape[:-1], shape[-1] * 4)
    assert out.shape == expected_shape
    if states.numel():
        assert torch.equal(out, _reference_decode_q4nx(states))


@pytest.mark.parametrize(
    ("packed_shape", "kv"),
    [((0, 3, 56), 14), ((2, 0, 64), 16)],
)
def test_q4nx_unpack_empty_leading_shape(packed_shape, kv):
    packed = torch.empty(packed_shape, dtype=torch.int16)
    out = q4nx.unpack_q4nx_states(packed)
    assert out.shape == (*packed_shape[:-1], 64)
    assert out.numel() == 0


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("kv", [10, 12, 14, 16])
def test_r4nx_unpack_decode_chunks_match_reference(monkeypatch, device, kv):
    monkeypatch.setattr(r4nx, "_DECODE_CHUNK_STATES", 7)
    generator = torch.Generator().manual_seed(2400 + kv)
    packed = torch.randint(
        -32768, 32767, (3, 4, 4 * kv), dtype=torch.int16, generator=generator
    ).to(device)
    encoded = r4nx.unpack_r4nx_states(packed)
    assert torch.equal(encoded, _reference_unpack(packed))
    decoded = r4nx.decode_r4nx_states(encoded)
    assert torch.equal(decoded, _reference_decode_r4nx(encoded))

    int16_states = torch.randint(
        -32768, 32767, (17,), dtype=torch.int16, generator=generator
    ).to(device)
    assert torch.equal(
        r4nx.decode_r4nx_states(int16_states), _reference_decode_r4nx(int16_states)
    )
    empty = torch.empty((0, 4), dtype=torch.int64, device=device)
    assert r4nx.decode_r4nx_states(empty).shape == (0, 4, 4)
    assert r4nx.unpack_r4nx_states(
        torch.empty((0, 4 * kv), dtype=torch.int16, device=device)
    ).shape == (0, 64)


@pytest.mark.parametrize(
    ("shape", "kv"),
    [((17,), 16), ((4, 64), 14), ((3, 5, 64), 12), ((0, 64), 10)],
)
def test_r4nx_decode_chunking_preserves_shape(monkeypatch, shape, kv):
    monkeypatch.setattr(r4nx, "_DECODE_CHUNK_STATES", 5)
    generator = torch.Generator().manual_seed(3400 + kv)
    states = torch.randint(0, 1 << kv, shape, dtype=torch.int64, generator=generator)
    out = r4nx.decode_r4nx_states(states)
    assert out.shape == (*shape, 4)
    if states.numel():
        assert torch.equal(out, _reference_decode_r4nx(states))


@pytest.mark.parametrize(
    ("device", "kv"), [(d, kv) for d in ("cpu",) for kv in (10, 12, 14, 16)]
)
def test_r4nx_pack_chunks_match_reference(monkeypatch, device, kv):
    monkeypatch.setattr(r4nx, "_PACK_CHUNK_ROWS", 7)
    generator = torch.Generator().manual_seed(4400 + kv)
    fields = torch.randint(
        0, 1 << kv, (20, 64), dtype=torch.int64, generator=generator
    ).to(device)
    packed = r4nx.pack_r4nx_states(fields, kv)
    assert torch.equal(packed, _reference_pack(fields, kv))
    # Non-contiguous rows.
    noncontiguous = fields[::2]
    assert torch.equal(
        r4nx.pack_r4nx_states(noncontiguous, kv), _reference_pack(noncontiguous, kv)
    )
    empty = torch.empty((0, 64), dtype=torch.int64, device=device)
    assert r4nx.pack_r4nx_states(empty, kv).shape == (0, 4 * kv)


@pytest.mark.parametrize(
    ("device", "kv"),
    [(d, kv) for d in ("cpu", "cuda") for kv in (10, 12, 14, 16)],
)
def test_r4nx_encode_chunk_budget_matches_single_chunk(monkeypatch, device, kv):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    generator = torch.Generator(device=device).manual_seed(5400 + kv)
    tiles = torch.randn(4, 256, device=device, generator=generator)
    expected_values, expected_suffixes = r4nx.encode_r4nx_states(tiles, kv)
    # One tile per chunk; tiles are independent, so every field must be equal.
    monkeypatch.setattr(r4nx, "_VITERBI_STATE_BUDGET", 1)
    values, suffixes = r4nx.encode_r4nx_states(tiles, kv)
    assert torch.equal(values, expected_values)
    assert torch.equal(suffixes, expected_suffixes)


def test_r4nx_encode_empty_tiles():
    values, suffixes = r4nx.encode_r4nx_states(torch.empty(0, 256), 12)
    assert values.shape == (0, 256)
    assert suffixes.shape == (0, 64)


@pytest.mark.cpu
def test_q4nx_unpack_cpu_peak_is_bounded(tmp_path):
    packed = torch.randint(-32768, 32767, (64, 64, 56), dtype=torch.int16)
    peak = _cpu_peak_extra_mb(lambda: q4nx.unpack_q4nx_states(packed), tmp_path)
    assert peak <= 8.0, f"Q4NX unpack CPU peak {peak:.1f} MiB exceeds 8.0 MiB"


@pytest.mark.cpu
def test_q4nx_decode_cpu_peak_is_bounded(tmp_path):
    states = torch.randint(0, 1 << 18, (64, 64, 64), dtype=torch.int64)
    peak = _cpu_peak_extra_mb(lambda: q4nx.decode_q4nx_states(states), tmp_path)
    assert peak <= 26.0, f"Q4NX decode CPU peak {peak:.1f} MiB exceeds 26.0 MiB"


@pytest.mark.cpu
def test_r4nx_decode_cpu_peak_is_bounded(tmp_path):
    states = torch.randint(0, 1 << 16, (64, 64, 64), dtype=torch.int64)
    peak = _cpu_peak_extra_mb(lambda: r4nx.decode_r4nx_states(states), tmp_path)
    assert peak <= 22.0, f"R4NX decode CPU peak {peak:.1f} MiB exceeds 22.0 MiB"


@pytest.mark.cpu
def test_r4nx_pack_cpu_peak_is_bounded(tmp_path):
    fields = torch.randint(0, 1 << 16, (1024, 64), dtype=torch.int64)
    peak = _cpu_peak_extra_mb(lambda: r4nx.pack_r4nx_states(fields, 16), tmp_path)
    assert peak <= 12.0, f"R4NX pack CPU peak {peak:.1f} MiB exceeds 12.0 MiB"


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("kv", "bound"),
    [(10, 12.0), (12, 40.0), (14, 25.0), (16, 6.0)],
)
def test_r4nx_encode_cpu_peak_is_bounded(tmp_path, kv, bound):
    tiles = torch.randn(2, 256)
    peak = _cpu_peak_extra_mb(
        lambda: r4nx.encode_r4nx_states(tiles, kv), tmp_path
    )
    assert peak <= bound, f"R4NX encode kv={kv} CPU peak {peak:.1f} MiB exceeds {bound} MiB"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_q4nx_unpack_cuda_peak_is_bounded():
    packed = torch.randint(-32768, 32767, (256, 256, 56), dtype=torch.int16, device="cuda")
    peak = _cuda_peak_extra_mb(lambda: q4nx.unpack_q4nx_states(packed))
    assert peak <= 90.0, f"Q4NX unpack CUDA peak {peak:.1f} MiB exceeds 90.0 MiB"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_q4nx_decode_cuda_peak_is_bounded():
    states = torch.randint(
        0, 1 << 18, (256, 256, 64), dtype=torch.int64, device="cuda"
    )
    peak = _cuda_peak_extra_mb(lambda: q4nx.decode_q4nx_states(states))
    assert peak <= 220.0, f"Q4NX decode CUDA peak {peak:.1f} MiB exceeds 220.0 MiB"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_r4nx_decode_cuda_peak_is_bounded():
    states = torch.randint(
        0, 1 << 16, (256, 256, 64), dtype=torch.int64, device="cuda"
    )
    peak = _cuda_peak_extra_mb(lambda: r4nx.decode_r4nx_states(states))
    assert peak <= 200.0, f"R4NX decode CUDA peak {peak:.1f}MiB exceeds 200.0 MiB"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_r4nx_pack_cuda_peak_is_bounded():
    fields = torch.randint(
        0, 1 << 16, (4096, 64), dtype=torch.int64, device="cuda"
    )
    peak = _cuda_peak_extra_mb(lambda: r4nx.pack_r4nx_states(fields, 16))
    assert peak <= 30.0, f"R4NX pack CUDA peak {peak:.1f} MiB exceeds 30.0 MiB"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kv", "bound"), [(10, 45.0), (12, 120.0), (14, 80.0), (16, 25.0)]
)
def test_r4nx_encode_cuda_peak_is_bounded(kv, bound):
    tiles = torch.randn(8, 256, device="cuda")
    peak = _cuda_peak_extra_mb(
        lambda: r4nx.encode_r4nx_states(tiles, kv)
    )
    assert peak <= bound, f"R4NX encode kv={kv} CUDA peak {peak:.1f} MiB exceeds {bound} MiB"
