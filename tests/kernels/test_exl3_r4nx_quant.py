# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The native R4NX tile encoder against the torch reference encoder.

``quantize_tiles_r4nx`` (gptqmodel_ext/exllamav3/quant/r4nx_quant.cu) is the
device version of ``encode_r4nx_states``: the same Viterbi over the packed
bitstream, with the same fp32 cost arithmetic and the same (cost, state) tie
break. It builds for CUDA SM80+ and for ROCm RDNA4 (gfx1200/gfx1201).

* 3.5 and 4.0 bpw search every overlap prefix, so the kernel must return the
  reference's suffixes and values exactly.
* 2.5 and 3.0 bpw keep a beam (128, or 32 for the scale search); the error must
  match the reference's to within 1%.
* The values the kernel reports must be the decode of the suffixes it reports,
  and ``quantize_tiles`` must dispatch to it, falling back to the reference
  where the kernel cannot run.
"""

from __future__ import annotations

import pytest
import torch


R4NX_RATES = {10: 2.5, 12: 3.0, 14: 3.5, 16: 4.0}
STEPS = 64


def _supported_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.version.hip is not None:
        from gptqmodel.utils import arch

        return arch.is_rdna4(torch.cuda.current_device())
    return torch.cuda.get_device_capability() >= (8, 0)


gpu = pytest.mark.skipif(not _supported_gpu(), reason="CUDA SM80+ or ROCm RDNA4 GPU required")


@pytest.fixture(scope="module")
def ops():
    from gptqmodel.exllamav3.ext import prewarm_exllamav3_extension

    assert prewarm_exllamav3_extension()
    return torch.ops.gptqmodel_exllamav3


def _tiles(kv: int, count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed + kv)
    return torch.randn(count, 256, device="cuda", generator=generator)


def _encode(ops, tiles: torch.Tensor, kv: int, scale_search: bool):
    values = torch.empty_like(tiles)
    codes = torch.empty_like(tiles, dtype=torch.int16)
    ops.quantize_tiles_r4nx(tiles, values, codes, kv, scale_search)
    return values, codes


def _fields(codes: torch.Tensor, kv: int) -> torch.Tensor:
    return codes[:, :STEPS].to(torch.int64) & ((1 << kv) - 1)


def _decode_fields(fields: torch.Tensor, kv: int) -> torch.Tensor:
    from gptqmodel.exllamav3.r4nx import decode_r4nx_states

    state = torch.zeros(fields.shape[0], dtype=torch.int64, device=fields.device)
    values = []
    for step in range(STEPS):
        state = ((state << kv) | fields[:, step]) & ((1 << (32 - kv)) - 1)
        values.append(decode_r4nx_states(state))
    return torch.stack(values, 1).reshape(fields.shape[0], 256)


@gpu
@pytest.mark.parametrize("kv", (14, 16))
@pytest.mark.parametrize("scale_search", (False, True))
def test_exhaustive_rates_match_the_reference_exactly(ops, kv, scale_search):
    from gptqmodel.exllamav3.r4nx import encode_r4nx_states

    tiles = _tiles(kv, 48, 9100)
    values, codes = _encode(ops, tiles, kv, scale_search)
    # The scale search's narrower beam cannot narrow an exhaustive search.
    expected_values, expected_fields = encode_r4nx_states(tiles, kv, beam=32 if scale_search else None)
    assert torch.equal(_fields(codes, kv), expected_fields)
    assert torch.equal(values, expected_values)


@gpu
@pytest.mark.parametrize("kv", (10, 12))
@pytest.mark.parametrize("scale_search", (False, True))
def test_beam_rates_match_the_reference_error(ops, kv, scale_search):
    from gptqmodel.exllamav3.r4nx import encode_r4nx_states

    tiles = _tiles(kv, 64, 9200)
    values, _ = _encode(ops, tiles, kv, scale_search)
    expected_values, _ = encode_r4nx_states(tiles, kv, beam=32 if scale_search else 128)
    mse = (values - tiles).square().mean().item()
    expected = (expected_values - tiles).square().mean().item()
    assert abs(mse - expected) <= 0.01 * expected, (mse, expected)


@gpu
@pytest.mark.parametrize("kv", tuple(R4NX_RATES))
@pytest.mark.parametrize("scale_search", (False, True))
def test_values_are_the_decode_of_the_returned_suffixes(ops, kv, scale_search):
    tiles = _tiles(kv, 96, 9300) * 0.7
    values, codes = _encode(ops, tiles, kv, scale_search)
    assert torch.equal(_decode_fields(_fields(codes, kv), kv), values)
    # Only the first quarter of each 256-wide index row carries fields.
    assert not codes[:, STEPS:].any()


@gpu
@pytest.mark.parametrize("kv", tuple(R4NX_RATES))
def test_a_codebook_tile_encodes_to_its_own_fields(ops, kv):
    """Every step of an exact R4NX decode has a zero-error path to follow."""

    from gptqmodel.exllamav3.r4nx import decode_r4nx_states, pack_r4nx_states, unpack_r4nx_states

    generator = torch.Generator(device="cuda").manual_seed(9400 + kv)
    fields = torch.randint(0, 1 << kv, (8, STEPS), generator=generator, device="cuda", dtype=torch.int64)
    source = decode_r4nx_states(unpack_r4nx_states(pack_r4nx_states(fields, kv))).reshape(8, 256)
    values, codes = _encode(ops, source.contiguous(), kv, False)
    assert torch.equal(values, source)
    assert torch.equal(_fields(codes, kv), fields)


@gpu
@pytest.mark.parametrize("rate", tuple(R4NX_RATES.values()))
def test_quantize_tiles_dispatches_to_the_native_encoder(ops, monkeypatch, rate):
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as quant

    def refuse(*_args, **_kwargs):
        raise AssertionError("the torch reference must not run when the native encoder is available")

    monkeypatch.setattr(quant, "encode_r4nx_states", refuse)
    kv = int(4 * rate)
    tiles = _tiles(kv, 40, 9500)
    values, codes = quant.quantize_tiles(tiles, {"K": rate, "r4nx": True})
    expected_values, expected_codes = _encode(ops, tiles, kv, False)
    assert torch.equal(values, expected_values)
    assert torch.equal(codes, expected_codes)


def test_quantize_tiles_falls_back_to_the_reference_without_the_kernel():
    """CPU tiles (or a host without the extension) keep the torch encoder."""

    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as quant
    from gptqmodel.exllamav3.r4nx import encode_r4nx_states

    tiles = torch.randn(2, 256, generator=torch.Generator().manual_seed(9600))
    assert quant._r4nx_native_encoder(tiles) is None
    values, codes = quant.quantize_tiles(tiles, {"K": 4.0, "r4nx": True})
    expected_values, expected_fields = encode_r4nx_states(tiles, 16)
    assert torch.equal(values, expected_values)
    assert torch.equal(_fields(codes, 16), expected_fields)
    assert not codes[:, STEPS:].any()
