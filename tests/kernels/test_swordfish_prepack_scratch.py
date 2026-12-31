# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Swordfish prepack layout, parity, and bounded-scratch regressions."""

from __future__ import annotations

from functools import lru_cache

import pytest
import torch

from gptqmodel.utils.swordfish import (
    swordfish_prepack_awq_B,
    swordfish_prepack_B,
    swordfish_runtime_available,
)


requires_swordfish = pytest.mark.skipif(
    not swordfish_runtime_available(),
    reason="Swordfish SM100/SM103/SM110 runtime required",
)


@lru_cache(maxsize=4)
def _block_maps(bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    words = 512 if bits == 4 else 1024
    tile_words = 128 if bits == 4 else 256
    k_map = torch.empty((words, 8 if bits == 4 else 4), dtype=torch.long)
    n_map = torch.empty_like(k_map)
    for word in range(words):
        tile = word // tile_words
        c = word % tile_words
        if bits == 4:
            th = c // 4
            warp = c % 4
            tc_col = th // 4
            tc_row = (th % 4) * 2
            cur_n = warp * 16 + tc_col
            k_offsets = (
                tc_row,
                tc_row + 8,
                tc_row,
                tc_row + 8,
                tc_row + 1,
                tc_row + 9,
                tc_row + 1,
                tc_row + 9,
            )
            n_offsets = (
                cur_n,
                cur_n,
                cur_n + 8,
                cur_n + 8,
                cur_n,
                cur_n,
                cur_n + 8,
                cur_n + 8,
            )
        else:
            th = c // 8
            warp = (c % 8) // 2
            sub = c % 2
            tc_col = th // 4
            tc_row = (th % 4) * 2
            cur_n = warp * 16 + tc_col + (8 if sub else 0)
            k_offsets = (tc_row, tc_row + 8, tc_row + 1, tc_row + 9)
            n_offsets = (cur_n, cur_n, cur_n, cur_n)
        for lane, (k_off, n_off) in enumerate(zip(k_offsets, n_offsets)):
            k_map[word, lane] = tile * 16 + k_off
            n_map[word, lane] = n_off
    return k_map, n_map


def _unpack_gptq(packed: torch.Tensor, bits: int) -> torch.Tensor:
    pack_factor = 32 // bits
    rows, columns = packed.shape
    codes = torch.empty(
        (rows * pack_factor, columns), dtype=torch.int64, device=packed.device
    )
    mask = (1 << bits) - 1
    for lane in range(pack_factor):
        codes[lane::pack_factor] = (
            packed.to(torch.int64) >> (lane * bits)
        ) & mask
    return codes


def _unpack_awq4(packed: torch.Tensor) -> torch.Tensor:
    order = (0, 4, 1, 5, 2, 6, 3, 7)
    rows, packed_columns = packed.shape
    codes = torch.empty(
        (rows, packed_columns * 8), dtype=torch.int64, device=packed.device
    )
    for logical, source in enumerate(order):
        codes[:, logical::8] = (
            packed.to(torch.int64) >> (source * 4)
        ) & 0xF
    return codes


def _pack_swordfish_reference(
    codes: torch.Tensor,
    bits: int,
    perm: torch.Tensor | None = None,
) -> torch.Tensor:
    if perm is not None:
        codes = codes[perm.to(codes.device).long()]
    k_map, n_map = _block_maps(bits)
    k_map = k_map.to(codes.device)
    n_map = n_map.to(codes.device)
    words = 512 if bits == 4 else 1024
    rows, columns = codes.shape
    out = torch.empty(
        (columns // 64, rows // 64, words),
        dtype=torch.int64,
        device=codes.device,
    )
    shifts = torch.arange(k_map.shape[1], device=codes.device) * bits
    for nb in range(columns // 64):
        for kb in range(rows // 64):
            block = codes[kb * 64 : (kb + 1) * 64, nb * 64 : (nb + 1) * 64]
            values = block[k_map, n_map]
            out[nb, kb] = (values << shifts).sum(dim=-1)
    return out.to(torch.int32)


def _peak_bytes(run) -> int:
    run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak


@requires_swordfish
@pytest.mark.cuda
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize(("in_features", "out_features"), [(64, 64), (128, 128), (192, 256), (256, 128)])
def test_swordfish_gptq_prepack_matches_torch_layout_oracle(
    bits: int, in_features: int, out_features: int
):
    torch.manual_seed(0)
    pack_factor = 32 // bits
    packed = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features // pack_factor, out_features),
        dtype=torch.int32,
        device="cuda",
    )
    perm = (
        torch.randperm(in_features, dtype=torch.int32, device="cuda")
        if bits == 4
        else None
    )
    expected = _pack_swordfish_reference(
        _unpack_gptq(packed, bits), bits, perm=perm
    )
    actual = swordfish_prepack_B(
        packed, in_features, out_features, num_bits=bits, perm=perm
    )
    assert torch.equal(actual, expected)


@requires_swordfish
@pytest.mark.cuda
@pytest.mark.parametrize(("in_features", "out_features"), [(64, 64), (128, 128), (192, 256), (256, 128)])
def test_swordfish_awq_prepack_matches_torch_layout_oracle(
    in_features: int, out_features: int
):
    torch.manual_seed(1)
    packed = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features, out_features // 8),
        dtype=torch.int32,
        device="cuda",
    )
    expected = _pack_swordfish_reference(_unpack_awq4(packed), 4)
    actual = swordfish_prepack_awq_B(
        packed, in_features, out_features, num_bits=4
    )
    assert torch.equal(actual, expected)


@requires_swordfish
@pytest.mark.cuda
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("awq", [False, True])
def test_swordfish_prepack_peak_holds_only_the_output_block_tensor(
    bits: int, awq: bool
):
    if awq and bits == 8:
        pytest.skip("Swordfish AWQ supports 4-bit weights only")
    in_features = out_features = 4096
    pack_factor = 32 // bits
    if awq:
        packed = torch.randint(
            -(2**31),
            2**31 - 1,
            (in_features, out_features // pack_factor),
            dtype=torch.int32,
            device="cuda",
        )
        def run():
            return swordfish_prepack_awq_B(
                packed, in_features, out_features, num_bits=bits
            )
    else:
        packed = torch.randint(
            -(2**31),
            2**31 - 1,
            (in_features // pack_factor, out_features),
            dtype=torch.int32,
            device="cuda",
        )
        def run():
            return swordfish_prepack_B(
                packed, in_features, out_features, num_bits=bits
            )
    packed_bytes = packed.numel() * packed.element_size()
    peak = _peak_bytes(run)
    # The output block tensor is exactly packed_bytes. Allow allocator block
    # rounding plus small CUDA launch bookkeeping, but not a second full plane.
    assert peak <= packed_bytes + 2 * 1024 * 1024, (
        f"prepack peak {peak / 1048576:.2f} MiB exceeds packed weight "
        f"{packed_bytes / 1048576:.2f} MiB plus 2 MiB"
    )
