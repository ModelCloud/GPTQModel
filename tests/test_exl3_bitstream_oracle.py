# SPDX-License-Identifier: Apache-2.0
"""Independent Torch decoder for the serialized EXL3 trellis bitstream.

The decoder reads the bitstream without the CUDA unpack/reconstruct helpers and
checks ``ExllamaV3TorchLinear``'s state unpacking and MCG codebook decode.
"""
from __future__ import annotations

import pytest
import torch


def oracle_states(trellis):
    """Read circular 16-bit states from MSB-first symbols, including word swap."""
    bits = trellis.shape[-1] // 16
    words = (trellis.detach().cpu().to(torch.int64) & 65535).reshape(-1, 16 * bits)
    result = []
    # Each uint32 in the file holds its two uint16 words in reversed order.
    # Materializing bits makes this decoder independent of CUDA funnel shifts.
    bit_positions = torch.arange(15, -1, -1)
    ends = torch.arange(256) * bits + bits
    windows = (ends[:, None] - 16 + torch.arange(16)[None, :]) % (256 * bits)
    significance = 1 << bit_positions
    for chunk in words.split(256):
        stream = chunk.reshape(-1, 16 * bits // 2, 2).flip(-1).reshape(-1, 16 * bits)
        stream = ((stream[..., None] >> bit_positions) & 1).reshape(-1, 256 * bits)
        states = (stream[:, windows] * significance).sum(-1)
        result.append(states.to(torch.int32))
    return torch.cat(result).reshape(*trellis.shape[:2], 256)


def oracle_inner(packed):
    """Independent MCG/FP16 codebook decode and tensor-core tile permutation."""
    states = oracle_states(packed['trellis']).to(torch.int64)
    scrambled = (states * 0xCBAC1FED) & 0xFFFFFFFF
    half_bits = ((scrambled & 0x8FFF8FFF) ^ 0x3B603B60)
    halves = torch.stack((half_bits & 65535, half_bits >> 16), -1).to(torch.uint16).contiguous()
    values = halves.view(torch.float16).sum(-1, dtype=torch.float16)
    # Stored fragment order -> each 16x16 tile's row-major order.
    row_major = [0] * 256
    for lane in range(32):
        r, c = (lane % 4) * 2, lane // 4
        coords = [(r,c),(r+1,c),(r+8,c),(r+9,c),
                  (r,c+8),(r+1,c+8),(r+8,c+8),(r+9,c+8)]
        for element,(row,col) in enumerate(coords):
            row_major[row * 16 + col] = lane * 8 + element
    tiles = values[..., row_major]
    k16,n16 = tiles.shape[:2]
    return tiles.reshape(k16,n16,16,16).permute(0,2,1,3).reshape(k16 * 16,n16 * 16).contiguous()


@pytest.mark.cpu
def test_independent_bitstream_decoder_matches_clean_room_reference():
    # CPU validation checks both K2 and K6 and uint16 endpoints.
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    gen = torch.Generator().manual_seed(19)
    for bits in (2,6):
        trellis = torch.randint(-32768,32768,(8,40,16 * bits),generator=gen,dtype=torch.int16)
        trellis.reshape(-1)[:8] = torch.tensor([0,1,32767,-32768,-1,0x5555,-21846,31],dtype=torch.int16)
        packed = {'trellis': trellis,'suh': torch.ones(128,dtype=torch.float16),
                      'svh': torch.ones(640,dtype=torch.float16),
                      'mcg': torch.tensor(0xCBAC1FED,dtype=torch.uint32).view(torch.int32)}
        reference = ExllamaV3TorchLinear.from_tensors(in_features=128,out_features=640,name='oracle',tensors=packed)
        assert torch.equal(oracle_states(trellis).long(),reference._unpack_indices())
        # This prior clean-room reference emits FP32 codebook sums. Account
        # explicitly for the specified CUDA half addition, then compare bits.
        assert torch.equal(oracle_inner(packed),reference.get_inner_weight_tensor().half())
