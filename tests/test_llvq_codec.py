# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear
from gptqmodel.quantization.llvq_codec import (
    GAIN_BIT,
    RADIUS_SQUARED,
    SHAPE_COUNT,
    _walk,
    llvq_decode_words,
    llvq_encode_blocks,
    llvq_tables,
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_llvq_shell_indices(device):
    t = llvq_tables(torch.device(device))
    random = torch.randint(SHAPE_COUNT, (512,), generator=torch.Generator().manual_seed(47)).to(device)
    ranks = torch.cat((t.offsets[:-1], t.offsets[1:] - 1, random))
    coset = torch.searchsorted(t.offsets[1:], ranks, right=True)
    points = _walk(t, coset, rank=ranks - t.offsets[coset])
    assert (points.square().sum(1) <= RADIUS_SQUARED).all()
    residue = (coset // 4096)[:, None] + 2 * t.golay[coset % 4096].long()
    assert ((points - residue) % 4 == 0).all()
    assert ((((points - residue) // 4).sum(1) % 2) == coset // 4096).all()
    assert torch.equal(_walk(t, coset, points=points), ranks)
    # Extreme legal coordinate sequences in the all-zero and all-one Golay cosets.
    assert points[0].tolist() == [-12, -4, -4, -4] + [0] * 20
    all_ones = int(t.golay.sum(1).argmax())
    assert points[8192 + 4096 + all_ones].tolist() == [11, 7] + [-1] * 22

    blocks = torch.randn(257, 24, generator=torch.Generator().manual_seed(15)).to(device)
    blocks[0].zero_()
    scales = blocks.new_full((257,), 5.)
    gains = blocks.new_tensor([0.8, 1.2])
    words, _, _ = llvq_encode_blocks(blocks, scales, gains, t, scale_ratios=(1.,), shrinks=(1., 0.7))
    decoded, gain = llvq_decode_words(words, scales, gains, t)
    assert torch.equal(decoded[0], blocks[0])
    assert gain.unique().numel() == 2
    assert (blocks - decoded).square().sum() < 0.3 * blocks.square().sum()


def test_llvq_rejects_reserved_shape_index():
    layer = LLVQLinear(bits=2, in_features=24, out_features=1)
    word = SHAPE_COUNT | GAIN_BIT
    layer.codes[0, 0] = torch.tensor(list(word.to_bytes(6, "little")))
    with pytest.raises(ValueError, match="invalid shell index"):
        layer.post_init()
