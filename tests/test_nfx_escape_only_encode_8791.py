# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_nfx import core, nf28, nf57


@pytest.mark.parametrize(("codec", "dtype", "exponent"), [
    (nf28, torch.float32, 40), (nf57, torch.float64, 100),
])
def test_nfx_encoder_skips_bit_planes_for_all_escape_chunks(monkeypatch, codec, dtype, exponent):
    weight = torch.full((32, 64), -1.0, dtype=dtype)
    # First two complete chunks are escaped, last two stay entirely ordinary.
    weight[:16, ::2] = 2.0 ** exponent
    weight[:16, 1::2] = -2.0 ** -exponent
    original = core._pack_fixed
    packed_planes = []

    def capture(values, width):
        packed_planes.append((values.shape[0], width))
        return original(values, width)

    monkeypatch.setattr(core, "_pack_fixed", capture)
    packed, escapes, base = core.encode_matrix(weight, codec.SPEC, chunk_groups=64)
    assert escapes.shape == (128, 8)
    assert torch.equal(codec.decode(packed, escapes, base), weight)
    assert torch.equal(escapes, weight[:16].contiguous().view(codec.SPEC.int_dtype).reshape(-1, 8))
    assert packed_planes == [(64, 1 + codec.SPEC.delta_bits), (64, codec.SPEC.mantissa_bits)] * 2
