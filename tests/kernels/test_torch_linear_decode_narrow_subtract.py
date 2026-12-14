# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The Torch decode must not widen both operands before subtracting.

``_decode_248_weight`` decodes a BF16 activation from FP16 scales. Its wide
branch used to materialize two full FP32 operands (the packed code tensor and
the gathered zero points) and subtract them there. The difference of two small
integers is exact in the narrow dequant dtype, so widening only the difference
is bitwise identical and avoids the two full-size temporaries. This test pins
that equivalence against an independent unpacker.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import _decode_248_weight


BITS = 4
GROUP_SIZE = 32
IN_FEATURES = 256
OUT_FEATURES = 64
PACK_FACTOR = 32 // BITS
MAXQ = (1 << BITS) - 1


def _packed_operands(dtype: torch.dtype):
    generator = torch.Generator().manual_seed(7)
    groups = IN_FEATURES // GROUP_SIZE
    # Packed words are int32, ``PACK_FACTOR`` codes per word along the input.
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (IN_FEATURES // PACK_FACTOR, OUT_FEATURES),
        generator=generator,
        dtype=torch.int32,
    )
    zeros = torch.randint(
        0, MAXQ + 1, (groups, OUT_FEATURES), generator=generator, dtype=torch.int8
    )
    scales = (
        torch.rand(groups, OUT_FEATURES, generator=generator) * 0.02 + 1e-4
    ).to(torch.float16)
    g_idx = (torch.arange(IN_FEATURES, dtype=torch.int32) // GROUP_SIZE).to(torch.int64)
    shifts = torch.tensor(
        list(range(0, 32, BITS)), dtype=torch.int32
    ).unsqueeze(0).unsqueeze(-1)
    return qweight, zeros, scales, g_idx, shifts, dtype


def _unpack_codes(qweight: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Independent unpacker: one shift-and-mask pass per nibble position."""

    rows = []
    for shift in shifts.flatten().tolist():
        rows.append((qweight >> shift) & MAXQ)
    return torch.stack(rows, dim=1).reshape(IN_FEATURES, OUT_FEATURES)


@pytest.mark.parametrize("decode_dtype", [torch.bfloat16, torch.float16])
def test_wide_decode_matches_the_independent_oracle(decode_dtype):
    qweight, zeros, scales, g_idx, shifts, _ = _packed_operands(decode_dtype)
    codes = _unpack_codes(qweight, shifts)
    expected = (
        scales.float()[g_idx] * (codes.float() - zeros.float()[g_idx])
    ).to(decode_dtype)

    actual = _decode_248_weight(
        qweight,
        zeros,
        g_idx,
        scales,
        pack_factor=PACK_FACTOR,
        wf_unsqueeze_neg_one=shifts,
        dequant_dtype=torch.int8,
        maxq=MAXQ,
        in_features=IN_FEATURES,
        decode_dtype=decode_dtype,
        num_itr=1,
    )

    assert torch.equal(actual, expected)
