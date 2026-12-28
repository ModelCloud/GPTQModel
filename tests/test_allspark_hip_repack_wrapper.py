# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU-side layout checks for the AllSpark HIP AWQ repack wrapper.

The native HIP kernel requires gfx1200/gfx1201 hardware, so this test stubs
only the final repack call and verifies that the wrapper hands it the exact
byte-viewed (K, N) codes and (groups, N) zero codes.
"""

from __future__ import annotations

import torch

import gptqmodel.utils.allspark_hip as allspark_hip
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq


def test_hip_awq_repack_passes_byte_viewed_codes_and_zeros(monkeypatch):
    k, n, group_size = 96, 272, 32
    groups = k // group_size
    gen = torch.Generator().manual_seed(5)
    codes = torch.randint(0, 256, (k, n), dtype=torch.int32, generator=gen)
    zeros = torch.randint(0, 256, (groups, n), dtype=torch.int32, generator=gen)
    scales = torch.rand(groups, n, dtype=torch.float16, generator=gen)
    qweight, qzeros = pack_awq(codes, zeros, 8)

    captured = {}

    def fake_repack(codes_arg, scales_arg, n_arg, k_arg, zeros=None, group_size=-1):
        captured.update(
            codes=codes_arg, scales=scales_arg, n=n_arg, k=k_arg,
            zeros=zeros, group_size=group_size,
        )
        return ("packed", "scales", "zeros")

    monkeypatch.setattr(allspark_hip, "allspark_hip_repack", fake_repack)
    result = allspark_hip.allspark_hip_repack_awq(
        qweight, qzeros, scales, n, k, group_size
    )

    assert result == ("packed", "scales", "zeros")
    assert captured["n"] == n and captured["k"] == k and captured["group_size"] == group_size
    assert torch.equal(captured["codes"], codes.to(torch.uint8))
    assert torch.equal(captured["zeros"], zeros.to(torch.uint8))
