# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.utils.engram import PackedEngramEmbedding


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_cpu_engram_extracts_circular_windows_without_rolling_expanded_symbols(bits):
    width = 16
    table = PackedEngramEmbedding(4, width, bits, dtype=torch.bfloat16)
    table.codes.copy_(torch.randint(
        0, 256, table.codes.shape, dtype=torch.uint8,
        generator=torch.Generator().manual_seed(965),
    ))
    table.scale.copy_(torch.tensor([[0.125], [0.25], [0.5], [1.0]]))
    ids = torch.tensor([[3, 0, 3, 2]], dtype=torch.int32)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = table(ids)

    index = []
    for token in ids.flatten().tolist():
        word = int.from_bytes(bytes(table.codes[token].tolist()), byteorder="little")
        doubled = word | (word << (bits * width))
        index.append([(doubled >> (i * bits)) & 1023 for i in range(width)])
    transform = torch.ones(1, 1, dtype=torch.float64)
    butterfly = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    for _ in range(4):
        transform = torch.kron(transform, butterfly)
    values = table.book[torch.tensor(index)].double() * table.scale[ids.flatten().long()]
    expected = ((values * table.signs) @ transform / 4).to(torch.bfloat16)
    assert torch.equal(result, expected.reshape_as(result))
    assert not any(e.name == "aten::roll" for e in profile.events())
