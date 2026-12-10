# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise the native entry points directly, including offset tensor views."""

import pytest
import torch

from gptqmodel_nfx import _ext, hip


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


@pytest.fixture(params=[28, 57])
def kernel(request):
    width = request.param
    module = hip.load() if torch.version.hip else _ext.load()
    if width == 28:
        return width, torch.int32, torch.float32, module.decode28, module.linear28
    return width, torch.int64, torch.float64, module.decode57_bits, module.linear57


def test_gpu_input_checks(kernel):
    width, integer, scalar, decode, linear = kernel
    packed = torch.ones(2, width, dtype=torch.uint8, device="cuda")
    escapes = torch.empty(0, 8, dtype=integer, device="cuda")
    x = torch.ones(2, 8, dtype=scalar, device="cuda")
    bias = x.new_zeros(2)

    for invalid in (packed.flatten(), packed[:, :-1], packed.T, packed.cpu(), packed.int()):
        with pytest.raises(RuntimeError):
            decode(invalid, escapes, 0, 2, 8)
    offset = packed.new_empty(2 * width + 1)[1:].reshape_as(packed)
    with pytest.raises(RuntimeError, match="misaligned"):
        decode(offset, escapes, 0, 2, 8)
    for invalid in (escapes.flatten(), escapes.cpu(), escapes.float(), escapes.new_empty(2, 16)[:, ::2]):
        with pytest.raises(RuntimeError, match="escapes"):
            decode(packed, invalid, 0, 2, 8)
    for n, k in ((1, 8), (2, 7), (2, -8), (2, 0)):
        with pytest.raises(RuntimeError):
            decode(packed, escapes, 0, n, k)
    with pytest.raises(RuntimeError, match="exp_base"):
        decode(packed, escapes, -1, 2, 8)
    with pytest.raises(RuntimeError, match="mtile"):
        linear(x, packed, escapes, 0, bias, 0)
    with pytest.raises(RuntimeError, match="misaligned"):
        linear(x.new_empty(17)[1:].reshape_as(x), packed, escapes, 0, bias, 8)
    for invalid in (bias[:, None], bias.cpu(), x[:, 0]):
        with pytest.raises(RuntimeError, match="bias"):
            linear(x, packed, escapes, 0, invalid, 8)


def test_gpu_empty_and_escape_bounds(kernel):
    width, integer, scalar, decode, linear = kernel
    escapes = torch.empty(0, 8, dtype=integer, device="cuda")
    packed = torch.zeros(2, width, dtype=torch.uint8, device="cuda")
    # Corrupt packed records can reference the empty table or its far end.
    packed[1, 5:9] = 255
    assert decode(packed, escapes, 0, 2, 8).count_nonzero().item() == 0
    bias = torch.arange(2, dtype=scalar, device="cuda")
    x = bias.new_ones(3, 8)
    assert torch.equal(linear(x, packed, escapes, 0, bias, 8), bias.expand(3, 2))
    assert torch.equal(linear(x[:, :0], packed[:, :0], escapes, 0, bias, 8), bias.expand(3, 2))
    assert linear(x[:0], packed, escapes, 0, bias, 8).shape == (0, 2)
    assert linear(x, packed[:0], escapes, 0, bias[:0], 8).shape == (3, 0)


def test_gpu_capture_replays_on_callers_stream(kernel):
    width, integer, scalar, decode, linear = kernel
    packed = torch.zeros(1, width, dtype=torch.uint8, device="cuda")
    x = torch.ones(1, 8, dtype=scalar, device="cuda")
    escapes = x.clone().view(integer)
    bias = x.new_zeros(1)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decoded = decode(packed, escapes, 0, 1, 8)
        result = linear(x, packed, escapes, 0, bias, 8)
    escapes.view(scalar).fill_(2)
    graph.replay()
    assert torch.equal(decoded.view(scalar), x * 2)
    assert result.item() == 16


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two GPU ordinals required")
def test_gpu_guard_preserves_ordinal(kernel):
    width, integer, scalar, decode, linear = kernel
    with torch.cuda.device(0):
        packed = torch.zeros(1, width, dtype=torch.uint8, device="cuda:1")
        x = torch.ones(1, 8, dtype=scalar, device="cuda:1")
        escapes = x.clone().view(integer)
        bias = x.new_zeros(1)
        assert torch.equal(decode(packed, escapes, 0, 1, 8).view(scalar), x)
        assert linear(x, packed, escapes, 0, bias, 8).item() == 8
        assert torch.cuda.current_device() == 0
        with pytest.raises(RuntimeError, match="escapes"):
            decode(packed, escapes.to("cuda:0"), 0, 1, 8)
