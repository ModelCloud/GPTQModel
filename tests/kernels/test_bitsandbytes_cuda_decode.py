# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent global-nibble and compressed-scale oracles without Triton."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.nn_modules.qlinear import bitsandbytes_cuda as decoder


def _case(device, count, bs):
    n = (count + bs - 1) // bs
    packed = torch.arange(1 + (count + 1) // 2, device=device).to(torch.uint8)[1:]
    metadata = SimpleNamespace(
        shape=(1, count),
        code=torch.linspace(-1, 1, 16, device=device),
        absmax=torch.arange(n, device=device).to(torch.uint8),
        state2=SimpleNamespace(
            blocksize=256,
            code=torch.linspace(-1, 1, 256, device=device),
            absmax=torch.linspace(0.25, 0.9, (n + 255) // 256, device=device),
        ),
        offset=torch.tensor(0.375, device=device),
        blocksize=bs,
    )
    return packed, metadata


def _oracle(packed, state):
    idx = torch.arange(state.shape[1], device=packed.device)
    block = idx // state.blocksize
    nested = state.state2
    scales = nested.code[state.absmax[block].long()] * nested.absmax[block // nested.blocksize] + state.offset
    values = packed[idx // 2]
    codes = torch.where(idx % 2 == 0, values >> 4, values & 15)
    return (state.code[codes.long()] * scales).reshape(state.shape)


@pytest.mark.parametrize("count", [0, 1, 2, 3, 259, (1 << 20) + 3])
def test_portable_decode_handles_tails(count):
    packed, state = _case("cpu", count, 33)
    result = decoder.dequantize_4bit(packed, state, torch.float32)
    torch.testing.assert_close(result, _oracle(packed, state), rtol=0, atol=0)


@pytest.mark.parametrize("field", ["packed", "code", "absmax"])
def test_reject_short_buffers(field):
    packed, state = _case("cpu", 131, 64)
    if field == "packed":
        packed = packed[:-1]
    else:
        setattr(state, field, getattr(state, field)[:-1])
    with pytest.raises(ValueError, match="Invalid bitsandbytes"):
        decoder.dequantize_4bit(packed, state, torch.float32)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bs", [32, 64, 128])
def test_native_decode_current_stream_and_replay(dtype, bs):
    device = torch.device("cuda", torch.cuda.current_device())
    if not decoder._supported(device):
        pytest.skip("requires SM80+ and CUDA Python bindings")
    with torch.cuda.stream(torch.cuda.Stream()):
        packed, state = _case(device, 257 * bs + 3, bs)
        before = decoder._kernel.cache_info()
        actual = decoder.dequantize_4bit(packed, state, dtype)
        after = decoder._kernel.cache_info()
        # Compressed scales are read directly by the decode kernel; no separate
        # FP32 absmax expansion launch is compiled for this call.
        assert (after.hits + after.misses) - (before.hits + before.misses) == 1
        torch.testing.assert_close(actual, _oracle(packed, state).to(dtype), rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            replay = decoder.dequantize_4bit(packed, state, dtype)
        packed.bitwise_xor_(255)
        state.offset.add_(0.5)
        graph.replay()
        torch.testing.assert_close(replay, _oracle(packed, state).to(dtype), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("field", ["code", "offset", "state2.code", "state2.absmax", "absmax", "packed"])
def test_cuda_decode_logical_signs(field):
    packed, state = _case("cuda", 8192, 64)
    expected = _oracle(packed, state)
    if field == "packed":
        packed = torch._neg_view(-packed)
    elif field == "absmax":
        state.absmax = torch._neg_view(-decoder._absmax_fp32(state))
    else:
        owner = state.state2 if "." in field else state
        name = field.split(".")[-1]
        setattr(owner, name, torch._neg_view(-getattr(owner, name)))
    result = decoder.dequantize_4bit(packed, state, torch.float32)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
