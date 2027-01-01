# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BitsAndBytes Triton 4-bit GEMM scratch and parity regressions.

The fused GEMM reads compressed ``uint8`` block scales directly and accepts
strided packed, activation, codebook, scale and bias operands instead of
materializing an FP32 scale vector or contiguous copies per call.  These tests
pin FP64 parity, deterministic replay, and the peak-allocation ceilings that
fail on the previous implementation.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("triton")

from gptqmodel.nn_modules.qlinear import bitsandbytes_cuda as bc
from gptqmodel.nn_modules.qlinear import bitsandbytes_triton as bt


requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)

MIB = 1024**2


def _codebook(device, length=16):
    return torch.linspace(-1.0, 1.0, length, device=device, dtype=torch.float32)


def _state(
    out_features,
    in_features,
    *,
    dtype=torch.float16,
    blocksize=64,
    compressed=True,
    nested_blocksize=256,
    nested_code_len=256,
    device="cuda",
    seed=0,
):
    generator = torch.Generator(device=device).manual_seed(seed)
    count = out_features * in_features
    packed = torch.randint(
        0, 256, ((count + 1) // 2,), generator=generator, device=device, dtype=torch.uint8
    )
    n_blocks = (count + blocksize - 1) // blocksize
    code = _codebook(device)
    if not compressed:
        absmax = torch.rand(n_blocks, generator=generator, device=device, dtype=torch.float32)
        state = SimpleNamespace(
            shape=(out_features, in_features),
            dtype=dtype,
            code=code,
            absmax=absmax,
            blocksize=blocksize,
        )
        return packed, state

    absmax = torch.randint(
        0, nested_code_len, (n_blocks,), generator=generator, device=device, dtype=torch.uint8
    )
    n_nested = (n_blocks + nested_blocksize - 1) // nested_blocksize
    nested = SimpleNamespace(
        code=_codebook(device, nested_code_len),
        absmax=torch.rand(n_nested, generator=generator, device=device, dtype=torch.float32),
        blocksize=nested_blocksize,
    )
    state = SimpleNamespace(
        shape=(out_features, in_features),
        dtype=dtype,
        code=code,
        absmax=absmax,
        state2=nested,
        offset=torch.tensor(0.125, device=device, dtype=torch.float32),
        blocksize=blocksize,
    )
    return packed, state


def _oracle(x, packed, state):
    """Independent decode using global nibble parity and stored scales.

    The decoded weight is rounded once to the activation dtype (the fused
    kernel's contract) before the FP64 reduction.
    """
    out_features, in_features = state.shape
    flat = packed.reshape(-1)
    indices = torch.arange(out_features * in_features, device=flat.device)
    byte = flat[indices // 2].long()
    nibble = torch.where(indices % 2 == 0, (byte >> 4) & 0xF, byte & 0xF)
    code = state.code.to(torch.float64).reshape(-1)
    if state.absmax.dtype == torch.uint8:
        nested = state.state2
        block_count = state.absmax.numel()
        block_indices = torch.arange(block_count, device=flat.device)
        scale = (
            nested.code.to(torch.float64)[state.absmax.reshape(-1).long()]
            * nested.absmax.to(torch.float64).reshape(-1)[
                block_indices // int(nested.blocksize)
            ]
            + state.offset.to(torch.float64)
        )
    else:
        scale = state.absmax.to(torch.float64).reshape(-1)
    weight = (code[nibble] * scale[indices // int(state.blocksize)]).reshape(
        out_features, in_features
    ).to(x.dtype).to(torch.float64)
    return x.reshape(-1, in_features).to(torch.float64) @ weight.T


def _assert_close_scaled(actual, expected, *, dtype):
    scale = max(expected.to(torch.float64).abs().max().item(), 1.0)
    tolerance = 4e-3 if dtype == torch.float16 else 2e-2
    error = (actual.to(torch.float64) - expected.to(torch.float64)).abs().max().item()
    assert error <= tolerance * scale, f"max error {error} exceeds {tolerance * scale}"


def _strided(tensor):
    flat = tensor.reshape(-1)
    storage = torch.empty(flat.numel() * 2, device=flat.device, dtype=flat.dtype)
    view = storage[::2]
    view.copy_(flat)
    assert not view.is_contiguous()
    return view


def _peak_delta(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


@requires_gpu
@pytest.mark.cuda
def test_compressed_fused_gemm_reads_nested_scales_without_expansion(monkeypatch):
    packed, state = _state(1024, 1024, compressed=True)
    x = torch.randn(16, 1024, device="cuda", dtype=torch.float16)
    bias = torch.randn(1024, device="cuda", dtype=torch.float16)

    def forbidden_expansion(_):
        raise AssertionError("fused GEMM materialized expanded FP32 block scales")

    monkeypatch.setattr(bt, "_absmax_fp32", forbidden_expansion)
    actual = bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=torch.float16)
    expected = (_oracle(x, packed, state) + bias.to(torch.float64)).to(torch.float16)
    _assert_close_scaled(actual, expected, dtype=torch.float16)
    assert torch.equal(
        actual, bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=torch.float16)
    )


@requires_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("blocksize", [32, 64, 128])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("in_features", [128, 257, 384])
def test_fused_gemm_matches_fp64_oracle(dtype, blocksize, compressed, in_features):
    out_features = 133
    packed, state = _state(
        out_features,
        in_features,
        dtype=dtype,
        blocksize=blocksize,
        compressed=compressed,
        seed=17,
    )
    x = torch.randn(16, in_features, device="cuda", dtype=dtype)
    bias = torch.randn(out_features, device="cuda", dtype=dtype)
    actual = bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=dtype)
    expected = (_oracle(x, packed, state) + bias.to(torch.float64)).to(dtype)
    _assert_close_scaled(actual, expected, dtype=dtype)
    assert actual.dtype == dtype
    assert torch.equal(
        actual, bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=dtype)
    )


@requires_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("blocksize", [32, 64, 128, 256])
@pytest.mark.parametrize("compressed", [False, True])
def test_fused_gemm_portable_tile_matches_fp64_oracle(monkeypatch, blocksize, compressed):
    monkeypatch.setattr(bt, "gemm_launch", lambda device=None: bt._DEFAULT_GEMM)
    out_features, in_features = 133, 512
    packed, state = _state(
        out_features,
        in_features,
        dtype=torch.float16,
        blocksize=blocksize,
        compressed=compressed,
        seed=19,
    )
    x = torch.randn(16, in_features, device="cuda", dtype=torch.float16)
    bias = torch.randn(out_features, device="cuda", dtype=torch.float16)
    actual = bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=torch.float16)
    expected = (_oracle(x, packed, state) + bias.to(torch.float64)).to(torch.float16)
    _assert_close_scaled(actual, expected, dtype=torch.float16)


@requires_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_strided_activation_and_packed_operands_match_oracle(dtype):
    out_features, in_features = 133, 257
    packed, state = _state(
        out_features,
        in_features,
        dtype=dtype,
        blocksize=64,
        compressed=True,
        nested_blocksize=16,
        seed=23,
    )
    # Make every flat operand a non-contiguous stride-2 view.
    packed = _strided(packed)
    state.code = _strided(state.code)
    state.absmax = _strided(state.absmax)
    state.state2.code = _strided(state.state2.code)
    state.state2.absmax = _strided(state.state2.absmax)
    storage = torch.randn(16, in_features * 2, device="cuda", dtype=dtype)
    x = storage[:, ::2]
    bias = _strided(torch.randn(out_features, device="cuda", dtype=dtype))
    assert not x.is_contiguous()

    actual = bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=dtype)
    expected = (_oracle(x, packed, state) + bias.to(torch.float64)).to(dtype)
    _assert_close_scaled(actual, expected, dtype=dtype)


@requires_gpu
@pytest.mark.cuda
@pytest.mark.parametrize("nested_code_len", [16, 256])
def test_compressed_scale_fallback_and_direct_paths_match_oracle(nested_code_len):
    out_features, in_features = 129, 256
    packed, state = _state(
        out_features,
        in_features,
        blocksize=64,
        compressed=True,
        nested_blocksize=64,
        nested_code_len=nested_code_len,
        seed=31,
    )
    x = torch.randn(8, in_features, device="cuda", dtype=torch.float16)
    actual = bt.matmul_4bit(x, packed, state, out_dtype=torch.float16)
    expected = _oracle(x, packed, state).to(torch.float16)
    _assert_close_scaled(actual, expected, dtype=torch.float16)


@requires_gpu
@pytest.mark.cuda
def test_compressed_decode_peak_is_output_bounded():
    out_features, in_features, rows = 11008, 4096, 1
    packed, state = _state(
        out_features, in_features, blocksize=64, compressed=True, seed=41
    )
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)
    bias = torch.randn(out_features, device="cuda", dtype=torch.float16)
    output_bytes = rows * out_features * 2
    peak = _peak_delta(
        lambda: bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=torch.float16)
    )
    assert peak <= output_bytes + 128 * 1024, (
        f"decode peaked at {peak / MIB:.2f} MiB for a {output_bytes / MIB:.2f} MiB output; "
        "compressed scales must not expand beside the output"
    )


@requires_gpu
@pytest.mark.cuda
def test_compressed_fused_gemm_graph_replay_matches_eager():
    packed, state = _state(256, 256, blocksize=64, compressed=True, seed=5)
    x = torch.randn(16, 256, device="cuda", dtype=torch.float16)
    bias = torch.randn(256, device="cuda", dtype=torch.float16)
    bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=torch.float16)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=torch.float16)
    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    eager = bt.matmul_4bit(x, packed, state, bias=bias, out_dtype=torch.float16)
    assert torch.equal(captured, eager)


@requires_gpu
@pytest.mark.cuda
def test_strided_prefill_peak_does_not_materialize_activation_copy():
    out_features, in_features, rows = 4096, 4096, 2048
    packed, state = _state(
        out_features, in_features, blocksize=64, compressed=True, seed=43
    )
    storage = torch.randn(rows, in_features * 2, device="cuda", dtype=torch.float16)
    x = storage[:, ::2]
    assert not x.is_contiguous()
    output_bytes = rows * out_features * 2
    peak = _peak_delta(
        lambda: bt.matmul_4bit(x, packed, state, out_dtype=torch.float16)
    )
    assert peak <= output_bytes + 2 * MIB, (
        f"strided prefill peaked at {peak / MIB:.2f} MiB for a {output_bytes / MIB:.2f} MiB output"
    )


@requires_gpu
@pytest.mark.cuda
def test_strided_packed_weight_peak_does_not_copy_packed_bytes():
    out_features, in_features, rows = 4096, 4096, 16
    packed, state = _state(
        out_features,
        in_features,
        blocksize=64,
        compressed=False,
        seed=47,
    )
    packed = _strided(packed)
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)
    output_bytes = rows * out_features * 2
    peak = _peak_delta(
        lambda: bt.matmul_4bit(x, packed, state, out_dtype=torch.float16)
    )
    assert peak <= output_bytes + 256 * 1024, (
        f"strided packed weight peaked at {peak / MIB:.2f} MiB for a "
        f"{output_bytes / MIB:.2f} MiB output"
    )


@pytest.mark.cuda
def test_portable_compressed_scale_expansion_is_chunked_and_bitwise_exact():
    device = "cpu"
    # Larger than one 65536-element portable chunk, with a partial final chunk.
    block_count = 150_000
    nested_blocksize = 4
    nested_count = (block_count + nested_blocksize - 1) // nested_blocksize
    state = SimpleNamespace(
        absmax=torch.arange(block_count, device=device, dtype=torch.uint8),
        state2=SimpleNamespace(
            code=_codebook(device, 256),
            absmax=torch.linspace(0.5, 2.0, nested_count, device=device),
            blocksize=nested_blocksize,
        ),
        offset=torch.tensor(0.125, device=device),
    )
    actual = bc._absmax_fp32(state)
    blocks = torch.arange(block_count, device=device)
    expected = (
        state.state2.code[state.absmax.long()]
        * state.state2.absmax[blocks // nested_blocksize]
        + state.offset
    )
    assert torch.equal(actual, expected)


@requires_gpu
@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize("field", ["activation", "bias", "code", "absmax", "offset"])
def test_logical_negative_operands(rows, field):
    packed, state = _state(64, 128, compressed=field != "absmax")
    x = torch.ones((rows, 128), device="cuda", dtype=torch.float16)
    bias = torch.ones(64, device="cuda", dtype=torch.float16)
    expected = bt.matmul_4bit(x, packed, state, bias)
    if field == "activation":
        x = torch._neg_view(-x)
    elif field == "bias":
        bias = torch._neg_view(-bias)
    else:
        setattr(state, field, torch._neg_view(-getattr(state, field)))
    actual = bt.matmul_4bit(x, packed, state, bias)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
