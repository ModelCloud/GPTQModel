# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BitsAndBytes CUDA 4-bit decode scratch and parity regressions.

The native decode kernel reads compressed block scales directly and accepts a
uniformly strided packed byte view instead of materializing an FP32 scale
vector or a contiguous packed copy beside the requested output.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.nn_modules.qlinear import bitsandbytes_cuda as bc


MIB = 1024**2
_ORACLE_TOLERANCE = {
    torch.float32: 1e-6,
    torch.float16: 2e-3,
    torch.bfloat16: 2e-2,
}


def _native_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    if not bc._supported(device):
        pytest.skip("requires SM80+ CUDA Python bindings and NVRTC")
    return device


def _state(
    out_features,
    in_features,
    *,
    dtype=torch.float16,
    blocksize=64,
    compressed=True,
    nested_blocksize=16,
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
    code = torch.linspace(-1.0, 1.0, 16, device=device, dtype=torch.float32)
    if not compressed:
        state = SimpleNamespace(
            shape=(out_features, in_features),
            dtype=dtype,
            code=code,
            absmax=torch.rand(
                n_blocks, generator=generator, device=device, dtype=torch.float32
            ),
            blocksize=blocksize,
        )
        return packed, state

    nested = SimpleNamespace(
        code=torch.linspace(
            -1.0, 1.0, nested_code_len, device=device, dtype=torch.float32
        ),
        absmax=torch.rand(
            (n_blocks + nested_blocksize - 1) // nested_blocksize,
            generator=generator,
            device=device,
            dtype=torch.float32,
        ),
        blocksize=nested_blocksize,
    )
    state = SimpleNamespace(
        shape=(out_features, in_features),
        dtype=dtype,
        code=code,
        absmax=torch.randint(
            0, nested_code_len, (n_blocks,), generator=generator, device=device, dtype=torch.uint8
        ),
        state2=nested,
        offset=torch.tensor(0.125, device=device, dtype=torch.float32),
        blocksize=blocksize,
    )
    return packed, state


def _oracle(packed, state):
    """Independent FP32 decode from the stored codebook and block scales."""

    out_features, in_features = state.shape
    count = out_features * in_features
    flat = packed.reshape(-1)
    index = torch.arange(count, device=flat.device)
    byte = flat[index // 2].long()
    codes = torch.where(index % 2 == 0, byte >> 4, byte & 15)
    if state.absmax.dtype == torch.uint8:
        nested = state.state2
        block = index // int(state.blocksize)
        scale = (
            nested.code[state.absmax.reshape(-1).long()[block]]
            * nested.absmax.reshape(-1)[block // int(nested.blocksize)]
            + state.offset
        )
    else:
        scale = state.absmax.reshape(-1)[index // int(state.blocksize)]
    return (state.code[codes.long()] * scale).reshape(state.shape)


def _oracle_fp64(packed, state):
    """Independent FP64 decode for accuracy checks."""

    out_features, in_features = state.shape
    count = out_features * in_features
    flat = packed.reshape(-1)
    index = torch.arange(count, device=flat.device)
    byte = flat[index // 2].long()
    codes = torch.where(index % 2 == 0, byte >> 4, byte & 15)
    code = state.code.to(torch.float64)
    if state.absmax.dtype == torch.uint8:
        nested = state.state2
        block = index // int(state.blocksize)
        scale = (
            nested.code.to(torch.float64)[state.absmax.reshape(-1).long()[block]]
            * nested.absmax.to(torch.float64).reshape(-1)[block // int(nested.blocksize)]
            + state.offset.to(torch.float64)
        )
    else:
        scale = state.absmax.to(torch.float64).reshape(-1)[
            index // int(state.blocksize)
        ]
    return (code[codes.long()] * scale).reshape(state.shape)


def _peak_delta(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, result


@pytest.mark.cuda
def test_native_compressed_decode_does_not_expand_scales(monkeypatch):
    device = _native_device()
    packed, state = _state(
        133, 257, dtype=torch.float16, blocksize=64, compressed=True, device=device, seed=5
    )

    def forbidden_expansion(_):
        raise AssertionError("native decode materialized expanded FP32 block scales")

    monkeypatch.setattr(bc, "_absmax_fp32", forbidden_expansion)
    actual = bc.dequantize_4bit(packed, state, torch.float16)
    expected = _oracle(packed, state).to(torch.float16)
    assert torch.equal(actual, expected)


@pytest.mark.cuda
def test_native_compressed_decode_peak_is_output_bounded():
    device = _native_device()
    out_features, in_features = 11008, 4096
    packed, state = _state(
        out_features,
        in_features,
        blocksize=64,
        compressed=True,
        nested_blocksize=256,
        device=device,
        seed=41,
    )
    output_bytes = out_features * in_features * 2
    peak, actual = _peak_delta(
        lambda: bc.dequantize_4bit(packed, state, torch.float16)
    )
    assert actual.shape == (out_features, in_features)
    assert peak <= output_bytes + 128 * 1024, (
        f"compressed decode peaked at {peak / MIB:.2f} MiB for a "
        f"{output_bytes / MIB:.2f} MiB output; scales must not expand beside it"
    )


@pytest.mark.cuda
def test_native_strided_packed_decode_peak_is_output_bounded():
    device = _native_device()
    out_features, in_features = 4096, 4096
    packed, state = _state(
        out_features,
        in_features,
        blocksize=64,
        compressed=False,
        device=device,
        seed=47,
    )
    storage = torch.empty(packed.numel() * 2, device=device, dtype=torch.uint8)
    view = storage[::2]
    view.copy_(packed)
    assert not view.is_contiguous()

    output_bytes = out_features * in_features * 2
    peak, actual = _peak_delta(
        lambda: bc.dequantize_4bit(view, state, torch.float16)
    )
    contiguous = bc.dequantize_4bit(packed, state, torch.float16)
    assert torch.equal(actual, contiguous)
    assert peak <= output_bytes + 128 * 1024, (
        f"strided packed decode peaked at {peak / MIB:.2f} MiB for a "
        f"{output_bytes / MIB:.2f} MiB output; packed bytes must not be copied"
    )


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("blocksize", [32, 64, 128])
@pytest.mark.parametrize("compressed", [False, True])
def test_native_decode_matches_independent_oracles(dtype, blocksize, compressed):
    device = _native_device()
    packed, state = _state(
        133,
        257,
        dtype=dtype,
        blocksize=blocksize,
        compressed=compressed,
        nested_blocksize=16,
        device=device,
        seed=17,
    )
    actual = bc.dequantize_4bit(packed, state, dtype)
    expected = _oracle(packed, state).to(dtype)
    assert torch.equal(actual, expected)

    expected64 = _oracle_fp64(packed, state)
    tolerance = _ORACLE_TOLERANCE[dtype]
    scale = max(expected64.abs().max().item(), 1.0)
    error = (actual.to(torch.float64) - expected64).abs().max().item()
    assert error <= tolerance * scale, f"max error {error} exceeds {tolerance * scale}"
