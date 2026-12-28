# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Correctness and dispatch tests for the gfx1201 native MDBF HIP kernel."""

from __future__ import annotations

import gc

import pytest
import torch

from gptqmodel.quantization.mdbf import decode_factor
from gptqmodel.utils import mdbf_native_hip


_NATIVE_SUPPORTED = (
    torch.cuda.is_available() and torch.version.hip is not None and mdbf_native_hip.mdbf_native_hip_supported()
)
requires_native = pytest.mark.skipif(
    not _NATIVE_SUPPORTED,
    reason="MDBF native HIP requires ROCm on gfx1200/gfx1201",
)

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _factor(
    rows: int,
    rank: int,
    envelopes: int,
    paths: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    signs = torch.randint(
        0,
        256,
        (paths, (rows * rank + 7) // 8),
        generator=generator,
        dtype=torch.uint8,
    ).cuda()
    row = (torch.randn(paths, rows, envelopes, generator=generator) * 0.1).half().cuda()
    inner = (torch.randn(paths, rank, envelopes, generator=generator) * 0.1).half().cuda()
    return signs, row, inner


def _inputs(
    in_features: int,
    out_features: int,
    rank: int,
    envelopes: int,
    paths: int,
    *,
    seed: int = 17,
):
    generator = torch.Generator().manual_seed(seed)
    u_signs, u_row, u_rank = _factor(out_features, rank, envelopes, paths, generator)
    v_signs, v_row, v_rank = _factor(in_features, rank, envelopes, paths, generator)
    bias = torch.randn(out_features, generator=generator, dtype=torch.float32).cuda()
    return u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias


def _oracle(
    x: torch.Tensor,
    u_signs: torch.Tensor,
    u_row: torch.Tensor,
    u_rank: torch.Tensor,
    v_signs: torch.Tensor,
    v_row: torch.Tensor,
    v_rank: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Independent Torch decode + FP32 projection, rounded once to x.dtype."""

    x_f32 = x.float()
    output = torch.zeros((x.shape[0], u_row.shape[1]), dtype=torch.float32, device=x.device)
    for path in range(u_signs.shape[0]):
        left = decode_factor(u_signs[path], u_row[path], u_rank[path])
        right = decode_factor(v_signs[path], v_row[path], v_rank[path])
        output.addmm_(x_f32 @ right, left.T)
    output.add_(bias)
    return output.to(x.dtype)


def _assert_gate(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    error = (actual.float() - expected.float()).abs()
    tolerance = 2e-3 + 2e-3 * expected.float().abs()
    assert bool((error <= tolerance).all()), (
        f"native MDBF error exceeded 2e-3: max ratio {float((error / tolerance).max()):.4f}"
    )


@requires_native
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("tokens", [0, 1, 4, 16, 512, 2048])
def test_fast_e2_decode_matches_independent_oracle(dtype, tokens):
    out_features, in_features, rank, envelopes, paths = 65, 67, 64, 2, 2
    u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias = _inputs(in_features, out_features, rank, envelopes, paths)
    x = torch.randn(tokens, in_features, dtype=dtype, device="cuda")

    with torch.inference_mode():
        actual = mdbf_native_hip.linear(
            x,
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
            use_fp16=(dtype == torch.float16),
        )
        expected = _oracle(x, u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias)

    _assert_gate(actual, expected)


@requires_native
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("envelopes", [1, 2, 3])
@pytest.mark.parametrize("rank", [63, 67])
def test_odd_shape_generic_decode_matches_independent_oracle(dtype, envelopes, rank):
    out_features, in_features, paths = 17, 31, 2
    u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias = _inputs(
        in_features, out_features, rank, envelopes, paths, seed=31 + rank
    )
    x = torch.randn(7, in_features, dtype=dtype, device="cuda")

    with torch.inference_mode():
        actual = mdbf_native_hip.linear(
            x,
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
            use_fp16=(dtype == torch.float16),
        )
        expected = _oracle(x, u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias)

    _assert_gate(actual, expected)


@requires_native
def test_fp32_decode_fallback_for_fp16_activations():
    out_features, in_features, rank, envelopes = 65, 67, 64, 2
    u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias = _inputs(in_features, out_features, rank, envelopes, 1)
    x = torch.randn(7, in_features, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        expected = _oracle(x, u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias)
        actual = mdbf_native_hip.linear(
            x,
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
            use_fp16=False,
        )
    _assert_gate(actual, expected)


@requires_native
def test_empty_first_call_then_real_forward():
    out_features, in_features, rank, envelopes = 65, 67, 64, 2
    u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias = _inputs(in_features, out_features, rank, envelopes, 1)
    empty = torch.empty(0, in_features, dtype=torch.float16, device="cuda")
    x = torch.randn(4, in_features, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        first = mdbf_native_hip.linear(
            empty,
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
            use_fp16=True,
        )
        assert first.shape == (0, out_features)
        assert first.dtype == torch.float16

        actual = mdbf_native_hip.linear(
            x,
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
            use_fp16=True,
        )
        expected = _oracle(x, u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias)
    _assert_gate(actual, expected)


@requires_native
def test_native_forward_is_deterministic_and_retains_no_scratch():
    out_features, in_features, rank, envelopes = 65, 67, 64, 2
    u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias = _inputs(in_features, out_features, rank, envelopes, 2)
    x = torch.randn(7, in_features, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        first = mdbf_native_hip.linear(x, u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias)
        second = mdbf_native_hip.linear(x, u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias)
    assert torch.equal(first, second)
    del first, second

    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        for _ in range(3):
            output = mdbf_native_hip.linear(
                x,
                u_signs,
                u_row,
                u_rank,
                v_signs,
                v_row,
                v_rank,
                bias,
                use_fp16=False,
            )
            torch.cuda.synchronize()
            del output
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() <= baseline
    assert not any(isinstance(value, torch.Tensor) for value in vars(mdbf_native_hip).values())


@requires_native
def test_native_launches_handcrafted_hip_kernels_not_triton():
    out_features, in_features, rank, envelopes = 65, 67, 64, 2
    u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias = _inputs(in_features, out_features, rank, envelopes, 1)
    x = torch.randn(4, in_features, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        for _ in range(2):
            mdbf_native_hip.linear(
                x,
                u_signs,
                u_row,
                u_rank,
                v_signs,
                v_row,
                v_rank,
                bias,
                use_fp16=True,
            )
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile:
            mdbf_native_hip.linear(
                x,
                u_signs,
                u_row,
                u_rank,
                v_signs,
                v_row,
                v_rank,
                bias,
                use_fp16=True,
            )
            torch.cuda.synchronize()

    names = [event.key for event in profile.key_averages()]
    assert any("decode_f16_pair_e2_fast_kernel" in name for name in names)
    assert any("epilogue_kernel" in name for name in names)
    assert not any("triton" in name.lower() for name in names)


@requires_native
def test_native_rejects_invalid_inputs_before_launch():
    out_features, in_features, rank, envelopes = 65, 67, 64, 2
    u_signs, u_row, u_rank, v_signs, v_row, v_rank, bias = _inputs(in_features, out_features, rank, envelopes, 1)
    x = torch.randn(4, in_features, dtype=torch.float16, device="cuda")

    with pytest.raises(RuntimeError, match="activation must be 2-D"):
        mdbf_native_hip.linear(
            x.unsqueeze(0),
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
        )
    with pytest.raises(RuntimeError, match="unsupported activation dtype"):
        mdbf_native_hip.linear(
            x.to(torch.int32),
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
        )
    with pytest.raises(RuntimeError, match="u_signs must be uint8"):
        mdbf_native_hip.linear(
            x,
            u_signs.to(torch.int8),
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
        )
    with pytest.raises(RuntimeError, match="bias length must equal N"):
        mdbf_native_hip.linear(
            x,
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias[:-1],
        )
