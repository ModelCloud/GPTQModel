# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound W4A replay operand rounding and RMSNorm scratch.

The replay path casts a model-dtype activation to the FP32 carrier the
deployed GEMM consumes.  Before these bounds, ``round_w4a_replay_operand``
cast the whole operand to FP32 and then the quantizer allocated a second
full-size work plane; ``_replay_norm`` materialized a full square plane and a
separate product plane; and the fused-norm shortcut held a full FP32 product
beside its cast.  The helpers now reuse private planes and bounded row chunks
while staying bitwise equal to the original arithmetic.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_llama_replay import (
    _dynamic_nvfp4_global_scale,
    _replay_norm,
    round_w4a_replay_operand,
)
from gptqmodel.quantization.activation_floatx import fp8_token_qdq, nvfp4_block_qdq


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="W4A replay requires an NVIDIA CUDA device",
)
_MIB = 1024 * 1024
_ROWS = 2048
_WIDTH = 4096


def _peak_bytes(fn) -> int:
    warm = fn()
    del warm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    return peak


def _bits_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    )


def _input(device: torch.device, dtype: torch.dtype, shape=(_ROWS, _WIDTH)) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(5311)
    return (torch.randn(shape, generator=generator, device=device) * 3).to(dtype)


def _norm(device: torch.device) -> SimpleNamespace:
    generator = torch.Generator(device=device).manual_seed(5312)
    return SimpleNamespace(
        variance_epsilon=1e-5,
        weight=torch.randn(_WIDTH, generator=generator, device=device, dtype=torch.bfloat16),
    )


@_CUDA
@pytest.mark.parametrize(
    ("mode", "recipe", "limit_mib"),
    [
        pytest.param("w4afp8", None, 48.0, id="fp8"),
        pytest.param("w4a_nvfp4", "nvidia", 96.0, id="nvfp4-nvidia"),
        pytest.param("w4a_nvfp4", "least_squares", 100.0, id="nvfp4-least-squares"),
    ],
)
@torch.inference_mode()
def test_replay_round_bounds_scratch_and_matches_carrier_oracle(mode, recipe, limit_mib):
    device = torch.device("cuda")
    x = _input(device, torch.bfloat16)
    if mode == "w4afp8":
        expected = fp8_token_qdq(x.float())
    else:
        scale = _dynamic_nvfp4_global_scale(x, recipe)
        expected = nvfp4_block_qdq(x.float(), scale, recipe)
    actual = round_w4a_replay_operand(x, mode, recipe)
    assert actual.dtype == torch.float32
    assert _bits_equal(actual, expected)
    del actual, expected

    peak = _peak_bytes(lambda: round_w4a_replay_operand(x, mode, recipe))
    # Base peaks: fp8 72 MiB; nvfp4 nvidia 112 MiB; least_squares 117 MiB.
    assert peak < limit_mib * _MIB, (
        f"replay round ({mode}, {recipe}) peaked at {peak / _MIB:.2f} MiB, "
        f"expected below {limit_mib:.0f} MiB"
    )


@_CUDA
@torch.inference_mode()
def test_replay_round_does_not_mutate_fp32_input():
    device = torch.device("cuda")
    x = _input(device, torch.float32, shape=(37, 512))
    snapshot = x.clone()
    for mode, recipe in (("w4afp8", None), ("w4a_nvfp4", "nvidia")):
        result = round_w4a_replay_operand(x, mode, recipe)
        assert result.dtype == torch.float32
        assert torch.equal(x.view(torch.int32), snapshot.view(torch.int32)), (
            f"{mode} replay rounding mutated its FP32 input"
        )


def _fp8_oracle(x: torch.Tensor) -> torch.Tensor:
    x32 = x.float()
    amax = x32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    codes = (x32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.float() * scale


@_CUDA
@pytest.mark.parametrize(
    ("mode", "recipe"),
    [
        pytest.param("w4afp8", None, id="fp8"),
        pytest.param("w4a_nvfp4", "nvidia", id="nvfp4-nvidia"),
        pytest.param("w4a_nvfp4", "nvidia_headroom", id="nvfp4-nvidia-headroom"),
        pytest.param("w4a_nvfp4", "four_six", id="nvfp4-four-six"),
        pytest.param("w4a_nvfp4", "least_squares", id="nvfp4-least-squares"),
        pytest.param("w4a_nvfp4", "least_squares_headroom", id="nvfp4-least-squares-headroom"),
        pytest.param("w4a_nvfp4", "least_squares_grid", id="nvfp4-least-squares-grid"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("rows", "width"),
    [(1, 128), (8, 4096), (17, 1024), (129, 512)],
)
@torch.inference_mode()
def test_replay_round_dispatch_domain_parity(mode, recipe, dtype, rows, width):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(rows * 131 + width)
    x = (torch.randn((rows, width), generator=generator, device=device) * 3).to(dtype)
    x[0].zero_()
    if rows > 1:
        x[1, :16] = 0.25
    actual = round_w4a_replay_operand(x, mode, recipe)
    if mode == "w4afp8":
        expected = _fp8_oracle(x)
    else:
        scale = _dynamic_nvfp4_global_scale(x, recipe)
        expected = nvfp4_block_qdq(x.float(), scale, recipe)
    assert actual.dtype == torch.float32
    assert _bits_equal(actual, expected)


@_CUDA
@pytest.mark.parametrize("mode", ["w4afp8", "w4a_nvfp4"])
@pytest.mark.parametrize("shape", [(0, 128), (2, 0, 128)])
@torch.inference_mode()
def test_replay_round_empty_shapes_keep_fp32_carrier(mode, shape):
    device = torch.device("cuda")
    x = torch.empty(shape, device=device, dtype=torch.bfloat16)
    recipe = "nvidia" if mode == "w4a_nvfp4" else None
    actual = round_w4a_replay_operand(x, mode, recipe)
    expected = fp8_token_qdq(x.float()) if mode == "w4afp8" else nvfp4_block_qdq(
        x.float(), _dynamic_nvfp4_global_scale(x, recipe), recipe
    )
    assert actual.shape == x.shape and actual.dtype == torch.float32
    assert torch.equal(actual, expected)


@_CUDA
@pytest.mark.parametrize(
    ("mode", "recipe", "limit_mib"),
    [
        pytest.param("w4afp8", None, 48.0, id="fp8"),
        pytest.param("w4a_nvfp4", "nvidia", 90.0, id="nvfp4-nvidia"),
        pytest.param("w4a_nvfp4", "least_squares", 94.0, id="nvfp4-least-squares"),
    ],
)
@torch.inference_mode()
def test_replay_norm_bounds_scratch_and_matches_oracle(mode, recipe, limit_mib):
    device = torch.device("cuda")
    pristine = _input(device, torch.bfloat16)
    norm = _norm(device)
    snapshot = pristine.clone()

    x = pristine.float()
    y = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm.variance_epsilon)
    y.mul_(norm.weight.float())
    if mode == "w4afp8":
        expected = fp8_token_qdq(y)
    else:
        scale = _dynamic_nvfp4_global_scale(y, recipe)
        expected = nvfp4_block_qdq(y, scale, recipe)
    actual = _replay_norm(norm, pristine, pristine, mode, recipe, preserve_codes=False)
    assert _bits_equal(actual, expected)
    assert torch.equal(pristine.view(torch.int16), snapshot.view(torch.int16))
    del actual, expected, y, x

    peak = _peak_bytes(
        lambda: _replay_norm(norm, pristine, pristine, mode, recipe, preserve_codes=False)
    )
    # Base peaks: fp8 72 MiB; nvfp4 nvidia 112 MiB; least_squares 117 MiB.
    assert peak < limit_mib * _MIB, (
        f"replay norm ({mode}, {recipe}) peaked at {peak / _MIB:.2f} MiB, "
        f"expected below {limit_mib:.0f} MiB"
    )


@_CUDA
@torch.inference_mode()
def test_replay_norm_does_not_mutate_fp32_pristine():
    device = torch.device("cuda")
    pristine = _input(device, torch.float32)
    snapshot = pristine.clone()
    norm = _norm(device)
    _replay_norm(norm, pristine, pristine, "w4afp8", None, preserve_codes=False)
    assert torch.equal(pristine.view(torch.int32), snapshot.view(torch.int32))


