# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound transient GGUF exact-bias and fused-forward scratch."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCudaKernel


MIB = 1024 * 1024
Q8_0_BLOCK = 32
Q8_0_TYPE_SIZE = 34


def _q8_0_state(out_features: int, in_features: int, *, bias: bool) -> dict[str, torch.Tensor]:
    """Build valid Q8_0 blocks with deterministic FP16 scales and INT8 codes."""

    assert in_features % Q8_0_BLOCK == 0
    blocks = in_features // Q8_0_BLOCK
    generator = torch.Generator(device="cpu").manual_seed(2026)
    qweight = torch.empty(
        (out_features, blocks, Q8_0_TYPE_SIZE), dtype=torch.uint8
    )
    scale = torch.tensor([0.01], dtype=torch.float16).view(torch.uint8)
    qweight[..., :2] = scale
    qweight[..., 2:] = torch.randint(
        0, 256, (out_features, blocks, 32), generator=generator, dtype=torch.uint8
    )
    state = {"qweight": qweight.reshape(out_features, blocks * Q8_0_TYPE_SIZE)}
    if bias:
        state["bias"] = torch.randn(out_features, generator=generator, dtype=torch.float32) * 0.01
    return state


def _peak_bytes(fn) -> tuple[int, torch.Tensor]:
    for _ in range(2):
        warm = fn()
        del warm
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak, output


@pytest.mark.cuda
@pytest.mark.parametrize("kernel_cls", [GGUFTorchLinear, GGUFCudaKernel])
def test_biased_exact_fallback_does_not_allocate_second_fp32_output(kernel_cls):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if kernel_cls is GGUFCudaKernel:
        ok, error = GGUFCudaKernel.cached_validate_once()
        if not ok:
            pytest.skip(f"GGML CUDA backend unavailable: {error}")

    in_features, out_features, rows = 2048, 8192, 4096
    state = _q8_0_state(out_features, in_features, bias=True)
    module = kernel_cls(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    ).eval()
    module.load_state_dict(state, strict=True)
    module = module.to("cuda")
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        peak, output = _peak_bytes(lambda: module(x))

    assert output.dtype == x.dtype
    assert output.shape == (rows, out_features)
    # The unavoidable FP32 GEMM live set is weight + activation + output.
    weight_bytes = in_features * out_features * torch.float32.itemsize
    activation_bytes = rows * in_features * torch.float32.itemsize
    output_bytes = rows * out_features * torch.float32.itemsize
    limit = weight_bytes + activation_bytes + output_bytes + 32 * MIB
    assert peak <= limit, (
        f"{kernel_cls.__name__} exact bias forward peaked at {peak / MIB:.2f} MiB "
        f"(limit {limit / MIB:.2f} MiB); an extra FP32 output was retained"
    )


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_exact_bias_fallback_matches_independent_q8_0_oracle(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    ok, error = GGUFCudaKernel.cached_validate_once()
    if not ok:
        pytest.skip(f"GGML CUDA backend unavailable: {error}")

    in_features, out_features, rows = 64, 32, 5
    state = _q8_0_state(out_features, in_features, bias=True)
    module = GGUFCudaKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    ).eval()
    module.load_state_dict(state, strict=True)
    module = module.to("cuda")
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda")

    with torch.inference_mode():
        actual = module(x)

    # Independent Q8_0 decoder: scale * signed code, no Torch decoder shared.
    raw = state["qweight"].numpy().reshape(out_features, in_features // Q8_0_BLOCK, Q8_0_TYPE_SIZE)
    scale = raw[..., :2].copy().view(np.float16).astype(np.float64)
    codes = raw[..., 2:].view(np.int8).astype(np.float64)
    weight = (codes * scale).reshape(out_features, in_features).T
    expected = (
        x.cpu().double().numpy() @ weight + state["bias"].double().numpy()
    )
    expected = torch.from_numpy(expected).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == x.dtype

