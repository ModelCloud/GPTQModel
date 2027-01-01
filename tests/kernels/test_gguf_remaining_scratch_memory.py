# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound remaining GGUF Torch forward, NumPy decode and CPU validation scratch.

The GGUF Torch fused forward used to keep the previous dequantized K chunk
live while decoding the next one, and kept the final chunk through the bias
epilogue and output cast.  The pure-NumPy block decoders built several
full-size intermediate planes (codes, casts, products) beside the final
float32 output.  The CPU ``GGUFCppKernel`` Q8_0 validity scan materialized full
``np.isfinite`` and ``np.abs`` planes on top of the native product.

Each peak test below fails on the pre-change tree and passes once the
transient buffers are bounded.  Correctness is checked against an independent
Torch FP64 oracle (fused forward) and the Torch block decoders (NumPy decode).
"""

from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf import (
    GGUFTorchLinear,
    _dequantize_gguf_tensor_numpy,
)
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel
from gptqmodel.utils.kernel import KernelConfig


MIB = 1024 * 1024
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


def _fused_peak_bytes(module: GGUFTorchLinear, x: torch.Tensor) -> tuple[int, torch.Tensor]:
    def fn():
        return module(x)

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
    return torch.cuda.max_memory_allocated() - baseline, output


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("bits", "dtype", "limit_mib"),
    [
        ("q4_k_m", torch.float16, 34),
        ("q4_k_m", torch.bfloat16, 52),
        ("q5_k_m", torch.float16, 34),
        ("q5_k_m", torch.bfloat16, 52),
        ("q6_k", torch.float16, 44),
        ("q6_k", torch.bfloat16, 60),
        ("q4_0", torch.float16, 30),
        ("q4_0", torch.bfloat16, 50),
        ("q8_0", torch.float16, 30),
        ("q8_0", torch.bfloat16, 50),
    ],
)
def test_fused_forward_peak_holds_one_weight_chunk(
    bits: str, dtype: torch.dtype, limit_mib: int
):
    in_features, out_features, rows = 14336, 4096, 8
    module = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    ).eval()
    module = module.to("cuda")
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda")

    with torch.inference_mode():
        peak, output = _fused_peak_bytes(module, x)

    assert output.shape == (rows, out_features)
    assert output.dtype == dtype
    assert peak <= limit_mib * MIB, (
        f"{bits} {dtype} fused forward peaked at {peak / MIB:.2f} MiB "
        f"(limit {limit_mib} MiB); a second decoded chunk stayed live"
    )


@pytest.mark.parametrize("bits", ["q4_0", "q8_0", "q4_k", "q5_k", "q6_k"])
def test_fused_forward_matches_fp64_oracle_across_chunks(bits: str):
    from .test_gguf_torch_cpu import _build_module

    _, module = _build_module(bits, in_features=1025, out_features=129, seed=73)
    module.gguf_fused_chunk_blocks = 1
    torch.manual_seed(91)
    x = torch.randn(7, module.in_features, dtype=torch.bfloat16)
    weight = module.dequantize_weight(
        device=torch.device("cpu"), dtype=torch.float32
    ).double()
    expected = x.double() @ weight + module.bias.double()

    with torch.inference_mode():
        actual = module._forward_fused_k(x, bias=module.bias)

    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual.double(), expected.to(torch.bfloat16).double(), rtol=2e-3, atol=2e-3
    )


@pytest.mark.parametrize("bits", ["q4_0", "q8_0", "q4_k", "q5_k", "q6_k"])
def test_numpy_decode_matches_torch_block_decoder_bitwise(bits: str):
    qtypes = {
        "q4_0": "Q4_0",
        "q8_0": "Q8_0",
        "q4_k": "Q4_K",
        "q5_k": "Q5_K",
        "q6_k": "Q6_K",
    }
    in_features, out_features = 1024, 64
    module = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    ).eval()
    generator = torch.Generator().manual_seed(2026)
    qweight = torch.randint(
        0, 256, module.qweight.shape, generator=generator, dtype=torch.uint8
    )
    module.qweight.copy_(qweight)

    with np.errstate(invalid="ignore", over="ignore"):
        decoded = _dequantize_gguf_tensor_numpy(
            module.qweight.numpy(), qtypes[bits]
        )
    expected = torch.from_numpy(decoded[:, :in_features].T).to(torch.float32)
    actual = module.dequantize_weight(
        device=torch.device("cpu"), dtype=torch.float32
    )
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=0, equal_nan=True
    )


_NUMPY_DECODE_LIMITS_MIB = {
    "Q4_K": 100,
    "Q5_K": 100,
    "Q6_K": 120,
    "Q4_0": 90,
    "Q5_0": 100,
    "Q2_0": 100,
    "TQ1_0": 100,
    "TQ2_0": 100,
    "MXFP4": 100,
    "NVFP4": 100,
    "Q8_1": 80,
    "Q8_K": 80,
    "Q1_0": 90,
}


@pytest.mark.parametrize(
    ("qtype", "limit_mib"),
    sorted(_NUMPY_DECODE_LIMITS_MIB.items()),
)
def test_numpy_block_decode_peak_is_bounded(qtype: str, limit_mib: int):
    from gptqmodel.nn_modules.qlinear import gguf as gguf_module

    info = gguf_module._GGUF_TYPE_INFO[qtype]
    rows, in_features = 4096, 4096
    blocks = in_features // info["block_size"]
    qweight = np.zeros((rows, blocks * info["type_size"]), dtype=np.uint8)

    gc.collect()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        output = _dequantize_gguf_tensor_numpy(qweight, qtype)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert output.shape == (rows, in_features)
    assert output.dtype == np.float32
    assert (peak - baseline) <= limit_mib * MIB, (
        f"{qtype} decode peaked at {(peak - baseline) / MIB:.2f} MiB "
        f"(limit {limit_mib} MiB)"
    )


def test_cpp_q8_0_activation_scan_peak_is_bounded():
    ok, error = GGUFCppKernel.cached_validate_once()
    if not ok:
        pytest.skip(f"GGML CPU backend unavailable: {error}")

    rows, in_features, out_features = 512, 8192, 4096
    blocks = in_features // 32
    generator = torch.Generator().manual_seed(2026)
    qweight = torch.empty((out_features, blocks, 34), dtype=torch.uint8)
    qweight[..., :2] = torch.tensor([0.01], dtype=torch.float16).view(torch.uint8)
    qweight[..., 2:] = torch.randint(
        0, 256, (out_features, blocks, 32), generator=generator, dtype=torch.uint8
    )
    module = GGUFCppKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        exact_matmul=False,
        kernel=KernelConfig(),
    ).eval()
    module.load_state_dict(
        {"qweight": qweight.reshape(out_features, blocks * 34)}, strict=True
    )
    x = torch.randn(
        rows, in_features, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7)
    )

    with torch.inference_mode():
        warm = module(x)
        del warm
    gc.collect()

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        with torch.inference_mode():
            output = module(x)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert output.shape == (rows, out_features)
    assert output.dtype == torch.bfloat16
    assert (peak - baseline) <= 8 * MIB, (
        f"Q8_0 CPU validity scan peaked at {(peak - baseline) / MIB:.2f} MiB "
        "(limit 8 MiB)"
    )


def test_fused_forward_releases_activation_before_cast():
    from .test_torch_int8_repack_scratch import _LiveBytesProbe

    module = GGUFTorchLinear(
        bits="q8_0", group_size=-1, sym=True, desc_act=False,
        in_features=256, out_features=512, bias=False, register_buffers=True,
    ).eval()
    module.gguf_fused_cpu_min_matrix_elements = 1
    module.gguf_fused_cpu_max_rows = 1024
    module.gguf_fused_chunk_blocks = 2
    blocks = module.qweight.view(512, -1, 34)
    blocks[..., :2].view(torch.float16).fill_(0.5)
    blocks[..., 2:].fill_(1)
    x = torch.ones((1024, 256), dtype=torch.bfloat16)
    probe = _LiveBytesProbe(ignore=(x, *module.buffers()))
    with torch.inference_mode(), probe:
        assert module._should_use_fused_k_forward(x)
        output = module(x)
    assert torch.equal(output, torch.full_like(output, 128))
    # The 1 MiB FP32 activation and 1 MiB cast must not overlap.
    assert probe.peak <= 3.5 * MIB, probe.peak
