# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound the remaining transient GGUF residual scratch lifetimes.

The round-10 GGUF changes bounded dense dequantization, fused-forward chunks,
NumPy block decoders and the CPU validity scan.  These tests pin the residual
hotspots left in the sign-only decoder, the row packer, the CPU bias epilogue
and the FP16-to-FP32 loader path:

* sign-only NumPy and Torch decoders process rows in bounded chunks;
* the NumPy packer and repair scan process bounded row/block chunks;
* the CPU native bias epilogue casts in bounded row chunks instead of holding
  a second full-width FP32 add result beside the public-dtype output;
* ``dequantize_to_torch`` widens FP16 directly into the owned FP32 buffer.

Every path stays bitwise identical to its full-plane or per-row reference.
"""

from __future__ import annotations

import gc
import tracemalloc

import numpy as np
import pytest
import torch

from gptqmodel.nn_modules.qlinear import gguf as gguf_module
from gptqmodel.nn_modules.qlinear.gguf_cpp import GGUFCppKernel, _finish_ggml_output
from gptqmodel.utils import internal_gguf


MIB = 1024 * 1024
SIGN_BLOCK = 128
SIGN_TYPE_SIZE = 18


def _sign_only_packed(rows: int, columns: int, *, seed: int = 2026) -> np.ndarray:
    assert columns % SIGN_BLOCK == 0
    blocks = columns // SIGN_BLOCK
    rng = np.random.default_rng(seed)
    packed = np.empty((rows, blocks * SIGN_TYPE_SIZE), dtype=np.uint8)
    scales = rng.uniform(-2.0, 2.0, size=(rows, blocks)).astype(np.float16)
    # Include exact zero and a negative scale to exercise both sign branches.
    scales[0, 0] = np.float16(0.0)
    scales[0, 1] = np.float16(-1.5)
    packed.reshape(rows, blocks, SIGN_TYPE_SIZE)[..., :2] = scales.view(np.uint8).reshape(rows, blocks, 2)
    packed.reshape(rows, blocks, SIGN_TYPE_SIZE)[..., 2:] = rng.integers(
        0, 256, size=(rows, blocks, SIGN_TYPE_SIZE - 2), dtype=np.uint8
    )
    return packed


def _sign_only_oracle(packed: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    rows = packed.shape[0]
    blocks = packed.shape[-1] // SIGN_TYPE_SIZE
    raw = packed.reshape(rows, blocks, SIGN_TYPE_SIZE)
    scales = np.ascontiguousarray(raw[..., :2]).view(np.float16).astype(np.float32)[..., 0]
    sign_bits = np.unpackbits(raw[..., 2:], axis=-1, bitorder="little")
    values = np.where(sign_bits, scales[..., None], -scales[..., None]).reshape(rows, blocks * SIGN_BLOCK)
    return torch.from_numpy(np.ascontiguousarray(values)).to(dtype)


def _tracemalloc_peak(fn):
    gc.collect()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        output = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak - baseline, output


def _cuda_peak(fn):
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


def _profiler_peak(fn):
    """Peak of positive Torch CPU allocation events during ``fn``."""

    with torch.profiler.profile(profile_memory=True) as prof:
        output = fn()
    events = []
    for event in prof.events():
        value = getattr(event, "self_cpu_memory_usage", 0)
        if value:
            events.append((event.time_range.start, event.time_range.end, value))
    events.sort(key=lambda item: (item[0], item[1]))
    current = peak = 0
    for _start, _end, value in events:
        current += value
        peak = max(peak, current)
    return peak, output


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sign_only_decoders_match_independent_oracle(dtype):
    packed = _sign_only_packed(64, 512, seed=11)
    expected = _sign_only_oracle(packed, dtype)

    numpy_output = gguf_module._dequantize_sign_only_numpy(packed, block_size=SIGN_BLOCK, type_size=SIGN_TYPE_SIZE)
    if dtype == torch.float32:
        assert np.array_equal(numpy_output, expected.numpy())

    torch_output = gguf_module._dequantize_sign_only_torch(
        packed,
        block_size=SIGN_BLOCK,
        type_size=SIGN_TYPE_SIZE,
        device="cpu",
        dtype=dtype,
    )
    assert torch_output.dtype == dtype
    assert torch.equal(torch_output, expected)


def test_sign_only_numpy_decode_peak_is_bounded():
    rows, columns = 4096, 4096
    packed = _sign_only_packed(rows, columns, seed=3)
    # The 64 MiB FP32 output is unavoidable. The old full-row decode built
    # unpacked bit and sign planes beside it and peaked at 81.07 MiB.
    limit = rows * columns * 4 + 12 * MIB
    peak, output = _tracemalloc_peak(
        lambda: gguf_module._dequantize_sign_only_numpy(packed, block_size=SIGN_BLOCK, type_size=SIGN_TYPE_SIZE)
    )
    assert output.shape == (rows, columns)
    assert output.dtype == np.float32
    assert peak <= limit, f"sign-only NumPy decode peaked at {peak / MIB:.2f} MiB (limit {limit / MIB:.2f} MiB)"


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("dtype", "limit_extra"),
    [(torch.float32, 18), (torch.float16, 21), (torch.bfloat16, 21)],
)
def test_sign_only_cuda_decode_peak_is_bounded(dtype, limit_extra):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rows, columns = 4096, 4096
    packed = torch.from_numpy(_sign_only_packed(rows, columns, seed=5)).cuda()
    output_bytes = rows * columns * torch.empty(0, dtype=dtype).element_size()
    limit = output_bytes + limit_extra * MIB
    peak, output = _cuda_peak(
        lambda: gguf_module._dequantize_sign_only_torch(
            packed,
            block_size=SIGN_BLOCK,
            type_size=SIGN_TYPE_SIZE,
            device="cuda",
            dtype=dtype,
        )
    )
    assert output.shape == (rows, columns)
    assert output.dtype == dtype
    assert output.is_contiguous()
    assert torch.equal(output.cpu(), _sign_only_oracle(packed.cpu().numpy(), dtype))
    assert peak <= limit, f"sign-only CUDA {dtype} decode peaked at {peak / MIB:.2f} MiB (limit {limit / MIB:.2f} MiB)"


@pytest.mark.parametrize(
    ("qtype", "limit_mib"),
    [
        ("Q4_K", 48),
        ("Q6_K", 48),
        ("Q2_0", 56),
        ("Q8_1", 64),
        ("Q8_0", 56),
        ("Q1_0", 20),
    ],
)
def test_quantize_pack_peak_is_bounded(qtype, limit_mib):
    rows, columns = 4096, 4096
    weight = np.random.default_rng(7).normal(size=(rows, columns)).astype(np.float32)
    peak, packed = _tracemalloc_peak(lambda: gguf_module._quantize_gguf_tensor_numpy(weight, qtype))
    assert packed.shape[0] == rows
    assert peak <= limit_mib * MIB, f"{qtype} pack peaked at {peak / MIB:.2f} MiB (limit {limit_mib:.2f} MiB)"


@pytest.mark.parametrize("qtype", ["Q4_K", "Q6_K", "Q2_0", "Q8_1", "Q8_0", "Q1_0"])
def test_chunked_quantize_matches_row_oracle(qtype):
    rows, columns = 4097, 256  # crosses the 1M-element pack chunk boundary
    weight = np.random.default_rng(13).normal(size=(rows, columns)).astype(np.float32)
    # Exercise the simple-scale underflow repair path in the first rows.
    weight[0] *= 1e-8
    weight[1] *= 1e-5
    weight[2] = 0.0

    chunked = gguf_module._quantize_gguf_tensor_numpy(weight, qtype)
    per_row = np.concatenate(
        [gguf_module._quantize_gguf_tensor_numpy(weight[row : row + 1], qtype) for row in range(rows)],
        axis=0,
    )
    assert chunked.shape == per_row.shape
    assert np.array_equal(chunked, per_row)


def test_f16_to_fp32_torch_decode_peak_is_bounded():
    rows, columns = 4096, 4096
    data = np.random.default_rng(17).normal(size=(rows, columns)).astype(np.float16)
    output_bytes = rows * columns * torch.float32.itemsize
    limit = output_bytes + 8 * MIB

    gc.collect()
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        torch_peak, tensor = _profiler_peak(
            lambda: internal_gguf.dequantize_to_torch(
                data,
                internal_gguf.GGMLQuantizationType.F16,
                device="cpu",
                dtype=torch.float32,
            )
        )
        _, numpy_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # The old path copied the narrow FP16 array first, then allocated the
    # full-width FP32 Torch tensor while that copy was still live.
    combined_peak = (numpy_peak - baseline) + torch_peak
    assert combined_peak <= limit, (
        f"F16->FP32 load peaked at {combined_peak / MIB:.2f} MiB (limit {limit / MIB:.2f} MiB)"
    )
    expected = torch.from_numpy(data.astype(np.float32))
    assert tensor.dtype == torch.float32
    assert torch.equal(tensor, expected)
    data[...] = 0
    assert torch.equal(tensor, expected)


def test_f16_to_fp32_fallback_layouts_match_reference():
    rows, columns = 64, 256
    base = np.random.default_rng(23).normal(size=(rows, columns * 2)).astype(np.float16)
    inputs = [
        base[:, ::2],
        base.copy(),
        base.astype(base.dtype.newbyteorder(">")),
    ]
    inputs[1].setflags(write=False)
    for data in inputs:
        actual = internal_gguf.dequantize_to_torch(
            data,
            internal_gguf.GGMLQuantizationType.F16,
            device="cpu",
            dtype=torch.float32,
        )
        expected = torch.from_numpy(data.astype(np.float32))
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected)
        data_pointer = data.__array_interface__["data"][0]
        assert actual.untyped_storage().data_ptr() != data_pointer


def test_cpp_cpu_biased_epilogue_peak_is_bounded():
    rows, out_features = 2048, 8192
    module = GGUFCppKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=2048,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        exact_matmul=False,
    )
    module.bias.fill_(0.125)
    x_flat = torch.empty(rows, 2048, dtype=torch.float16)
    native = torch.empty(rows, out_features, dtype=torch.float32)
    result_bytes = rows * out_features * torch.float16.itemsize

    with torch.inference_mode():
        peak, result = _profiler_peak(lambda: _finish_ggml_output(module, x_flat, native))

    assert result.dtype == torch.float16
    assert result.shape == (rows, out_features)
    # The old path allocated a second full FP32 add plane (64 MiB) and then
    # overlapped it with the 32 MiB FP16 cast. The chunked path allocates the
    # 32 MiB result plus a 2 MiB chunk.
    limit = result_bytes + 16 * MIB
    assert peak <= limit, (
        f"CPU biased epilogue peaked at {peak / MIB:.2f} allocation bytes (limit {limit / MIB:.2f} bytes)"
    )


def test_cpp_cpu_biased_epilogue_matches_reference_bitwise():
    rows, out_features = 32, 512
    module = GGUFCppKernel(
        bits="q8_0",
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=64,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        exact_matmul=False,
    )
    generator = torch.Generator().manual_seed(19)
    module.bias.copy_(torch.randn(out_features, generator=generator, dtype=torch.float32))
    x_flat = torch.empty(rows, 64, dtype=torch.bfloat16)
    native = torch.randn(rows, out_features, generator=generator, dtype=torch.float32)
    native_before = native.clone()

    with torch.inference_mode():
        actual = _finish_ggml_output(module, x_flat, native)
    expected = (native + module.bias).to(x_flat.dtype)
    assert actual.dtype == x_flat.dtype
    assert torch.equal(actual, expected)
    assert torch.equal(native, native_before)
