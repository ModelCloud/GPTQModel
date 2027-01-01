# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded Marlin activation-order permutation scratch.

Marlin's activation-order path used to permute the full ``M x K`` activation
plane into one ``a_tmp`` buffer before the GEMM.  Large prefill batches now
permute only the rows of each launch chunk into a bounded buffer, so the
capacity query caps ``a_tmp`` at 2048 rows.  These tests pin the capacity,
the peak allocation, bitwise parity against the legacy full-size scratch,
the independent FP64 oracle, graph replay and the non-permuting control.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils import marlin as marlin_utils
from scripts.marlin_scratch_fixture import gemm_arguments, make_layer
from tests.accelerator_gates import requires_nvidia_cuda


_MAX_PERMUTE_ROWS = 2048
_LARGE_N_PERMUTE_ROWS = 1024
_PEAK_MARGIN_BYTES = 256 * 1024


def _skip_reason() -> str | None:
    if not requires_nvidia_cuda():
        return "NVIDIA CUDA required for the Marlin permutation scratch test"
    if torch.cuda.get_device_capability() < (8, 0):
        return "Marlin requires NVIDIA CUDA compute capability >= 8.0"
    if marlin_utils.marlin_import_exception is not None:
        return f"Marlin kernel unavailable: {marlin_utils.marlin_import_exception}"
    return None


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or ""),
]


def _bounded_a_count(m: int, k: int, n: int) -> int:
    cap = _MAX_PERMUTE_ROWS if n <= 4096 else _LARGE_N_PERMUTE_ROWS
    return min(m, cap) * k


def _feasible_thread_n(n: int, m: int) -> int:
    if n % 256 == 0:
        feasible = 256
    elif n % 128 == 0:
        feasible = 128
    else:
        feasible = 64
    return min(feasible, 128) if m <= 16 else feasible


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [4096, 4160])
def test_permutation_scratch_capacity_is_capped(dtype, n):
    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    k = 256
    for m in (1, 16, 2048, 2049, 4096):
        a = torch.empty(m, k, dtype=dtype, device=device)
        c_count, a_count = marlin_utils.marlin_scratch_sizes(
            a, m, k, True, True, size_n=n
        )
        expected_c = sms * min(((m + 15) // 16) * 16, 64) * _feasible_thread_n(n, m)
        assert c_count == expected_c
        assert a_count == _bounded_a_count(m, k, n)
        _, off_count = marlin_utils.marlin_scratch_sizes(a, m, k, True, False)
        assert off_count == 0
        c_off, _ = marlin_utils.marlin_scratch_sizes(a, m, k, False, True)
        assert c_off == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_large_m_peak_and_legacy_parity(dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    k, n, m = 2048, 1024, 4097
    layer, dense, _ = make_layer(
        "gptq", dtype, k=k, n=n, act_order=True, bias=False
    )
    generator = torch.Generator(device=device).manual_seed(31)
    x = torch.randn(m, k, device=device, dtype=dtype, generator=generator) / k**.5
    args = gemm_arguments(layer, x, fp32=True)
    c_count, a_count = marlin_utils.marlin_scratch_sizes(
        args["a"], m, k, True, True, size_n=n
    )
    bounded_a_count = _bounded_a_count(m, k, n)

    for _ in range(2):
        warmup = marlin_utils.gptq_marlin_gemm(**args)
        del warmup
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    actual = marlin_utils.gptq_marlin_gemm(**args)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    output_bytes = m * n * actual.element_size()
    scratch_bytes = c_count * 4 + bounded_a_count * x.element_size()
    assert peak <= output_bytes + scratch_bytes + _PEAK_MARGIN_BYTES
    assert a_count == bounded_a_count

    # The legacy full-size caller-owned permutation buffer still satisfies
    # capacity validation and must reproduce the bounded call bit for bit.
    legacy_c = torch.empty(c_count, dtype=torch.float32, device=device)
    legacy_a = torch.empty(m * k, dtype=dtype, device=device)
    legacy = marlin_utils.gptq_marlin_gemm(
        **args, c_tmp=legacy_c, a_tmp=legacy_a
    )
    assert torch.equal(actual, legacy)

    # Independent dense oracle: logical weights built before Marlin packing.
    expected = x.double() @ dense.double()
    # BF16 weight/scale quantization is coarser than FP16; both stay within
    # the 2e-3 inference acceptance limit, with a tighter FP16 absolute gate.
    atol = 2e-3 if dtype == torch.bfloat16 else 2e-4
    torch.testing.assert_close(
        actual.double(), expected, rtol=2e-3, atol=atol
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("m", [2048, 2049, 4097])
def test_odd_rows_bounded_parity(dtype, bits, m):
    device = torch.device("cuda", torch.cuda.current_device())
    k, n = 1024, 512
    layer, _, _ = make_layer(
        "gptq", dtype, k=k, n=n, act_order=True, bits=bits, bias=False
    )
    x = torch.randn(m, k, device=device, dtype=dtype) / k**.5
    args = gemm_arguments(layer, x, fp32=True)
    c_count, a_count = marlin_utils.marlin_scratch_sizes(
        args["a"], m, k, True, True, size_n=n
    )
    assert a_count == _bounded_a_count(m, k, n)
    actual = marlin_utils.gptq_marlin_gemm(**args)
    legacy_c = torch.empty(c_count, dtype=torch.float32, device=device)
    legacy_a = torch.empty(m * k, dtype=dtype, device=device)
    legacy = marlin_utils.gptq_marlin_gemm(
        **args, c_tmp=legacy_c, a_tmp=legacy_a
    )
    assert torch.equal(actual, legacy)
    assert torch.equal(actual, marlin_utils.gptq_marlin_gemm(**args))


def test_partial_k_group_path_parity():
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    k, n, m = 1024, 512, 2049
    layer, dense, _ = make_layer(
        "gptq", dtype, k=k, n=n, act_order=True, bias=False
    )
    x = torch.randn(m, k, device=device, dtype=dtype) / k**.5
    args = gemm_arguments(layer, x, fp32=True)
    args["is_k_full"] = False
    c_count, a_count = marlin_utils.marlin_scratch_sizes(
        args["a"], m, k, True, True, size_n=n
    )
    assert a_count == _bounded_a_count(m, k, n)
    actual = marlin_utils.gptq_marlin_gemm(**args)
    legacy_c = torch.empty(c_count, dtype=torch.float32, device=device)
    legacy_a = torch.empty(m * k, dtype=dtype, device=device)
    legacy = marlin_utils.gptq_marlin_gemm(
        **args, c_tmp=legacy_c, a_tmp=legacy_a
    )
    assert torch.equal(actual, legacy)
    expected = x.double() @ dense.double()
    torch.testing.assert_close(actual.double(), expected, rtol=2e-3, atol=2e-4)


def test_multi_chunk_graph_replay():
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    k, n, m = 512, 256, 2049
    layer, dense, _ = make_layer(
        "gptq", dtype, k=k, n=n, act_order=True, bias=False
    )
    x = torch.randn(m, k, device=device, dtype=dtype) / k**.5
    args = gemm_arguments(layer, x, fp32=True)
    c_count, a_count = marlin_utils.marlin_scratch_sizes(
        args["a"], m, k, True, True, size_n=n
    )
    assert a_count == _bounded_a_count(m, k, n)
    c_tmp = torch.empty(c_count, dtype=torch.float32, device=device)
    a_tmp = torch.empty(a_count, dtype=dtype, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            marlin_utils.gptq_marlin_gemm(**args, c_tmp=c_tmp, a_tmp=a_tmp)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = marlin_utils.gptq_marlin_gemm(
            **args, c_tmp=c_tmp, a_tmp=a_tmp
        )
    for _ in range(3):
        x.copy_(torch.randn_like(x) / k**.5)
        graph.replay()
        eager = marlin_utils.gptq_marlin_gemm(
            **args, c_tmp=c_tmp, a_tmp=a_tmp
        )
        assert torch.equal(output, eager)
    expected = x.double() @ dense.double()
    torch.testing.assert_close(output.double(), expected, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_wide_n_permutation_scratch_cap(dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    k, n, m = 1024, 8192, 2049
    layer, dense, _ = make_layer(
        "gptq", dtype, k=k, n=n, act_order=True, bias=False
    )
    x = torch.randn(m, k, device=device, dtype=dtype) / k**.5
    args = gemm_arguments(layer, x, fp32=True)
    c_count = sms * min(((m + 15) // 16) * 16, 64) * _feasible_thread_n(n, m)
    bounded_a = min(m, _LARGE_N_PERMUTE_ROWS) * k

    for _ in range(2):
        warmup = marlin_utils.gptq_marlin_gemm(**args)
        del warmup
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    actual = marlin_utils.gptq_marlin_gemm(**args)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    output_bytes = m * n * actual.element_size()
    assert peak <= (
        output_bytes + c_count * 4 + bounded_a * x.element_size()
        + _PEAK_MARGIN_BYTES
    )

    legacy_c = torch.empty(c_count, dtype=torch.float32, device=device)
    legacy_a = torch.empty(
        min(m, _MAX_PERMUTE_ROWS) * k, dtype=dtype, device=device
    )
    legacy = marlin_utils.gptq_marlin_gemm(
        **args, c_tmp=legacy_c, a_tmp=legacy_a
    )
    assert torch.equal(actual, legacy)
    expected = x.double() @ dense.double()
    atol = 2e-3 if dtype == torch.bfloat16 else 2e-4
    torch.testing.assert_close(actual.double(), expected, rtol=2e-3, atol=atol)


def test_narrow_n_reduction_scratch_cap():
    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    dtype = torch.float16
    k, n, m = 1024, 320, 64
    layer, dense, _ = make_layer(
        "gptq", dtype, k=k, n=n, act_order=False, bias=False
    )
    x = torch.randn(m, k, device=device, dtype=dtype) / k**.5
    args = gemm_arguments(layer, x, fp32=True)
    c_count = sms * 64 * 64

    for _ in range(2):
        warmup = marlin_utils.gptq_marlin_gemm(**args)
        del warmup
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    actual = marlin_utils.gptq_marlin_gemm(**args)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    output_bytes = m * n * actual.element_size()
    assert peak <= output_bytes + c_count * 4 + _PEAK_MARGIN_BYTES

    legacy_c = torch.empty(sms * 64 * 256, dtype=torch.float32, device=device)
    legacy = marlin_utils.gptq_marlin_gemm(**args, c_tmp=legacy_c)
    assert torch.equal(actual, legacy)
    expected = x.double() @ dense.double()
    torch.testing.assert_close(actual.double(), expected, rtol=2e-3, atol=2e-4)
