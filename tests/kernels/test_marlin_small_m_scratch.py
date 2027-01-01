# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Marlin small-M reduction scratch capacity and peak-memory regression.

Marlin only instantiates ``thread_m_blocks=1`` tiles with ``thread_n <= 128``.
The reduction scratch for ``M <= 16`` therefore does not need the 256-wide
capacity used for larger batches.  This test checks the reported capacity,
the actual peak allocation of a default call, bitwise parity against the old
256-wide explicit scratch, and an independent dense oracle.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils import marlin as marlin_utils
from scripts.marlin_scratch_fixture import gemm_arguments, make_layer
from tests.accelerator_gates import requires_nvidia_cuda


def _skip_reason() -> str | None:
    if not requires_nvidia_cuda():
        return "NVIDIA CUDA required for the Marlin small-M scratch test"
    if torch.cuda.get_device_capability() < (8, 0):
        return "Marlin requires NVIDIA CUDA compute capability >= 8.0"
    if marlin_utils.marlin_import_exception is not None:
        return f"Marlin kernel unavailable: {marlin_utils.marlin_import_exception}"
    return None


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or ""),
]

_SMALL_M = (1, 8, 16)
_PEAK_MARGIN_BYTES = 256 * 1024


@pytest.mark.parametrize(
    "method,act_order",
    [("gptq", False), ("gptq", True), ("awq", False)],
)
def test_small_m_reduction_scratch_matches_legacy_capacity(method, act_order):
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    k, n = 1024, 1024
    layer, dense, bias = make_layer(method, dtype, k=k, n=n, act_order=act_order)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    expected_c = sms * 16 * 128
    legacy_c = sms * 16 * 256

    for m in _SMALL_M:
        x = torch.randn(m, k, device=device, dtype=dtype) / 32
        args = gemm_arguments(layer, x, fp32=True)
        has_act = bool(args["g_idx"].numel() and args["perm"].numel())
        c_count, a_count = marlin_utils.marlin_scratch_sizes(
            args["a"], m, k, True, has_act, size_n=n
        )
        assert c_count == expected_c
        assert a_count == (m * k if has_act else 0)

        for _ in range(2):
            marlin_utils.gptq_marlin_gemm(**args)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        actual = marlin_utils.gptq_marlin_gemm(**args)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        output_bytes = m * n * actual.element_size()
        a_bytes = a_count * x.element_size()
        assert peak <= expected_c * 4 + output_bytes + a_bytes + _PEAK_MARGIN_BYTES

        # The smaller default scratch must reproduce the legacy 256-wide
        # reduction bit for bit and agree with an independent dense oracle.
        legacy_c_tmp = torch.empty(legacy_c, dtype=torch.float32, device=device)
        legacy_a_tmp = (
            torch.empty(a_count, dtype=x.dtype, device=device) if a_count else None
        )
        legacy_out = marlin_utils.gptq_marlin_gemm(
            **args, c_tmp=legacy_c_tmp, a_tmp=legacy_a_tmp
        )
        assert torch.equal(actual, legacy_out)
        expected = x @ dense + bias
        torch.testing.assert_close(actual, expected, rtol=.05, atol=.05)
        del actual, legacy_out, legacy_c_tmp, legacy_a_tmp
        torch.cuda.empty_cache()


def test_m_above_16_keeps_wide_reduction_capacity():
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16
    k, n = 1024, 1024
    layer, _, _ = make_layer("gptq", dtype, k=k, n=n, act_order=False)
    x = torch.randn(17, k, device=device, dtype=dtype) / 32
    args = gemm_arguments(layer, x, fp32=True)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    c_count, a_count = marlin_utils.marlin_scratch_sizes(
        args["a"], 17, k, True, False, size_n=n
    )
    assert c_count == sms * 32 * 256
    assert a_count == 0
