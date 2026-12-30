# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Self-checks for the shared accelerator peak-memory measurement helper."""

from __future__ import annotations

import pytest
import torch

from tests.memory_measurement import (
    MIB,
    matmul_workspace_bytes,
    measure_peak_memory,
    tensor_bytes,
)


def test_tensor_bytes_counts_unique_storage():
    base = torch.empty(1024, dtype=torch.float32)
    view = base[:512]
    assert tensor_bytes((base, view, base[:256])) == base.untyped_storage().nbytes()
    assert tensor_bytes((base, torch.empty(0))) == base.untyped_storage().nbytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_measure_peak_memory_separates_returned_bytes_and_workspace():
    size = 2 * MIB

    def allocate() -> torch.Tensor:
        return torch.empty(size, dtype=torch.uint8, device="cuda")

    report = measure_peak_memory(allocate)
    assert report.returned_bytes == size
    assert report.steady_peak_bytes >= report.returned_bytes
    assert report.cold_peak_bytes >= report.returned_bytes
    assert report.baseline_operator_bytes == 0
    report.assert_within(64 * 1024, label="allocate", include_returned=True)

    workspace = matmul_workspace_bytes(
        (1024, 128),
        (128, 512),
        dtype=torch.float32,
        device="cuda",
    )
    assert workspace > 0
    a = torch.randn(1024, 128, dtype=torch.float32, device="cuda")
    b = torch.randn(128, 512, dtype=torch.float32, device="cuda")
    out = torch.empty(1024, 512, dtype=torch.float32, device="cuda")

    def mm() -> None:
        torch.mm(a, b, out=out)

    measured = measure_peak_memory(mm, baseline_operator=mm, warmup=1)
    assert measured.baseline_operator_bytes > 0
    measured.assert_within(
        max(measured.baseline_operator_bytes, 1024 * 1024),
        label="mm",
        include_returned=False,
    )
