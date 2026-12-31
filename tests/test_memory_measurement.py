# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Self-checks for the shared accelerator peak-memory measurement helper."""

from __future__ import annotations

import weakref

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
    assert tensor_bytes(base[:0]) == base.untyped_storage().nbytes()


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
    a = torch.randn(1024, 128, dtype=torch.float32, device="cuda")
    b = torch.randn(128, 512, dtype=torch.float32, device="cuda")
    out = torch.empty(1024, 512, dtype=torch.float32, device="cuda")

    def mm() -> None:
        torch.mm(a, b, out=out)

    measured = measure_peak_memory(mm, baseline_operator=mm, warmup=1)
    assert measured.baseline_operator_bytes == workspace
    measured.assert_within(
        max(measured.baseline_operator_bytes, 1024 * 1024),
        label="mm",
        include_returned=False,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_steady_budget_only_credits_steady_output():
    size = 2 * MIB
    first = True

    def allocate():
        nonlocal first
        temporary = torch.empty(size, dtype=torch.uint8, device="cuda")
        if first:
            first = False
            return temporary
        return torch.empty(1, dtype=torch.uint8, device="cuda")

    report = measure_peak_memory(allocate)
    assert report.returned_bytes == 1
    with pytest.raises(AssertionError, match="steady peak"):
        report.assert_within(MIB, label="temporary")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_baseline_credits_workspace_without_its_output():
    size = 2 * MIB

    def baseline():
        return torch.empty(size, dtype=torch.uint8, device="cuda")

    def allocate():
        torch.empty(size, dtype=torch.uint8, device="cuda")

    report = measure_peak_memory(allocate, baseline_operator=baseline)
    assert report.baseline_operator_bytes == 0
    with pytest.raises(AssertionError, match="steady peak"):
        report.assert_within(MIB, label="temporary")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_setup_state_is_released_before_the_next_trial():
    state_refs = []

    def setup():
        assert all(ref() is None for ref in state_refs)
        state = torch.empty(MIB, dtype=torch.uint8, device="cuda")
        state_refs.append(weakref.ref(state))

        def run():
            return state.clone()

        return run

    report = measure_peak_memory(setup=setup, warmup=2)
    assert len(state_refs) == 4
    assert all(ref() is None for ref in state_refs)
    assert report.returned_bytes == MIB


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
def test_baseline_uses_fresh_setup_and_steady_workspace():
    calls = []
    states = []

    def setup():
        assert all(ref() is None for ref in states)
        state = torch.empty(MIB, dtype=torch.uint8, device="cuda")
        states.append(weakref.ref(state))

        def run():
            calls.append(weakref.ref(state))
            # A one-time allocation must not enlarge the steady budget.
            torch.empty((4 if len(calls) == 1 else 1) * MIB, dtype=torch.uint8, device="cuda")

        return run

    def allocate():
        torch.empty(3 * MIB, dtype=torch.uint8, device="cuda")

    report = measure_peak_memory(allocate, baseline_setup=setup)
    assert report.baseline_operator_bytes == MIB
    assert len(states) == len(calls) == 2
    with pytest.raises(AssertionError, match="steady peak"):
        report.assert_within(MIB, label="temporary")
