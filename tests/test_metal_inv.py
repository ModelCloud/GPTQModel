# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity, envelope and speed tests for the Metal matrix inverse."""

import time

import numpy as np
import pytest
import torch

from gptqmodel_torch.linalg.inv import INV_DIM, inv, inv_ex, inv_supported
from tests.metal_linalg_helpers import rel, requires_metal, spd


def _best_ms(fn, *, rounds: int = 5, iters: int = 20) -> float:
    """Best-of-``rounds`` wall time per call, with warmup and an MPS sync."""

    best = float("inf")
    for _ in range(rounds):
        for _ in range(3):
            fn()
        torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.mps.synchronize()
        best = min(best, (time.perf_counter() - start) / iters * 1e3)
    return best


@requires_metal
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_float64_oracle(seed):
    torch.manual_seed(seed)
    a = torch.randn(INV_DIM, INV_DIM)
    actual = inv(a.to("mps"))
    expected = torch.linalg.inv(a.double())
    assert rel(actual, expected) < 1e-4


@requires_metal
def test_matches_float64_oracle_on_spd():
    a = spd(INV_DIM, seed=7).float()
    assert rel(inv(a.to("mps")), torch.linalg.inv(a.double())) < 1e-6


@requires_metal
def test_matches_torch():
    torch.manual_seed(11)
    a = torch.randn(INV_DIM, INV_DIM)
    actual = inv(a.to("mps"))
    expected = torch.linalg.inv(a)
    assert rel(actual, expected) < 1e-4
    np.testing.assert_allclose(actual.cpu().numpy(), expected.numpy(), rtol=1e-4, atol=1e-5)


@requires_metal
def test_batched_shape_and_device():
    torch.manual_seed(3)
    a = torch.randn(2, 3, INV_DIM, INV_DIM)
    actual = inv(a.to("mps"))
    assert actual.shape == a.shape
    assert actual.dtype is torch.float32
    assert actual.device.type == "mps"
    assert rel(actual, torch.linalg.inv(a.double())) < 1e-4


@requires_metal
def test_does_not_mutate_input():
    torch.manual_seed(5)
    a = torch.randn(INV_DIM, INV_DIM)
    before = a.clone()
    inv(a.to("mps"))
    assert torch.equal(a, before)


@requires_metal
def test_accepts_noncontiguous_view():
    torch.manual_seed(6)
    base = torch.randn(INV_DIM, INV_DIM)
    view = base.t()
    assert not view.is_contiguous()
    actual = inv(view.to("mps"))
    assert rel(actual, torch.linalg.inv(base.t().double())) < 1e-4


@requires_metal
def test_inv_ex_reports_zero_info():
    torch.manual_seed(8)
    a = torch.randn(2, INV_DIM, INV_DIM)
    inverse, info = inv_ex(a.to("mps"))
    assert inverse.shape == a.shape
    assert info.shape == (2,)
    assert info.dtype is torch.int32
    assert not info.any()


@requires_metal
def test_supported_envelope():
    assert inv_supported(torch.empty(INV_DIM, INV_DIM))
    assert inv_supported(torch.empty(4, INV_DIM, INV_DIM))
    assert not inv_supported(torch.empty(32, 32))
    assert not inv_supported(torch.empty(96, 96))
    assert not inv_supported(torch.empty(128, 128))
    assert not inv_supported(torch.empty(INV_DIM, INV_DIM, dtype=torch.float64))
    assert not inv_supported(torch.empty(INV_DIM, INV_DIM, dtype=torch.int32))
    assert not inv_supported(torch.empty(INV_DIM, 2 * INV_DIM))
    assert not inv_supported(torch.empty(INV_DIM))
    assert not inv_supported("not a tensor")


def test_raises_outside_envelope():
    with pytest.raises(ValueError):
        inv(torch.empty(128, 128))
    with pytest.raises(ValueError):
        inv(torch.empty(INV_DIM, INV_DIM, dtype=torch.float64))


@requires_metal
def test_beats_torch_at_documented_shape():
    torch.manual_seed(0)
    a = torch.randn(INV_DIM, INV_DIM, device="mps")
    metal = _best_ms(lambda: inv(a))
    native = _best_ms(lambda: torch.linalg.inv(a))
    assert metal < native, f"Metal {metal:.3f} ms vs torch {native:.3f} ms"
