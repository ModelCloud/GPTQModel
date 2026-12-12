# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shape-aware selection between dense torch and fused NFX-packed kernels."""

import time

import pytest
import torch

import gptqmodel_nfx.autotune as autotune


mx = pytest.importorskip("mlx.core")
needs_metal = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="the fused path needs an MPS device"
)


@pytest.fixture(autouse=True)
def _clear_decisions():
    autotune.reset()
    yield
    autotune.reset()


def test_decision_requires_the_margin_before_preferring_packed():
    # A 4% win is a real win and must be taken.
    win = autotune.record(4096, 4096, torch.float32, dense_ms=1.00, packed_ms=0.96)
    assert win.packed_wins

    # A 0.2% win is inside MARGIN, so it stays on the dense path.
    close = autotune.record(2048, 2048, torch.float32, dense_ms=1.00, packed_ms=0.998)
    assert not close.packed_wins

    clear = autotune.record(8192, 8192, torch.float32, dense_ms=1.00, packed_ms=0.70)
    assert clear.packed_wins
    assert clear.speedup == pytest.approx(1.0 / 0.7)


def test_should_pack_is_false_for_unmeasured_and_small_shapes():
    # Unmeasured: no evidence, so keep the dense path.
    assert not autotune.should_pack(8192, 8192, torch.float32)

    # Measured, but below MIN_AUTOTUNE_BYTES the op is launch bound.
    autotune.record(1024, 1024, torch.float32, dense_ms=1.0, packed_ms=0.1)
    assert not autotune.should_pack(1024, 1024, torch.float32)

    # Measured and large enough: follow the record.
    autotune.record(8192, 8192, torch.float32, dense_ms=1.0, packed_ms=0.5)
    assert autotune.should_pack(8192, 8192, torch.float32)


def test_should_pack_is_false_for_unsupported_dtype():
    autotune.record(8192, 8192, torch.float32, dense_ms=1.0, packed_ms=0.5)
    assert not autotune.should_pack(8192, 8192, torch.int32)


def test_reset_forgets_every_decision():
    autotune.record(8192, 8192, torch.float32, dense_ms=1.0, packed_ms=0.5)
    assert autotune.decision(8192, 8192, torch.float32) is not None
    autotune.reset()
    assert autotune.decision(8192, 8192, torch.float32) is None


def test_auto_vector_norm_falls_back_without_a_packed_tensor():
    x = torch.randn(64, 64, device="mps")
    actual = autotune.auto_vector_norm(x, ord=2, dim=-1)
    expected = torch.linalg.vector_norm(x, ord=2, dim=-1)
    torch.testing.assert_close(actual, expected)


@needs_metal
def test_auto_vector_norm_measures_once_then_follows_the_winner():
    import gptqmodel_nfx as nfx

    n = 8192
    weight = torch.randn(n, n, dtype=torch.float32)
    packed, escapes, exp_base = nfx.encode(weight)
    on_device = weight.to("mps")
    handle = (packed.to("mps"), escapes.to("mps"), exp_base)

    first = autotune.auto_vector_norm(on_device, packed=handle)
    assert autotune.decision(n, n, torch.float32) is not None

    # The second call must not re-measure.
    started = time.perf_counter()
    second = autotune.auto_vector_norm(on_device, packed=handle)
    elapsed = time.perf_counter() - started
    torch.mps.synchronize()

    expected = torch.linalg.vector_norm(weight, ord=2, dim=-1)
    torch.testing.assert_close(first.cpu(), expected, rtol=2e-5, atol=1e-4)
    torch.testing.assert_close(second.cpu(), expected, rtol=2e-5, atol=1e-4)
    # One path, not two: the measured pair costs at least twice this.
    assert elapsed < 0.5


@needs_metal
def test_fused_norm_is_not_decoder_bound():
    """Guard the word-wise decoder: the scalar bit reader was ~180x slower.

    This is a regression guard, not a crossover claim. At 256 MiB the two
    paths are within a few percent (the true crossover is near 512 MiB), but
    the byte-at-a-time decoder took 89.6 ms here, so a 1.6x ceiling still
    catches it decisively.
    """

    import gptqmodel_nfx as nfx
    import gptqmodel_nfx.fused_norm as fused_norm

    n = 8192
    weight = torch.randn(n, n, dtype=torch.float32)
    packed, escapes, exp_base = nfx.encode(weight)
    on_device = weight.to("mps")
    handle = (packed.to("mps"), escapes.to("mps"), exp_base)

    def best(fn, repeats=8):
        for _ in range(3):
            fn()
        torch.mps.synchronize()
        fastest = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            torch.mps.synchronize()
            fastest = min(fastest, time.perf_counter() - start)
        return fastest

    dense = best(lambda: torch.linalg.vector_norm(on_device, ord=2, dim=-1))
    fused = best(
        lambda: fused_norm.vector_norm(
            handle[0], handle[1], handle[2], torch.float32, ord=2, dim=-1
        )
    )
    assert fused <= dense * 1.6, (
        f"fused NF28 norm {fused * 1e3:.3f} ms is {fused / dense:.1f}x the dense "
        f"torch time {dense * 1e3:.3f} ms at {n}x{n}; the word-wise decoder regressed"
    )
