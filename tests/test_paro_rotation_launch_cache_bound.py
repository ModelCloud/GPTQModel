# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#9720: the Paro rotation launch cache must stay bounded.

The cache key includes the token-row count (``batch * seq_len``), so a
long-running server that sees new prefill lengths adds one entry per length.
Before the fix the Python map, the persisted JSON and the native map all grew
without bound and every miss ran a ~130 ms launch autotune.
"""

from __future__ import annotations

import json

import pytest
import torch

from gptqmodel.utils import paro


class _FakeNative:
    """Count ``launch_config`` calls instead of building the CUDA extension."""

    def __init__(self) -> None:
        self.calls = 0

    def op(self, module, name):
        assert (module, name) == ("paro", "launch_config")

        def launch_config(x, krot, has_scale, group_size, cta_m, row_pad):
            self.calls += 1
            return 16, 1

        return launch_config


@pytest.fixture
def bounded_cache(monkeypatch):
    # ``raising=False`` keeps the regression meaningful on the pre-fix tree,
    # where the bound does not exist yet: the cache then grows past 8.
    monkeypatch.setattr(paro, "_ROTATION_LAUNCH_CONFIG_CACHE_MAX", 8, raising=False)
    monkeypatch.setattr(paro, "_rotation_autotune_cache_enabled", lambda: False)
    native = _FakeNative()
    monkeypatch.setattr(paro, "_extension_api", lambda: native)
    paro.clear_paro_rotation_autotune_cache()
    yield native
    paro.clear_paro_rotation_autotune_cache()


def _resolve(rows: int) -> tuple[int, int]:
    x = torch.zeros(rows, 64, device="cuda")
    return paro._resolve_rotation_launch(
        x,
        scales=None,
        group_size=64,
        krot=8,
        requested_cta_m=-2,
        requested_row_pad=-2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_python_launch_cache_is_bounded_and_recent_shapes_hit(bounded_cache):
    for rows in range(1, 41):
        assert _resolve(rows) == (16, 1)

    assert len(paro._ROTATION_LAUNCH_CONFIG_CACHE) == 8
    assert bounded_cache.calls == 40

    # The most recently used shape is a hit and must not autotune again.
    assert _resolve(40) == (16, 1)
    assert bounded_cache.calls == 40

    # An evicted shape re-autotunes; the cached value is only a memo.
    assert _resolve(1) == (16, 1)
    assert bounded_cache.calls == 41
    assert len(paro._ROTATION_LAUNCH_CONFIG_CACHE) == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_disk_launch_cache_is_bounded(monkeypatch, tmp_path, bounded_cache):
    path = tmp_path / "rotation_launch.json"
    monkeypatch.setattr(paro, "_rotation_autotune_cache_enabled", lambda: True)
    monkeypatch.setattr(paro, "_rotation_autotune_cache_path", lambda _device: path)

    for rows in range(1, 41):
        _resolve(rows)

    assert len(paro._ROTATION_AUTOTUNE_DISK_ENTRIES) == 8
    payload = json.loads(path.read_text())
    assert len(payload["entries"]) == 8
    # The newest shapes are the ones retained.
    assert {entry[2] for entry in payload["entries"]} == set(range(33, 41))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.cuda
def test_native_launch_cache_is_bounded(monkeypatch):
    if not paro._load_rotation_extension():
        pytest.skip("fused Paro rotation extension unavailable")

    monkeypatch.setattr(paro, "_rotation_autotune_cache_enabled", lambda: False)
    paro.clear_paro_rotation_autotune_cache()
    try:
        for rows in range(1, 300):
            x = torch.zeros(rows, 128, device="cuda")
            paro._resolve_rotation_launch(
                x,
                scales=None,
                group_size=128,
                krot=8,
                requested_cta_m=-2,
                requested_row_pad=-2,
            )
        assert paro._rotation_autotune_cache_size() <= 256
    finally:
        paro.clear_paro_rotation_autotune_cache()
