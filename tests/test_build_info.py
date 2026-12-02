# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Runtime provenance order: the build stamp, then git, then nothing."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_commit_cache():
    from gptqmodel import _build_info

    _build_info.resolve_commit.cache_clear()
    yield
    _build_info.resolve_commit.cache_clear()


@pytest.mark.parametrize(
    ("stamped", "git", "expected"),
    [
        ("abc1234", "def5678", "abc1234"),
        ("  ", "def5678", "def5678"),
        (None, "def5678", "def5678"),
        (None, None, None),
    ],
)
def test_resolve_commit_prefers_the_build_stamp_then_git(monkeypatch, stamped, git, expected):
    from gptqmodel import _build_info

    monkeypatch.setattr(_build_info, "_STAMPED_COMMIT", stamped)
    monkeypatch.setattr(_build_info, "_git_commit", lambda: git)
    assert _build_info.resolve_commit() == expected
