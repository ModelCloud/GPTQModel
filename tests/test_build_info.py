# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Runtime provenance order: the live git checkout, then the build stamp, then nothing."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_commit_cache():
    from gptqmodel import _build_info

    _build_info._resolve_commit.cache_clear()
    yield
    _build_info._resolve_commit.cache_clear()


@pytest.mark.parametrize(
    ("stamped", "git", "expected"),
    [
        # A checkout's stamp goes stale on the next commit; live HEAD wins.
        ("abc1234", "def5678", "def5678"),
        # An installed wheel or sdist has no .git; its stamp is the only source.
        ("abc1234", None, "abc1234"),
        ("  ", "def5678", "def5678"),
        ("  ", None, None),
        (None, "def5678", "def5678"),
        (None, None, None),
    ],
)
def test_resolve_commit_prefers_the_checkout_then_the_build_stamp(monkeypatch, stamped, git, expected):
    from gptqmodel import _build_info

    monkeypatch.setattr(_build_info, "_STAMPED_COMMIT", stamped)
    monkeypatch.setattr(_build_info, "_git_commit", lambda *_args: git)
    assert _build_info.resolve_commit() == expected
