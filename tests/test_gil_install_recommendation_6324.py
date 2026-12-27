# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The GIL warning must recommend an interpreter that can actually install us (#6324).

Since #3837 the package requires ``torch>=2.15.0``. torch 2.15 publishes
``cp314t``/``cp315t`` wheels but no ``cp313t`` wheel on PyPI or on any PyTorch
index, so a user who follows a "3.13t" recommendation cannot install the
current release: an unpinned ``pip install gptqmodel`` silently backtracks to
an old version instead.

These are documentation-contract assertions: they read the shipped text so the
recommendation cannot drift back to an interpreter with no wheels.
"""

from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
WARNING_SOURCE = REPO / "gptqmodel" / "utils" / "__init__.py"
LEDGER = REPO / "pytorch_gil_0_compat.md"


def _warning_text() -> str:
    """Return the concatenated GIL-enabled warning literal."""

    source = WARNING_SOURCE.read_text(encoding="utf-8")
    marker = "Python GIL is enabled:"
    start = source.index(marker)
    # The literal is written as adjacent string constants; read to the end of
    # the statement that starts at the marker.
    end = source.index(")\n", start)
    return source[start:end]


def test_gil_warning_recommends_3_14t():
    text = _warning_text()
    assert "3.14t" in text


def test_gil_warning_does_not_recommend_3_13t():
    text = _warning_text()
    assert "We recommend Python >= 3.13.3t" not in text
    assert "3.13.3t" not in text


def test_gil_warning_names_the_torch_floor():
    text = _warning_text()
    assert "PyTorch >= 2.15" in text or "Pytorch >= 2.15" in text


@pytest.mark.parametrize("needle", ["3.14t", "cp313t"])
def test_ledger_explains_why_3_13t_cannot_be_used(needle):
    text = LEDGER.read_text(encoding="utf-8")
    assert needle in text


def test_ledger_states_the_torch_requirement():
    text = LEDGER.read_text(encoding="utf-8")
    assert "torch>=2.15.0" in text
