# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned load-report behavior for ``runtime.checkpoint_io``."""

from types import SimpleNamespace

import pytest

from gptqmodel.models.ports.runtime.checkpoint_io import _log_loading_report


class _Model:
    pass


def _info(**kwargs):
    info = SimpleNamespace(
        missing_keys=set(),
        unexpected_keys=set(),
        mismatched_keys=set(),
        error_msgs=[],
        conversion_errors={},
    )
    for key, value in kwargs.items():
        setattr(info, key, value)
    return info


def test_clean_load_logs_nothing(caplog):
    with caplog.at_level("WARNING"):
        _log_loading_report(_Model(), "source", False, _info())
    assert not caplog.records


def test_missing_and_unexpected_keys_are_reported(caplog):
    info = _info(missing_keys={"a.weight"}, unexpected_keys={"b.weight"})
    with caplog.at_level("WARNING"):
        _log_loading_report(_Model(), "source", False, info)
    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "LOAD REPORT" in message
    assert "MISSING" in message and "a.weight" in message
    assert "UNEXPECTED" in message and "b.weight" in message


def test_mismatched_shapes_require_ignore_flag():
    info = _info(mismatched_keys={("a.weight", (2, 3), (4, 3))})
    with pytest.raises(RuntimeError, match="ignore_mismatched_sizes"):
        _log_loading_report(_Model(), "source", False, info)
    _log_loading_report(_Model(), "source", True, info)


def test_load_errors_raise_before_mismatch_check():
    info = _info(error_msgs=["size mismatch for a.weight"])
    with pytest.raises(RuntimeError, match="ignore_mismatched_sizes"):
        _log_loading_report(_Model(), "source", True, info)
