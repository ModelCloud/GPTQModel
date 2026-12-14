# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import sys
import types

import pytest

from tests.eval_stack import require_eval_stack


def _fake_package(monkeypatch, name, attributes):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attributes.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_missing_evalution_skips(monkeypatch):
    monkeypatch.setitem(sys.modules, "evalution", None)

    with pytest.raises(pytest.skip.Exception):
        require_eval_stack()


def test_unimportable_engine_skips_with_the_reason(monkeypatch):
    _fake_package(monkeypatch, "evalution", {})
    _fake_package(monkeypatch, "evalution.engines", {})
    # A ``None`` entry makes ``import evalution.engines.transformers`` raise the
    # same ImportError a mismatched release produces.
    monkeypatch.setitem(sys.modules, "evalution.engines.transformers", None)

    with pytest.raises(pytest.skip.Exception) as caught:
        require_eval_stack()

    assert "cannot import its transformers engine" in str(caught.value)


def test_importable_engine_does_not_skip(monkeypatch):
    _fake_package(monkeypatch, "evalution", {})
    _fake_package(monkeypatch, "evalution.engines", {})
    _fake_package(monkeypatch, "evalution.engines.transformers", {})

    require_eval_stack()
