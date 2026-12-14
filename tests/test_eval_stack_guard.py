# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import sys

import pytest

from tests import eval_stack


def _install_fake_evalution(tmp_path, monkeypatch, engine_source, *, tokenicer_source=None):
    package = tmp_path / "evalution"
    (package / "engines").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "engines" / "__init__.py").write_text("")
    (package / "engines" / "transformers.py").write_text(engine_source)
    if tokenicer_source is not None:
        (tmp_path / "tokenicer.py").write_text(tokenicer_source)

    for name in (
        "evalution",
        "evalution.engines",
        "evalution.engines.transformers",
        "tokenicer",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))


def test_usable_evalution_does_not_skip(tmp_path, monkeypatch):
    _install_fake_evalution(tmp_path, monkeypatch, "class Session:\n    pass\n")

    eval_stack.require_eval_stack()


def test_missing_evalution_skips(monkeypatch):
    class _MissingEvalution:
        @staticmethod
        def import_module(name):
            raise ModuleNotFoundError(f"No module named {name!r}", name="evalution")

    monkeypatch.setattr(eval_stack, "importlib", _MissingEvalution)

    with pytest.raises(pytest.skip.Exception) as caught:
        eval_stack.require_eval_stack()

    assert "evalution is not installed" in str(caught.value)


def test_removed_tokenicer_api_skips_with_versions(tmp_path, monkeypatch):
    _install_fake_evalution(
        tmp_path,
        monkeypatch,
        "from tokenicer import Tokenicer\n",
        tokenicer_source="VALUE = 1\n",
    )
    versions = {"evalution": "0.0.17", "tokenicer": "0.1.7"}
    monkeypatch.setattr(
        eval_stack,
        "_distribution_version",
        lambda distribution: versions[distribution],
    )

    with pytest.raises(pytest.skip.Exception) as caught:
        eval_stack.require_eval_stack()

    assert str(caught.value) == ("evalution 0.0.17 requires tokenicer.Tokenicer, removed in tokenicer 0.1.7")


def test_unrelated_engine_import_error_fails_loudly(tmp_path, monkeypatch):
    _install_fake_evalution(
        tmp_path,
        monkeypatch,
        "raise ImportError('native extension is missing', name='native_ext')\n",
    )

    with pytest.raises(ImportError) as caught:
        eval_stack.require_eval_stack()

    assert "native extension is missing" in str(caught.value)
