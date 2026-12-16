# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned remote-code module export."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from gptqmodel.utils.remote_code import custom_object_save


def test_custom_object_save_copies_relative_imports(tmp_path, monkeypatch):
    package = tmp_path / "remote_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (package / "model.py").write_text(
        "from .helper import VALUE\n\n\nclass RemoteModel:\n    _auto_class = 'AutoModel'\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    module = import_module("remote_pkg.model")
    output = tmp_path / "out"
    output.mkdir()
    config = SimpleNamespace(auto_map=None)

    saved = custom_object_save(module.RemoteModel(), output, config=config)

    assert {Path(path).name for path in saved} == {"model.py", "helper.py"}
    assert (output / "model.py").read_text(encoding="utf-8") == (
        package / "model.py"
    ).read_text(encoding="utf-8")
    assert (output / "helper.py").exists()
    assert config.auto_map == {"AutoModel": "model.RemoteModel"}
