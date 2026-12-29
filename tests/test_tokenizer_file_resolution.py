# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import serialized, util


def _run_without_transformers(body):
    script = (
        "import importlib.abc\n"
        "import sys\n"
        "\n"
        "class BlockTransformers(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'transformers' or fullname.startswith('transformers.'):\n"
        "            raise AssertionError(f'Transformers import attempted: {fullname}')\n"
        "        return None\n"
        "\n"
        "sys.meta_path.insert(0, BlockTransformers())\n"
        f"{body}\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
    )


def test_tokenizer_metadata_resolves_local_subfolder(tmp_path):
    selected = tmp_path / "selected"
    selected.mkdir()
    (selected / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 4096}),
        encoding="utf-8",
    )

    metadata = util._tokenizer_metadata(
        str(tmp_path),
        "tokenizer_config.json",
        subfolder="selected",
    )

    assert metadata == {"model_max_length": 4096}


def test_tokenizer_file_uses_hub_download_selection(monkeypatch):
    calls = []

    def download(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs))
        return "/cache/tokenizer.json"

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)

    resolved = util._tokenizer_file(
        "org/model",
        "tokenizer.json",
        revision="abc123",
        subfolder="nested",
        cache_dir="/cache",
        token="secret",
        local_files_only=True,
        force_download=True,
        repo_type="model",
    )

    assert resolved == "/cache/tokenizer.json"
    assert calls == [(
        "org/model",
        "tokenizer.json",
        {
            "revision": "abc123",
            "subfolder": "nested",
            "cache_dir": "/cache",
            "token": "secret",
            "local_files_only": True,
            "force_download": True,
            "repo_type": "model",
        },
    )]


def test_tokenizer_file_returns_none_when_hub_entry_is_missing(monkeypatch):
    def missing(*_args, **_kwargs):
        raise OSError("missing")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", missing)

    assert util._tokenizer_file("org/model", "tokenizer.json") is None


def test_tokenizer_file_rejects_escaping_local_symlink(tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "tokenizer.json").symlink_to(outside)

    with pytest.raises(ValueError, match="resolves outside"):
        util._tokenizer_file(str(checkpoint), "tokenizer.json")


def test_tokenizer_file_resolution_imports_without_transformers():
    result = _run_without_transformers(
        "from gptqmodel_torch.tokenization import util\n"
        "assert callable(util._tokenizer_file)"
    )
    assert result.returncode == 0, result.stderr


def test_fast_tokenizer_file_uses_compatible_version():
    assert serialized._fast_tokenizer_file([
        "tokenizer.json",
        "tokenizer.5.25.json",
        "tokenizer.5.27.json",
        "not-a-tokenizer.json",
    ]) == "tokenizer.5.25.json"


def test_fast_tokenizer_file_defaults_to_full_graph():
    assert serialized._fast_tokenizer_file(["tokenizer.5.27.json"]) == "tokenizer.json"


def test_serialized_tokenizer_resolution_imports_without_transformers():
    result = _run_without_transformers(
        "from gptqmodel_torch.tokenization import serialized\n"
        "assert serialized._fast_tokenizer_file(['tokenizer.5.25.json']) == 'tokenizer.5.25.json'"
    )
    assert result.returncode == 0, result.stderr
