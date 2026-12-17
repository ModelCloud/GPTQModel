# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CodeLlama tokenizer is package-owned and loads without Transformers."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)


_PIECES = (
    ("<unk>", 0.0, UNKNOWN),
    ("<s>", 0.0, CONTROL),
    ("</s>", 0.0, CONTROL),
    ("▁<PRE>", -1.0, NORMAL),
    ("▁<MID>", -1.0, NORMAL),
    ("▁<SUF>", -1.0, NORMAL),
    ("▁<EOT>", -1.0, NORMAL),
    ("▁hello", -2.0, NORMAL),
    ("▁world", -3.0, NORMAL),
    ("▁hello▁world", -4.0, NORMAL),
    ("▁!", -5.0, NORMAL),
)


def _write_codellama_model(path: Path) -> None:
    proto = ModelProto()
    proto.trainer_spec.model_type = 1
    proto.trainer_spec.unk_id = 0
    proto.trainer_spec.bos_id = 1
    proto.trainer_spec.eos_id = 2
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in _PIECES:
        proto.pieces.add(piece=piece, score=score, type=kind)
    path.write_bytes(proto.SerializeToString())


def _write_codellama_checkpoint(path: Path, *, declared: str | None = "CodeLlamaTokenizer") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _write_codellama_model(path / "tokenizer.model")
    (path / "config.json").write_text(
        json.dumps({"model_type": "code_llama"}), encoding="utf-8"
    )
    if declared is not None:
        (path / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": declared,
                    "bos_token": "<s>",
                    "eos_token": "</s>",
                    "unk_token": "<unk>",
                    "prefix_token": "▁<PRE>",
                    "middle_token": "▁<MID>",
                    "suffix_token": "▁<SUF>",
                    "eot_token": "▁<EOT>",
                    "fill_token": "<FILL_ME>",
                }
            ),
            encoding="utf-8",
        )
    return path


def test_code_llama_tokenizer_class_resolution():
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )
    from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class
    from gptqmodel_torch.tokenization.legacy_code_llama import CodeLlamaTokenizer

    for name in ("CodeLlamaTokenizer", "CodeLlamaTokenizerFast"):
        assert legacy_tokenizer_class(name) is CodeLlamaTokenizer
        assert package_tokenizer_class_from_name(name) is CodeLlamaTokenizer
        assert tokenizer_class_from_name(name) is CodeLlamaTokenizer
        assert _tokenizer_by_name(name) is CodeLlamaTokenizer


def test_code_llama_tokenizer_matches_framework(tmp_path):
    from transformers import CodeLlamaTokenizer as FrameworkCodeLlamaTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_code_llama import CodeLlamaTokenizer

    path = _write_codellama_checkpoint(tmp_path / "code_llama")
    package_tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(package_tokenizer) is CodeLlamaTokenizer

    framework_tokenizer = FrameworkCodeLlamaTokenizer.from_pretrained(str(path))
    for text in ("hello world!", "  hello   world  ", "hello"):
        assert package_tokenizer.tokenize(text) == framework_tokenizer.tokenize(text)
        assert package_tokenizer(text) == framework_tokenizer(text)
        assert package_tokenizer.decode(package_tokenizer(text)["input_ids"]) == (
            framework_tokenizer.decode(framework_tokenizer(text)["input_ids"])
        )
    assert package_tokenizer.all_special_tokens == framework_tokenizer.all_special_tokens

    for text, suffix in (
        ("hello", "world"),
        ("hello", ""),
        ("hello<FILL_ME>world", None),
        ("hello", None),
    ):
        assert package_tokenizer.tokenize(text, suffix=suffix) == (
            framework_tokenizer.tokenize(text, suffix=suffix)
        )
        assert package_tokenizer(text, suffix=suffix) == framework_tokenizer(
            text, suffix=suffix
        )
        assert package_tokenizer(text, suffix=suffix, suffix_first=True) == (
            framework_tokenizer(text, suffix=suffix, suffix_first=True)
        )

    serialized = tmp_path / "serialized"
    serialized.mkdir()
    framework_tokenizer.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        json.dumps({"model_type": "code_llama"}), encoding="utf-8"
    )
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is CodeLlamaTokenizer
    assert reloaded("hello world!") == framework_tokenizer("hello world!")


@pytest.mark.parametrize("declared", [None, "CodeLlamaTokenizerFast"])
def test_code_llama_loads_without_declared_slow_class(tmp_path, declared):
    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_code_llama import CodeLlamaTokenizer

    path = _write_codellama_checkpoint(tmp_path / "code_llama", declared=declared)
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is CodeLlamaTokenizer
    assert tokenizer("hello world!")["input_ids"]


def test_code_llama_tokenizer_loads_without_transformers(tmp_path):
    from transformers import CodeLlamaTokenizer as FrameworkCodeLlamaTokenizer

    path = _write_codellama_checkpoint(tmp_path / "code_llama")
    framework = FrameworkCodeLlamaTokenizer.from_pretrained(str(path))
    expected_ids = framework("hello world!")["input_ids"]
    expected_tokens = framework.tokenize("hello world!")
    script = """
import importlib.abc
import json
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization._tokenizer_classes import (
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)
from gptqmodel_torch.tokenization.legacy_code_llama import CodeLlamaTokenizer

for name in ("CodeLlamaTokenizer", "CodeLlamaTokenizerFast"):
    assert package_tokenizer_class_from_name(name) is CodeLlamaTokenizer
    assert tokenizer_class_from_name(name) is CodeLlamaTokenizer

tokenizer = load_hf_tokenizer(
    sys.argv[1], local_files_only=True, return_tokenicer=True
).tokenizer
assert type(tokenizer) is CodeLlamaTokenizer
assert tokenizer("hello world!")["input_ids"] == json.loads(sys.argv[2])
assert tokenizer.tokenize("hello world!") == json.loads(sys.argv[3])
assert not any(
    name == "transformers" or name.startswith("transformers.")
    for name in sys.modules
)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(path),
            json.dumps(expected_ids),
            json.dumps(expected_tokens),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
