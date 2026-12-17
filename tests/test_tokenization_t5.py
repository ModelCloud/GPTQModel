# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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


def _write_t5_model(path: Path) -> None:
    proto = ModelProto()
    proto.trainer_spec.unk_id = 2
    proto.trainer_spec.pad_id = 0
    proto.trainer_spec.eos_id = 1
    proto.trainer_spec.unk_piece = "<unk>"
    proto.trainer_spec.pad_piece = "<pad>"
    proto.trainer_spec.eos_piece = "</s>"
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in (
        ("<pad>", 0.0, CONTROL),
        ("</s>", 0.0, CONTROL),
        ("<unk>", 0.0, UNKNOWN),
        ("▁", -2.0, NORMAL),
        ("▁hello", -1.0, NORMAL),
        ("▁world", -2.0, NORMAL),
        ("▁!", -3.0, NORMAL),
        ("h", -4.0, NORMAL),
        ("e", -5.0, NORMAL),
        ("l", -6.0, NORMAL),
        ("o", -7.0, NORMAL),
    ):
        proto.pieces.add(piece=piece, score=score, type=kind)
    path.write_bytes(proto.SerializeToString())


def _write_t5_checkpoint(path: Path, *, model_type: str = "t5") -> Path:
    path.mkdir(parents=True)
    _write_t5_model(path / "spiece.model")
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "T5Tokenizer"}), encoding="utf-8"
    )
    return path


def test_t5_tokenizer_class_resolution():
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )
    from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer

    assert tokenizer_class_from_name("T5Tokenizer") is T5Tokenizer
    assert tokenizer_class_from_name("T5TokenizerFast") is T5Tokenizer
    assert package_tokenizer_class_from_name("T5Tokenizer") is T5Tokenizer
    assert _tokenizer_by_name("T5Tokenizer") is T5Tokenizer


def test_t5_tokenizer_matches_framework(tmp_path):
    from transformers import T5Tokenizer as FrameworkT5Tokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer

    path = _write_t5_checkpoint(tmp_path / "t5")
    package_tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(package_tokenizer) is T5Tokenizer

    framework_tokenizer = FrameworkT5Tokenizer.from_pretrained(str(path))
    for text in ("hello world!", "  hello   world  ", "hello<extra_id_0>world"):
        assert package_tokenizer.tokenize(text) == framework_tokenizer.tokenize(text)
        assert package_tokenizer(text) == framework_tokenizer(text)
    assert package_tokenizer("hello", "world") == framework_tokenizer(
        "hello", "world"
    )
    ids = package_tokenizer("hello world!")["input_ids"]
    assert package_tokenizer.decode(ids) == framework_tokenizer.decode(ids)
    assert package_tokenizer.convert_tokens_to_ids(
        "<extra_id_0>"
    ) == framework_tokenizer.convert_tokens_to_ids("<extra_id_0>")

    serialized = tmp_path / "serialized"
    serialized.mkdir()
    framework_tokenizer.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        json.dumps({"model_type": "t5"}), encoding="utf-8"
    )
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is T5Tokenizer
    assert reloaded("hello world!") == framework_tokenizer("hello world!")


@pytest.mark.parametrize(
    "model_type",
    ("t5", "mt5", "musicgen", "musicgen_melody", "switch_transformers"),
)
def test_t5_family_model_types_load_package_tokenizer(tmp_path, model_type):
    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer

    path = tmp_path / model_type
    path.mkdir()
    _write_t5_model(path / "spiece.model")
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is T5Tokenizer
    assert tokenizer("hello world!")["input_ids"] == [4, 5, 2, 1]


def test_t5_tokenizer_loads_without_transformers(tmp_path):
    path = _write_t5_checkpoint(tmp_path / "t5")
    script = """
import importlib.abc
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name
from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer

assert tokenizer_class_from_name("T5Tokenizer") is T5Tokenizer
tokenizer = T5Tokenizer.from_pretrained(sys.argv[1])
assert tokenizer("hello world!")["input_ids"] == [4, 5, 2, 1]
assert tokenizer.tokenize("hello world!") == ["▁hello", "▁world", "!"]
assert "transformers" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
