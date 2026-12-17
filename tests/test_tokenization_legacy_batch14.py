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


def _luke_checkpoint(path: Path) -> Path:
    path.mkdir()
    vocab = {
        "<s>": 0,
        "</s>": 1,
        "<unk>": 2,
        "<pad>": 3,
        "<mask>": 4,
        "Ġ": 5,
        "h": 6,
        "e": 7,
        "l": 8,
        "o": 9,
        "w": 10,
        "r": 11,
        "d": 12,
        "Ġh": 13,
        "Ġhe": 14,
        "Ġhel": 15,
        "Ġhell": 16,
        "Ġhello": 17,
        "Ġw": 18,
        "Ġwo": 19,
        "Ġwor": 20,
        "Ġworl": 21,
        "Ġworld": 22,
        "hello": 23,
        "world": 24,
    }
    merges = [
        "Ġ h",
        "Ġh e",
        "Ġhe l",
        "Ġhel l",
        "Ġhell o",
        "Ġ w",
        "Ġw o",
        "Ġwo r",
        "Ġwor l",
        "Ġworl d",
    ]
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text(
        "#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8"
    )
    (path / "entity_vocab.json").write_text(
        json.dumps(
            {
                "[UNK]": 0,
                "[PAD]": 1,
                "[MASK]": 2,
                "[MASK2]": 3,
                "Q1": 4,
                "Q2": 5,
            }
        ),
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "luke"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "LukeTokenizer"}), encoding="utf-8"
    )
    return path


def _mluke_checkpoint(path: Path) -> Path:
    path.mkdir()
    proto = ModelProto()
    proto.trainer_spec.unk_id = 0
    proto.trainer_spec.pad_id = 1
    proto.trainer_spec.bos_id = 2
    proto.trainer_spec.eos_id = 3
    proto.trainer_spec.unk_piece = "<unk>"
    proto.trainer_spec.pad_piece = "<pad>"
    proto.trainer_spec.bos_piece = "<s>"
    proto.trainer_spec.eos_piece = "</s>"
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in (
        ("<unk>", 0.0, UNKNOWN),
        ("<pad>", 0.0, CONTROL),
        ("<s>", 0.0, CONTROL),
        ("</s>", 0.0, CONTROL),
        ("<mask>", 0.0, CONTROL),
        ("▁", -1.0, NORMAL),
        ("▁hello", -2.0, NORMAL),
        ("▁world", -3.0, NORMAL),
        ("h", -4.0, NORMAL),
        ("e", -5.0, NORMAL),
        ("l", -6.0, NORMAL),
        ("o", -7.0, NORMAL),
    ):
        proto.pieces.add(piece=piece, score=score, type=kind)
    (path / "sentencepiece.bpe.model").write_bytes(proto.SerializeToString())
    (path / "entity_vocab.json").write_text(
        json.dumps(
            {
                "[UNK]": 0,
                "[PAD]": 1,
                "[MASK]": 2,
                "[MASK2]": 3,
                "Q1": 4,
                "Q2": 5,
            }
        ),
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "mluke"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "MLukeTokenizer"}), encoding="utf-8"
    )
    return path


def _mgp_checkpoint(path: Path) -> Path:
    path.mkdir()
    vocab = {"[GO]": 0, "[s]": 1, "a": 2, "b": 3, "c": 4}
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "config.json").write_text(
        json.dumps({"model_type": "mgp-str"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "MgpstrTokenizer"}), encoding="utf-8"
    )
    return path


def test_legacy_batch14_class_resolution(monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization import _tokenizer_classes
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )
    from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

    expected = {
        "LukeTokenizer": "legacy_luke",
        "MLukeTokenizer": "legacy_mluke",
        "MgpstrTokenizer": "legacy_mgp_str",
    }
    for name, module in expected.items():
        tokenizer_class = legacy_tokenizer_class(name)
        assert tokenizer_class is not None
        assert tokenizer_class.__module__ == (
            f"gptqmodel_torch.tokenization.{module}"
        )
        assert package_tokenizer_class_from_name(name) is tokenizer_class
        assert _tokenizer_by_name(name) is tokenizer_class
        assert tokenizer_class_from_name(name) is tokenizer_class
        assert tokenizer_class_from_name(name + "Fast") is tokenizer_class

    monkeypatch.setattr(
        _tokenizer_classes,
        "_framework_tokenizer_class",
        lambda name: pytest.fail(f"framework lookup used for {name}"),
    )
    assert tokenizer_class_from_name("LukeTokenizer") is legacy_tokenizer_class(
        "LukeTokenizer"
    )
    # FNetTokenizer stays framework-owned (used as an unported fixture).
    assert package_tokenizer_class_from_name("FNetTokenizer") is None
    assert _tokenizer_by_name("FNetTokenizer") is None


def test_luke_matches_framework(tmp_path):
    from transformers import LukeTokenizer as FrameworkLukeTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_luke import LukeTokenizer

    path = _luke_checkpoint(tmp_path / "luke")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is LukeTokenizer
    framework = FrameworkLukeTokenizer.from_pretrained(str(path))

    for text in ("hello world", "Hello world", "hello"):
        assert tokenizer.tokenize(text) == framework.tokenize(text)
        assert tokenizer(text) == framework(text)
    assert tokenizer("hello", "world") == framework("hello", "world")
    assert tokenizer(["hello world", "hello"], padding=True) == framework(
        ["hello world", "hello"], padding=True
    )
    entity_kwargs = {
        "entity_spans": [(0, 5)],
        "entities": ["Q1"],
    }
    assert tokenizer("hello world", **entity_kwargs) == framework(
        "hello world", **entity_kwargs
    )
    batch_entity_kwargs = {
        "padding": True,
        "entity_spans": [[(0, 5)], [(0, 5)]],
        "entities": [["Q1"], ["Q1"]],
    }
    assert tokenizer(["hello world", "hello"], **batch_entity_kwargs) == framework(
        ["hello world", "hello"], **batch_entity_kwargs
    )
    ids = tokenizer("hello world")["input_ids"]
    assert ids == [0, 6, 7, 8, 8, 9, 22, 1]
    assert tokenizer.decode(ids) == framework.decode(ids)

    serialized = tmp_path / "serialized_luke"
    serialized.mkdir()
    framework.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        json.dumps({"model_type": "luke"}), encoding="utf-8"
    )

    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is LukeTokenizer
    assert reloaded("hello world", **entity_kwargs) == framework(
        "hello world", **entity_kwargs
    )


def test_mluke_matches_framework(tmp_path):
    from transformers import MLukeTokenizer as FrameworkMLukeTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_mluke import MLukeTokenizer

    path = _mluke_checkpoint(tmp_path / "mluke")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is MLukeTokenizer
    framework = FrameworkMLukeTokenizer.from_pretrained(str(path))

    for text in ("hello world", "Hello world", "hello"):
        assert tokenizer.tokenize(text) == framework.tokenize(text)
        assert tokenizer(text) == framework(text)
    assert tokenizer("hello", "world") == framework("hello", "world")
    entity_kwargs = {
        "entity_spans": [(0, 5)],
        "entities": ["Q1"],
    }
    assert tokenizer("hello world", **entity_kwargs) == framework(
        "hello world", **entity_kwargs
    )
    batch_entity_kwargs = {
        "padding": True,
        "entity_spans": [[(0, 5)], [(0, 5)]],
        "entities": [["Q1"], ["Q1"]],
    }
    assert tokenizer(["hello world", "hello"], **batch_entity_kwargs) == framework(
        ["hello world", "hello"], **batch_entity_kwargs
    )
    ids = tokenizer("hello world")["input_ids"]
    assert ids == [2, 6, 7, 3]
    assert tokenizer.decode(ids) == framework.decode(ids)

    serialized = tmp_path / "serialized_mluke"
    serialized.mkdir()
    framework.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        json.dumps({"model_type": "mluke"}), encoding="utf-8"
    )

    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is MLukeTokenizer
    assert reloaded("hello world", **entity_kwargs) == framework(
        "hello world", **entity_kwargs
    )


def test_mgpstr_matches_framework(tmp_path):
    from transformers import MgpstrTokenizer as FrameworkMgpstrTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_mgp_str import MgpstrTokenizer

    path = _mgp_checkpoint(tmp_path / "mgp")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is MgpstrTokenizer
    framework = FrameworkMgpstrTokenizer.from_pretrained(str(path))

    for text in ("abc", "cab", "a"):
        assert tokenizer.tokenize(text) == framework.tokenize(text)
        assert tokenizer(text) == framework(text)
    assert tokenizer("abc", "cab") == framework("abc", "cab")
    assert tokenizer.get_vocab() == framework.get_vocab()
    ids = tokenizer("abc")["input_ids"]
    assert ids == [2, 3, 4]
    assert tokenizer.decode(ids) == framework.decode(ids)

    saved = tmp_path / "saved_mgp"
    saved.mkdir()
    assert tokenizer.save_vocabulary(str(saved)) == framework.save_vocabulary(
        str(saved)
    )

    serialized = tmp_path / "serialized_mgp"
    serialized.mkdir()
    framework.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        json.dumps({"model_type": "mgp-str"}), encoding="utf-8"
    )
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is MgpstrTokenizer
    assert reloaded("abc") == framework("abc")


def test_legacy_batch14_loads_without_transformers(tmp_path):
    luke = _luke_checkpoint(tmp_path / "luke")
    mluke = _mluke_checkpoint(tmp_path / "mluke")
    mgp = _mgp_checkpoint(tmp_path / "mgp")
    script = """
import importlib.abc
import sys
from types import SimpleNamespace

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

from gptqmodel_torch.tokenization import legacy_luke, legacy_mluke, legacy_mgp_str
from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name
from gptqmodel_torch.tokenization.legacy import load_legacy_tokenizer

assert tokenizer_class_from_name("LukeTokenizer") is legacy_luke.LukeTokenizer
assert tokenizer_class_from_name("MLukeTokenizer") is legacy_mluke.MLukeTokenizer
assert tokenizer_class_from_name("MgpstrTokenizer") is legacy_mgp_str.MgpstrTokenizer

luke = load_legacy_tokenizer(
    sys.argv[1], model_config=SimpleNamespace(model_type="luke")
)
assert type(luke) is legacy_luke.LukeTokenizer
assert luke("hello world")["input_ids"] == [0, 6, 7, 8, 8, 9, 22, 1]

mluke = load_legacy_tokenizer(
    sys.argv[2], model_config=SimpleNamespace(model_type="mluke")
)
assert type(mluke) is legacy_mluke.MLukeTokenizer
assert mluke("hello world")["input_ids"] == [2, 6, 7, 3]

mgp = load_legacy_tokenizer(
    sys.argv[3], model_config=SimpleNamespace(model_type="mgp-str")
)
assert type(mgp) is legacy_mgp_str.MgpstrTokenizer
assert mgp("abc")["input_ids"] == [2, 3, 4]
assert "transformers" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(luke), str(mluke), str(mgp)],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
