# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)


def _sentencepiece(path: Path) -> None:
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
        ("<s>", 0.0, CONTROL),
        ("<sep>", 0.0, CONTROL),
        ("<cls>", 0.0, CONTROL),
        ("<mask>", 0.0, CONTROL),
        ("<eop>", 0.0, CONTROL),
        ("<eod>", 0.0, CONTROL),
        ("▁hello", -1.0, NORMAL),
        ("▁world", -2.0, NORMAL),
        ("▁12", -3.0, NORMAL),
        (",", -4.0, NORMAL),
    ):
        proto.pieces.add(piece=piece, score=score, type=kind)
    path.write_bytes(proto.SerializeToString())


def _funnel_checkpoint(path: Path) -> Path:
    path.mkdir()
    (path / "vocab.txt").write_text(
        "<pad>\n<unk>\n<cls>\n<sep>\n<mask>\n<s>\n</s>\nhello\nworld\n##s\n",
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "funnel"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "FunnelTokenizer"}), encoding="utf-8"
    )
    return path


def _cpm_checkpoint(path: Path) -> Path:
    path.mkdir()
    _sentencepiece(path / "spiece.model")
    (path / "config.json").write_text(
        json.dumps({"model_type": "cpm"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "CpmTokenizer"}), encoding="utf-8"
    )
    return path


def _flaubert_checkpoint(path: Path) -> Path:
    path.mkdir()
    vocab = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "<pad>": 3,
        **{f"<special{i}>": i + 4 for i in range(10)},
        "h": 14,
        "e": 15,
        "l": 16,
        "o": 17,
        "o</w>": 18,
        "he": 19,
        "hel": 20,
        "hell": 21,
        "hello</w>": 22,
    }
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text(
        "h e\nhe l\nhel l\nhell o</w>\n", encoding="utf-8"
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "flaubert"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "FlaubertTokenizer"}), encoding="utf-8"
    )
    return path


def _layoutlmv2_checkpoint(path: Path) -> Path:
    path.mkdir()
    (path / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n##s\n",
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "layoutlmv2"}), encoding="utf-8"
      )
    (path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "LayoutLMv2Tokenizer"}', encoding="utf-8"
      )
    return path


def _layoutlmv3_checkpoint(path: Path) -> Path:
    path.mkdir()
    vocab = {
        "<s>": 0,
        "<pad>": 1,
        "</s>": 2,
        "<unk>": 3,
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
        "wo": 18,
        "wor": 19,
        "worl": 20,
        "world": 21,
    }
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text(
        "#version: 0.2\nĠ h\nĠh e\nĠhe l\nĠhel l\nĠhell o\nw o\nwo r\nwor l\nworl d\n",
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        '{"model_type": "layoutlmv3"}', encoding="utf-8"
      )
    (path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "LayoutLMv3Tokenizer"}', encoding="utf-8"
      )
    return path


def test_legacy_batch8_class_resolution(monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization import _tokenizer_classes
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )
    from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

    expected = {
        "CpmTokenizer": "legacy_cpm",
        "FlaubertTokenizer": "legacy_flaubert",
        "FunnelTokenizer": "legacy_funnel",
        "LayoutLMv2Tokenizer": "legacy_layoutlmv2",
        "LayoutLMv3Tokenizer": "legacy_layoutlmv3",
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
    assert tokenizer_class_from_name("FunnelTokenizer") is legacy_tokenizer_class(
        "FunnelTokenizer"
    )
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert _tokenizer_by_name("UnportedTokenizer") is None


def test_funnel_matches_framework(tmp_path):
    from transformers import FunnelTokenizer as FrameworkFunnelTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_funnel import FunnelTokenizer

    path = _funnel_checkpoint(tmp_path / "funnel")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is FunnelTokenizer
    framework = FrameworkFunnelTokenizer.from_pretrained(str(path))

    for text in ("hello worlds", "hello"):
        assert tokenizer.tokenize(text) == framework.tokenize(text)
        assert tokenizer(text) == framework(text)
    assert tokenizer("hello", "world") == framework("hello", "world")
    ids = tokenizer("hello worlds")["input_ids"]
    assert tokenizer.decode(ids) == framework.decode(ids)

    serialized = tmp_path / "serialized_funnel"
    serialized.mkdir()
    framework.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        '{"model_type": "funnel"}', encoding="utf-8"
      )
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is FunnelTokenizer
    assert reloaded("hello worlds") == framework("hello worlds")


def test_cpm_matches_framework_with_rjieba(tmp_path, monkeypatch):
    from transformers import CpmTokenizer as FrameworkCpmTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization import legacy_cpm

    fake_rjieba = types.ModuleType("rjieba")
    fake_rjieba.cut = lambda text, HMM=True: text.split()
    monkeypatch.setitem(sys.modules, "rjieba", fake_rjieba)

    path = _cpm_checkpoint(tmp_path / "cpm")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is legacy_cpm.CpmTokenizer
    framework = FrameworkCpmTokenizer.from_pretrained(str(path))

    for text in ("hello world", "hello world,", "12,"):
        assert tokenizer.tokenize(text) == framework.tokenize(text)
        assert tokenizer(text) == framework(text)
    assert tokenizer("hello", "world") == framework("hello", "world")
    assert tokenizer.decode([3, 4]) == framework.decode([3, 4])

    saved = tmp_path / "saved"
    saved.mkdir()
    assert tokenizer.save_vocabulary(str(saved)) == framework.save_vocabulary(
        str(saved)
    )


def test_cpm_requires_rjieba(tmp_path, monkeypatch):
    from gptqmodel_torch.tokenization import legacy_cpm

    path = _cpm_checkpoint(tmp_path / "cpm")
    monkeypatch.setitem(sys.modules, "rjieba", None)
    with pytest.raises(ImportError, match="install rjieba"):
        legacy_cpm.CpmTokenizer.from_pretrained(str(path))


def _fake_sacremoses(monkeypatch):
    fake = types.ModuleType("sacremoses")

    class MosesPunctNormalizer:
        def __init__(self, lang=None, **kwargs):
            self.lang = lang

        def normalize(self, text):
            return text

    class MosesTokenizer:
        def __init__(self, lang=None, **kwargs):
            self.lang = lang

        def tokenize(self, text, return_str=False, escape=False):
            return text.split()

    fake.MosesPunctNormalizer = MosesPunctNormalizer
    fake.MosesTokenizer = MosesTokenizer
    monkeypatch.setitem(sys.modules, "sacremoses", fake)
    return fake


def test_flaubert_helpers_match_framework():
    from transformers.models.flaubert.tokenization_flaubert import (
        remove_non_printing_char as framework_remove,
    )
    from transformers.models.flaubert.tokenization_flaubert import (
        replace_unicode_punct as framework_replace,
    )

    from gptqmodel_torch.tokenization import legacy_flaubert

    text = "。  ，、”：“∶：？《》）！ （；１」「０３２５６９７８４． ～’…━〈〉【】％\x00"
    assert legacy_flaubert.replace_unicode_punct(text) == framework_replace(text)
    assert legacy_flaubert.remove_non_printing_char(text) == framework_remove(text)
    assert legacy_flaubert.convert_to_unicode(b"abc") == "abc"


def test_flaubert_matches_framework(tmp_path, monkeypatch):
    from transformers import FlaubertTokenizer as FrameworkFlaubertTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_flaubert import FlaubertTokenizer

    _fake_sacremoses(monkeypatch)
    path = _flaubert_checkpoint(tmp_path / "flaubert")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is FlaubertTokenizer
    framework = FrameworkFlaubertTokenizer.from_pretrained(str(path))

    for text in ("hello", "hello world"):
        assert tokenizer.tokenize(text) == framework.tokenize(text)
        assert tokenizer(text) == framework(text)
    assert tokenizer("hello", "hello") == framework("hello", "hello")
    assert tokenizer.get_special_tokens_mask([1, 2], [3]) == (
        framework.get_special_tokens_mask([1, 2], [3])
    )
    ids = tokenizer("hello")["input_ids"]
    assert tokenizer.decode(ids) == framework.decode(ids)

    saved = tmp_path / "saved_flaubert"
    saved.mkdir()
    assert tokenizer.save_vocabulary(str(saved)) == framework.save_vocabulary(
        str(saved)
    )


def test_flaubert_requires_sacremoses(tmp_path, monkeypatch):
    from gptqmodel_torch.tokenization.legacy_flaubert import FlaubertTokenizer

    path = _flaubert_checkpoint(tmp_path / "flaubert")
    monkeypatch.setitem(sys.modules, "sacremoses", None)
    with pytest.raises(ImportError, match="sacremoses"):
        FlaubertTokenizer.from_pretrained(str(path))


def test_layoutlmv2_matches_framework(tmp_path):
    from transformers import LayoutLMv2Tokenizer as FrameworkLayoutLMv2Tokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_layoutlmv2 import LayoutLMv2Tokenizer

    path = _layoutlmv2_checkpoint(tmp_path / "layoutlmv2")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is LayoutLMv2Tokenizer
    framework = FrameworkLayoutLMv2Tokenizer.from_pretrained(str(path))

    words = ["hello", "worlds"]
    boxes = [[0, 0, 10, 10], [10, 10, 20, 20]]
    labels = [1, 2]
    assert tokenizer.tokenize("hello worlds") == framework.tokenize("hello worlds")
    assert tokenizer(
        words, boxes=boxes, word_labels=labels
    ) == framework(words, boxes=boxes, word_labels=labels)
    assert tokenizer(
        "hello", text_pair=["worlds"], boxes=[[0, 0, 10, 10]]
    ) == framework("hello", text_pair=["worlds"], boxes=[[0, 0, 10, 10]])
    assert tokenizer(
        [words], boxes=[boxes], word_labels=[labels]
    ) == framework([words], boxes=[boxes], word_labels=[labels])

    serialized = tmp_path / "serialized_v2"
    serialized.mkdir()
    framework.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        '{"model_type": "layoutlmv2"}', encoding="utf-8"
    )
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is LayoutLMv2Tokenizer
    assert reloaded(words, boxes=boxes, word_labels=labels) == framework(
        words, boxes=boxes, word_labels=labels
    )


def test_layoutlmv3_matches_framework(tmp_path):
    from transformers import LayoutLMv3Tokenizer as FrameworkLayoutLMv3Tokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_layoutlmv3 import LayoutLMv3Tokenizer

    path = _layoutlmv3_checkpoint(tmp_path / "layoutlmv3")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is LayoutLMv3Tokenizer
    framework = FrameworkLayoutLMv3Tokenizer.from_pretrained(str(path))

    words = ["hello", "world"]
    boxes = [[0, 0, 10, 10], [10, 10, 20, 20]]
    labels = [1, 2]
    assert tokenizer.tokenize(words) == framework.tokenize(words)
    assert tokenizer(
        words, boxes=boxes, word_labels=labels
    ) == framework(words, boxes=boxes, word_labels=labels)
    assert tokenizer(
        "hello", text_pair=["world"], boxes=[[0, 0, 10, 10]]
    ) == framework("hello", text_pair=["world"], boxes=[[0, 0, 10, 10]])
    assert tokenizer(
        [words], boxes=[boxes], word_labels=[labels]
    ) == framework([words], boxes=[boxes], word_labels=[labels])

    serialized = tmp_path / "serialized_v3"
    serialized.mkdir()
    framework.save_pretrained(serialized)
    (serialized / "config.json").write_text(
        '{"model_type": "layoutlmv3"}', encoding="utf-8"
    )
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is LayoutLMv3Tokenizer
    assert reloaded(words, boxes=boxes, word_labels=labels) == framework(
        words, boxes=boxes, word_labels=[1, 2]
    )


def test_legacy_batch8_loads_without_transformers(tmp_path):
    funnel = _funnel_checkpoint(tmp_path / "funnel")
    v2 = _layoutlmv2_checkpoint(tmp_path / "v2")
    v3 = _layoutlmv3_checkpoint(tmp_path / "v3")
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

from gptqmodel_torch.tokenization import legacy_cpm, legacy_flaubert
from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name
from gptqmodel_torch.tokenization import legacy_funnel
from gptqmodel_torch.tokenization.legacy import load_legacy_tokenizer
from gptqmodel_torch.tokenization.legacy_layoutlmv2 import LayoutLMv2Tokenizer
from gptqmodel_torch.tokenization.legacy_layoutlmv3 import LayoutLMv3Tokenizer

assert tokenizer_class_from_name("CpmTokenizer") is legacy_cpm.CpmTokenizer
assert tokenizer_class_from_name("FlaubertTokenizer") is legacy_flaubert.FlaubertTokenizer
assert tokenizer_class_from_name("FunnelTokenizer") is legacy_funnel.FunnelTokenizer
assert tokenizer_class_from_name("LayoutLMv2Tokenizer") is LayoutLMv2Tokenizer
assert tokenizer_class_from_name("LayoutLMv3Tokenizer") is LayoutLMv3Tokenizer

funnel = load_legacy_tokenizer(
    sys.argv[1], model_config=SimpleNamespace(model_type="funnel")
)
assert type(funnel) is legacy_funnel.FunnelTokenizer
assert funnel("hello worlds")["input_ids"] == [2, 7, 8, 9, 3]

v2 = load_legacy_tokenizer(
    sys.argv[2], model_config=SimpleNamespace(model_type="layoutlmv2")
)
assert type(v2) is LayoutLMv2Tokenizer
assert v2(["hello", "world"], boxes=[[0, 0, 1, 1], [1, 1, 2, 2]])["input_ids"] == [2, 5, 6, 3]

v3 = load_legacy_tokenizer(
    sys.argv[3], model_config=SimpleNamespace(model_type="layoutlmv3")
)
assert type(v3) is LayoutLMv3Tokenizer
assert v3(["hello", "world"], boxes=[[0, 0, 1, 1], [1, 1, 2, 2]])["input_ids"]
assert "transformers" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(funnel), str(v2), str(v3)],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
