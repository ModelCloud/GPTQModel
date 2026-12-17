# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned legacy tokenizers for Speech2Text and TAPAS."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)


TAPAS_VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "[EMPTY]",
    "hello",
    "world",
    "how",
    "many",
    "rows",
    "1",
    "2",
    "3",
    "a",
    "b",
    "what",
    "is",
    "name",
    "value",
]


def _write_sentencepiece(path: Path) -> None:
    proto = ModelProto()
    proto.trainer_spec.unk_id = 0
    proto.trainer_spec.bos_id = 1
    proto.trainer_spec.eos_id = 2
    proto.trainer_spec.pad_id = 3
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in (
        ("<unk>", 0.0, UNKNOWN),
        ("<s>", 0.0, CONTROL),
        ("</s>", 0.0, CONTROL),
        ("<pad>", 0.0, CONTROL),
        ("▁hello", -1.0, NORMAL),
        ("▁world", -2.0, NORMAL),
        ("▁hi", -3.0, NORMAL),
    ):
        proto.pieces.add(piece=piece, score=score, type=kind)
    path.write_bytes(proto.SerializeToString())


def _speech2text_checkpoint(path: Path) -> Path:
    path.mkdir()
    _write_sentencepiece(path / "sentencepiece.bpe.model")
    (path / "vocab.json").write_text(
        json.dumps(
            {
                "<unk>": 0,
                "<s>": 1,
                "</s>": 2,
                "<pad>": 3,
                "▁hello": 4,
                "▁world": 5,
                "▁hi": 6,
            }
        ),
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "speech_to_text"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Speech2TextTokenizer"}), encoding="utf-8"
    )
    return path


def _tapas_checkpoint(path: Path) -> Path:
    path.mkdir()
    (path / "vocab.txt").write_text(
        "\n".join(TAPAS_VOCAB) + "\n", encoding="utf-8"
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "tapas"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TapasTokenizer"}), encoding="utf-8"
    )
    return path


def test_legacy_batch16_class_resolution(monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization import _tokenizer_classes
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )
    from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

    expected = {
        "Speech2TextTokenizer": "legacy_speech2text",
        "TapasTokenizer": "legacy_tapas",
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
    assert tokenizer_class_from_name("Speech2TextTokenizer") is legacy_tokenizer_class(
        "Speech2TextTokenizer"
    )
    assert tokenizer_class_from_name("TapasTokenizer") is legacy_tokenizer_class(
        "TapasTokenizer"
    )
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert _tokenizer_by_name("UnportedTokenizer") is None


def test_speech2text_matches_framework(tmp_path):
    from transformers import Speech2TextTokenizer as FrameworkSpeech2TextTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_speech2text import Speech2TextTokenizer

    path = _speech2text_checkpoint(tmp_path / "speech2text")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is Speech2TextTokenizer
    framework = FrameworkSpeech2TextTokenizer.from_pretrained(str(path))

    for text in ("hello world", "hi hello", "unknown words"):
        assert tokenizer.tokenize(text) == framework.tokenize(text)
        assert tokenizer(text) == framework(text)
        ids = tokenizer(text)["input_ids"]
        assert tokenizer.decode(ids) == framework.decode(ids)
    assert tokenizer("hello", "world") == framework("hello", "world")
    assert tokenizer.get_special_tokens_mask([4, 5]) == (
        framework.get_special_tokens_mask([4, 5])
    )
    assert tokenizer.build_inputs_with_special_tokens([4, 5]) == (
        framework.build_inputs_with_special_tokens([4, 5])
    )
    assert tokenizer.build_inputs_with_special_tokens([4], [5]) == (
        framework.build_inputs_with_special_tokens([4], [5])
    )

    saved = tmp_path / "saved_speech2text"
    tokenizer.save_pretrained(saved)
    reloaded = load_hf_tokenizer(
        str(saved), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is Speech2TextTokenizer
    assert reloaded("hello world") == framework("hello world")


def test_speech2text_upper_case_and_lang_codes(tmp_path):
    from transformers import Speech2TextTokenizer as FrameworkSpeech2TextTokenizer

    from gptqmodel_torch.tokenization.legacy_speech2text import Speech2TextTokenizer

    path = _speech2text_checkpoint(tmp_path / "speech2text")
    kwargs = {
        "vocab_file": str(path / "vocab.json"),
        "spm_file": str(path / "sentencepiece.bpe.model"),
        "do_upper_case": True,
    }
    tokenizer = Speech2TextTokenizer(**kwargs)
    framework = FrameworkSpeech2TextTokenizer(**kwargs)
    ids = tokenizer("hello world")["input_ids"]
    assert tokenizer.decode(ids) == framework.decode(ids)

    lang_kwargs = dict(kwargs, lang_codes="mustc", tgt_lang="de")
    tokenizer = Speech2TextTokenizer(**lang_kwargs)
    framework = FrameworkSpeech2TextTokenizer(**lang_kwargs)
    assert tokenizer("hello world") == framework("hello world")
    assert tokenizer.prefix_tokens == framework.prefix_tokens


def test_tapas_matches_framework(tmp_path):
    pd = pytest.importorskip("pandas")
    from transformers import TapasTokenizer as FrameworkTapasTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_tapas import TapasTokenizer

    path = _tapas_checkpoint(tmp_path / "tapas")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is TapasTokenizer
    framework = FrameworkTapasTokenizer.from_pretrained(str(path))

    table = pd.DataFrame({"name": ["a", "b"], "value": ["1", "2"]})
    cases = [
        {"table": table, "queries": "how many rows"},
        {
            "table": table,
            "queries": "how many rows",
            "max_length": 8,
            "truncation": True,
        },
        {
            "table": table,
            "queries": ["hello", "world"],
            "padding": True,
            "truncation": True,
            "max_length": 12,
        },
        {
            "table": table,
            "queries": "what is name",
            "answer_coordinates": [(0, 0)],
            "answer_text": ["a"],
        },
    ]
    for kwargs in cases:
        expected = framework(**kwargs)
        actual = tokenizer(**kwargs)
        assert set(actual.keys()) == set(expected.keys())
        for key in expected:
            if isinstance(expected[key], np.ndarray):
                assert np.array_equal(actual[key], expected[key]), key
            elif key in {"numeric_values", "numeric_values_scale"}:
                assert np.allclose(
                    actual[key], expected[key], equal_nan=True
                ), key
            else:
                assert actual[key] == expected[key], key

    assert tokenizer.tokenize("hello world") == framework.tokenize("hello world")
    assert tokenizer.convert_tokens_to_string(["hello", "##s"]) == (
        framework.convert_tokens_to_string(["hello", "##s"])
    )
    assert tokenizer.build_inputs_with_special_tokens([6], [7]) == (
        framework.build_inputs_with_special_tokens([6], [7])
    )
    assert tokenizer.get_special_tokens_mask([6, 7]) == (
        framework.get_special_tokens_mask([6, 7])
    )

    saved = tmp_path / "saved_tapas"
    tokenizer.save_pretrained(saved)
    reloaded = load_hf_tokenizer(
        str(saved), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is TapasTokenizer
    assert reloaded(table=table, queries="hello world") == framework(
        table=table, queries="hello world"
    )


def test_legacy_batch16_loads_without_transformers(tmp_path):
    pytest.importorskip("pandas")
    speech = _speech2text_checkpoint(tmp_path / "speech2text")
    tapas = _tapas_checkpoint(tmp_path / "tapas")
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

import pandas as pd

from gptqmodel_torch.tokenization import (
    legacy_speech2text,
    legacy_tapas,
)
from gptqmodel_torch.tokenization._tokenizer_classes import (
    tokenizer_class_from_name,
)
from gptqmodel_torch.tokenization.legacy import load_legacy_tokenizer

assert tokenizer_class_from_name("Speech2TextTokenizer") is legacy_speech2text.Speech2TextTokenizer
assert tokenizer_class_from_name("TapasTokenizer") is legacy_tapas.TapasTokenizer

speech = load_legacy_tokenizer(
    sys.argv[1], model_config=SimpleNamespace(model_type="speech_to_text")
)
assert type(speech) is legacy_speech2text.Speech2TextTokenizer
assert speech("hello world")["input_ids"] == [4, 5, 2]

tapas = load_legacy_tokenizer(
    sys.argv[2], model_config=SimpleNamespace(model_type="tapas")
)
assert type(tapas) is legacy_tapas.TapasTokenizer
table = pd.DataFrame({"name": ["a", "b"], "value": ["1", "2"]})
assert tapas(table=table, queries="how many rows")["input_ids"]
assert "transformers" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(speech), str(tapas)],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
