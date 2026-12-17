# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ALBERT, DeBERTa, DeBERTa-v2 and MPNet tokenizers resolve package-owned."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import _tokenizer_classes, legacy
from gptqmodel_torch.tokenization._tokenizer_classes import (
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
    SentencePiece,
)
from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class


REPO = Path(__file__).resolve().parents[1]

_LEGACY_CLASSES = (
    "AlbertTokenizer",
    "DebertaTokenizer",
    "DebertaV2Tokenizer",
    "MPNetTokenizer",
)

_PROVIDERS = (
    ("albert", "AlbertTokenizer", "legacy_albert", "spiece.model"),
    ("deberta", "DebertaTokenizer", "legacy_deberta", "vocab.json"),
    ("deberta-v2", "DebertaV2Tokenizer", "legacy_deberta", "spm.model"),
    ("mpnet", "MPNetTokenizer", "legacy_mpnet", "vocab.txt"),
)

_DEBERTA_VOCAB = {
    "[UNK]": 0,
    "[CLS]": 1,
    "[SEP]": 2,
    "[PAD]": 3,
    "[MASK]": 4,
    "a": 5,
    "b": 6,
    "ab": 7,
    "Ġ": 8,
    "Ġa": 9,
    "Ġb": 10,
    "Ġab": 11,
}
_DEBERTA_MERGES = "#version: 0.2\na b\nĠ a\nĠ b\nĠa b\n"

_ALBERT_PIECES = (
    ("<pad>", 0.0, CONTROL),
    ("<unk>", 0.0, UNKNOWN),
    ("[CLS]", 0.0, CONTROL),
    ("[SEP]", 0.0, CONTROL),
    ("[MASK]", 0.0, NORMAL),
    ("▁hello", -1.0, NORMAL),
    ("▁world", -2.0, NORMAL),
    ("▁!", -3.0, NORMAL),
    ("▁h", -4.0, NORMAL),
)

_DEBERTA_V2_PIECES = (
    ("[PAD]", 0.0, CONTROL),
    ("[UNK]", 0.0, UNKNOWN),
    ("[CLS]", 0.0, CONTROL),
    ("[SEP]", 0.0, CONTROL),
    ("[MASK]", 0.0, NORMAL),
    ("▁hello", -1.0, NORMAL),
    ("▁world", -2.0, NORMAL),
    ("▁!", -3.0, NORMAL),
)

_MPNET_VOCAB = (
    "[PAD]\n"
    "[UNK]\n"
    "[CLS]\n"
    "[SEP]\n"
    "[MASK]\n"
    "hello\n"
    "world\n"
    "<s>\n"
    "</s>\n"
    "<pad>\n"
    "<mask>\n"
)


@pytest.mark.parametrize("name", _LEGACY_CLASSES)
def test_legacy_tokenizer_class_resolution_prefers_package(name, monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name

    expected = legacy_tokenizer_class(name)
    assert expected is not None
    assert expected.__module__.startswith("gptqmodel_torch.tokenization.legacy_")
    assert package_tokenizer_class_from_name(name) is expected
    assert _tokenizer_by_name(name) is expected

    def fail(_name):
        raise AssertionError(f"framework lookup used for package-owned class {name}")

    monkeypatch.setattr(_tokenizer_classes, "_framework_tokenizer_class", fail)
    assert tokenizer_class_from_name(name) is expected


@pytest.mark.parametrize(
    ("model_type", "class_name", "module_name", "asset"),
    _PROVIDERS,
)
def test_legacy_provider_registry_maps_model_types(model_type, class_name, module_name, asset):
    assert legacy._PROVIDERS[model_type] == (module_name, class_name, asset)
    assert legacy._BY_CLASS[class_name] == (module_name, class_name, asset)
    assert module_name in legacy._SERIALIZED_TOKENIZER_MODULES


def test_unported_tokenizer_keeps_framework_fallback(monkeypatch):
    class FrameworkTokenizer:
        pass

    monkeypatch.setattr(
        _tokenizer_classes,
        "_framework_tokenizer_class",
        lambda name: FrameworkTokenizer if name == "UnportedTokenizer" else None,
    )
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert tokenizer_class_from_name("UnportedTokenizer") is FrameworkTokenizer


def _write_sentencepiece(path, pieces, *, unk_piece):
    proto = ModelProto()
    proto.trainer_spec.model_type = 1
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in pieces:
        entry = SentencePiece()
        entry.piece = piece
        entry.score = score
        entry.type = kind
        proto.pieces.append(entry)
    proto.trainer_spec.unk_id = next(
        index for index, (piece, _, _) in enumerate(pieces) if piece == unk_piece
    )
    path.write_bytes(proto.SerializeToString())


def _write_checkpoint_base(path, *, model_type, class_name):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": class_name}), encoding="utf-8"
    )


def _write_albert_checkpoint(path):
    _write_checkpoint_base(path, model_type="albert", class_name="AlbertTokenizer")
    _write_sentencepiece(path / "spiece.model", _ALBERT_PIECES, unk_piece="<unk>")


def _write_deberta_checkpoint(path):
    _write_checkpoint_base(path, model_type="deberta", class_name="DebertaTokenizer")
    (path / "vocab.json").write_text(json.dumps(_DEBERTA_VOCAB), encoding="utf-8")
    (path / "merges.txt").write_text(_DEBERTA_MERGES, encoding="utf-8")


def _write_deberta_v2_checkpoint(path):
    _write_checkpoint_base(
        path, model_type="deberta-v2", class_name="DebertaV2Tokenizer"
    )
    _write_sentencepiece(path / "spm.model", _DEBERTA_V2_PIECES, unk_piece="[UNK]")


def _write_mpnet_checkpoint(path):
    _write_checkpoint_base(path, model_type="mpnet", class_name="MPNetTokenizer")
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "MPNetTokenizer",
                "unk_token": "[UNK]",
                "pad_token": "<pad>",
            }
        ),
        encoding="utf-8",
    )
    (path / "vocab.txt").write_text(_MPNET_VOCAB, encoding="utf-8")


_CHECKPOINTS = (
    ("albert", "AlbertTokenizer", "hello world!", _write_albert_checkpoint),
    ("deberta", "DebertaTokenizer", "ab a", _write_deberta_checkpoint),
    ("deberta-v2", "DebertaV2Tokenizer", "hello world!", _write_deberta_v2_checkpoint),
    ("mpnet", "MPNetTokenizer", "hello world", _write_mpnet_checkpoint),
)


def _assert_tokenizers_match(package, framework, text):
    assert type(package).__name__ == type(framework).__name__
    ids = package.encode(text)
    assert ids == framework.encode(text)
    assert package.tokenize(text) == framework.tokenize(text)
    assert package.decode(ids) == framework.decode(ids)
    assert package.decode(ids, skip_special_tokens=True) == framework.decode(
        ids, skip_special_tokens=True
    )
    assert package(text)["input_ids"] == framework(text)["input_ids"]
    assert (
        package(text, text_pair="hello")["input_ids"]
        == framework(text, text_pair="hello")["input_ids"]
    )
    assert package.all_special_tokens == framework.all_special_tokens
    assert package.convert_tokens_to_ids(package.unk_token) == framework.convert_tokens_to_ids(
        framework.unk_token
    )
    if package.mask_token in package.added_tokens_encoder:
        mask_id = package.added_tokens_encoder[package.mask_token]
        package_mask = package.added_tokens_decoder[mask_id]
        framework_mask = framework.added_tokens_decoder[
            framework.added_tokens_encoder[framework.mask_token]
        ]
        assert package_mask.__getstate__() == framework_mask.__getstate__()


@pytest.mark.parametrize(
    ("model_type", "class_name", "text", "writer"),
    _CHECKPOINTS,
    ids=[case[0] for case in _CHECKPOINTS],
)
def test_legacy_tokenizer_matches_framework(
    tmp_path, model_type, class_name, text, writer
):
    import transformers

    path = tmp_path / model_type
    writer(path)

    framework_class = getattr(transformers, class_name)
    framework = framework_class.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__.startswith(
        "gptqmodel_torch.tokenization.legacy_"
    )
    _assert_tokenizers_match(package, framework, text)

    (path / "tokenizer_config.json").unlink()
    assert type(legacy.load_legacy_tokenizer(str(path))) is type(package)


@pytest.mark.parametrize(
    ("model_type", "class_name", "text", "writer"),
    _CHECKPOINTS,
    ids=[case[0] for case in _CHECKPOINTS],
)
def test_serialized_legacy_tokenizer_keeps_package_class(
    tmp_path, model_type, class_name, text, writer
):
    import transformers

    path = tmp_path / model_type
    writer(path)
    framework_class = getattr(transformers, class_name)
    framework_class.from_pretrained(str(path)).save_pretrained(str(path))
    assert (path / "tokenizer.json").exists()

    package = legacy.load_legacy_tokenizer(str(path))
    framework = framework_class.from_pretrained(str(path))

    assert type(package).__module__.startswith(
        "gptqmodel_torch.tokenization.legacy_"
    )
    _assert_tokenizers_match(package, framework, text)


def _run_without_transformers(program, *args):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program), *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_batch4_tokenizers_load_without_transformers(tmp_path):
    checkpoints = []
    for model_type, class_name, _text, writer in _CHECKPOINTS:
        path = tmp_path / model_type
        writer(path)
        checkpoints.append((str(path), class_name))

    result = _run_without_transformers(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.models.ports.native.auto import NativeTokenizer
        from gptqmodel.utils.hf import load_hf_tokenizer
        from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name
        from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

        for name in (
            "AlbertTokenizer",
            "DebertaTokenizer",
            "DebertaV2Tokenizer",
            "MPNetTokenizer",
        ):
            assert legacy_tokenizer_class(name) is not None
            assert tokenizer_class_from_name(name) is legacy_tokenizer_class(name)
        assert tokenizer_class_from_name("UnportedTokenizer") is None

        for path, expected in zip(sys.argv[1::2], sys.argv[2::2]):
            for tokenizer in (
                NativeTokenizer.from_pretrained(path),
                load_hf_tokenizer(path, local_files_only=True),
            ):
                assert type(tokenizer).__name__ == expected, (type(tokenizer), expected)
                assert tokenizer("hello world")["input_ids"]

        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("BATCH4_WITHOUT_TRANSFORMERS_OK")
        """,
        *[item for pair in checkpoints for item in pair],
    )
    assert result.returncode == 0 and "BATCH4_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
