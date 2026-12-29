# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Legacy asset tokenizers match their framework classes and resolve package-owned."""

import json
from pathlib import Path

import pytest
import transformers

from gptqmodel_torch.tokenization import legacy
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
    SentencePiece,
)


_SPM_PIECES = (
    ("<unk>", 0.0, UNKNOWN),
    ("<s>", 0.0, CONTROL),
    ("</s>", 0.0, CONTROL),
    ("<pad>", 0.0, CONTROL),
    ("<mask>", 0.0, NORMAL),
    ("▁hello", -1.0, NORMAL),
    ("▁world", -2.0, NORMAL),
    ("▁!", -3.0, NORMAL),
    ("▁h", -4.0, NORMAL),
    ("▁he", -5.0, NORMAL),
)

_PEGASUS_PIECES = (
    ("<pad>", 0.0, CONTROL),
    ("</s>", 0.0, CONTROL),
    ("<unk>", 0.0, UNKNOWN),
    ("<s>", 0.0, CONTROL),
    ("<mask_2>", 0.0, CONTROL),
    ("<mask_1>", 0.0, NORMAL),
    ("▁hello", -1.0, NORMAL),
    ("▁world", -2.0, NORMAL),
)

_SPM_CASES = (
    ("xlm-roberta", "XLMRobertaTokenizer", "sentencepiece.bpe.model", 1, False),
    ("camembert", "CamembertTokenizer", "sentencepiece.bpe.model", 1, False),
    ("mbart", "MBartTokenizer", "sentencepiece.bpe.model", 1, False),
    ("pegasus", "PegasusTokenizer", "spiece.model", 1, True),
    ("reformer", "ReformerTokenizer", "spiece.model", 2, False),
    ("rembert", "RemBertTokenizer", "sentencepiece.model", 1, False),
    ("xlnet", "XLNetTokenizer", "spiece.model", 1, False),
)

_TOKENIZER_MODULES = {
    "XLMRobertaTokenizer": "legacy_xlm_roberta",
    "CamembertTokenizer": "legacy_camembert",
    "MBartTokenizer": "legacy_mbart",
    "PegasusTokenizer": "legacy_pegasus",
    "ReformerTokenizer": "legacy_reformer",
    "RemBertTokenizer": "legacy_rembert",
    "XLNetTokenizer": "legacy_xlnet",
    "XGLMTokenizer": "legacy_xglm",
    "OpenAIGPTTokenizer": "legacy_openai",
    "BlenderbotTokenizer": "legacy_blenderbot",
}

_PROVIDERS = (
    ("xlm-roberta", "XLMRobertaTokenizer"),
    ("trocr", "XLMRobertaTokenizer"),
    ("xmod", "XLMRobertaTokenizer"),
    ("gte", "XLMRobertaTokenizer"),
    ("jina_embeddings_v3", "XLMRobertaTokenizer"),
    ("metaclip_2", "XLMRobertaTokenizer"),
    ("camembert", "CamembertTokenizer"),
    ("mbart", "MBartTokenizer"),
    ("pegasus", "PegasusTokenizer"),
    ("reformer", "ReformerTokenizer"),
    ("rembert", "RemBertTokenizer"),
    ("xlnet", "XLNetTokenizer"),
    ("xglm", "XGLMTokenizer"),
    ("openai-gpt", "OpenAIGPTTokenizer"),
    ("blenderbot", "BlenderbotTokenizer"),
)

_VOCAB = {
    "<s>": 0,
    "<pad>": 1,
    "</s>": 2,
    "<unk>": 3,
    "<mask>": 4,
    "a": 5,
    "b": 6,
    "ab": 7,
    "Ġ": 8,
    "Ġa": 9,
    "Ġb": 10,
    "Ġab": 11,
}

_MERGES = "#version: 0.2\na b\nĠ a\nĠ b\n"


def _write_sentencepiece(path, *, model_type=1, pegasus=False):
    pieces = _PEGASUS_PIECES if pegasus else _SPM_PIECES
    proto = ModelProto()
    proto.trainer_spec.model_type = model_type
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
        index for index, (piece, _, _) in enumerate(pieces) if piece == "<unk>"
    )
    proto.trainer_spec.bos_id = next(
        (index for index, (piece, _, _) in enumerate(pieces) if piece == "<s>"), -1
    )
    proto.trainer_spec.eos_id = next(
        (index for index, (piece, _, _) in enumerate(pieces) if piece == "</s>"), -1
    )
    path.write_bytes(proto.SerializeToString())


def _write_sentencepiece_checkpoint(
    path, *, model_type, class_name, asset_name, spm_type=1, pegasus=False
):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": class_name}), encoding="utf-8"
    )
    _write_sentencepiece(path / asset_name, model_type=spm_type, pegasus=pegasus)


def _write_bpe_checkpoint(path, *, model_type, class_name):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": class_name}), encoding="utf-8"
    )
    (path / "vocab.json").write_text(json.dumps(_VOCAB), encoding="utf-8")
    (path / "merges.txt").write_text(_MERGES, encoding="utf-8")


def _assert_tokenizers_match(package, framework, text="hello world!"):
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


@pytest.mark.parametrize(("model_type", "class_name"), _PROVIDERS)
def test_legacy_provider_registry_maps_model_types(model_type, class_name):
    module_name, registered_class, _ = legacy._PROVIDERS[model_type]
    assert registered_class == class_name
    assert module_name == _TOKENIZER_MODULES[class_name]
    assert legacy._BY_CLASS[class_name][:2] == (module_name, class_name)


@pytest.mark.parametrize(
    ("model_type", "class_name", "asset_name", "spm_type", "pegasus"), _SPM_CASES
)
def test_sentencepiece_tokenizer_matches_framework(
    tmp_path, model_type, class_name, asset_name, spm_type, pegasus
):
    path = tmp_path / model_type
    _write_sentencepiece_checkpoint(
        path,
        model_type=model_type,
        class_name=class_name,
        asset_name=asset_name,
        spm_type=spm_type,
        pegasus=pegasus,
    )

    framework_class = getattr(transformers, class_name)
    framework = framework_class.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == f"tokenicer.compat.tokenization.{_TOKENIZER_MODULES[class_name]}"
    _assert_tokenizers_match(package, framework)

    (path / "tokenizer_config.json").unlink()
    assert type(legacy.load_legacy_tokenizer(str(path))) is type(package)

    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": class_name + "Fast"}), encoding="utf-8"
    )
    assert type(legacy.load_legacy_tokenizer(str(path))) is type(package)


@pytest.mark.parametrize(
    ("model_type", "class_name", "asset_name", "spm_type", "pegasus"), _SPM_CASES
)
def test_serialized_sentencepiece_tokenizer_keeps_package_class(
    tmp_path, model_type, class_name, asset_name, spm_type, pegasus
):
    path = tmp_path / model_type
    _write_sentencepiece_checkpoint(
        path,
        model_type=model_type,
        class_name=class_name,
        asset_name=asset_name,
        spm_type=spm_type,
        pegasus=pegasus,
    )
    framework_class = getattr(transformers, class_name)
    framework_class.from_pretrained(str(path)).save_pretrained(str(path))
    assert (path / "tokenizer.json").exists()

    package = legacy.load_legacy_tokenizer(str(path))
    framework = framework_class.from_pretrained(str(path))

    assert type(package).__module__ == f"tokenicer.compat.tokenization.{_TOKENIZER_MODULES[class_name]}"
    _assert_tokenizers_match(package, framework)


@pytest.mark.parametrize(
    ("model_type", "class_name"),
    [
        ("openai-gpt", "OpenAIGPTTokenizer"),
        ("blenderbot", "BlenderbotTokenizer"),
    ],
)
def test_bpe_tokenizer_matches_framework(tmp_path, model_type, class_name):
    path = tmp_path / model_type
    _write_bpe_checkpoint(path, model_type=model_type, class_name=class_name)

    framework_class = getattr(transformers, class_name)
    framework = framework_class.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == f"tokenicer.compat.tokenization.{_TOKENIZER_MODULES[class_name]}"
    _assert_tokenizers_match(package, framework, text="ab a")

    framework.save_pretrained(str(path))
    assert (path / "tokenizer.json").exists()
    package = legacy.load_legacy_tokenizer(str(path))
    framework = framework_class.from_pretrained(str(path))
    assert type(package).__module__ == f"tokenicer.compat.tokenization.{_TOKENIZER_MODULES[class_name]}"
    _assert_tokenizers_match(package, framework, text="ab a")


def test_openai_gpt_lowercases_and_blenderbot_mask_token_matches(tmp_path):
    openai_path = tmp_path / "openai-gpt"
    _write_bpe_checkpoint(
        openai_path, model_type="openai-gpt", class_name="OpenAIGPTTokenizer"
    )
    openai = legacy.load_legacy_tokenizer(str(openai_path))
    assert openai.do_lower_case is True
    assert openai.encode("A B") == openai.encode("a b")

    blenderbot_path = tmp_path / "blenderbot"
    _write_bpe_checkpoint(
        blenderbot_path, model_type="blenderbot", class_name="BlenderbotTokenizer"
    )
    blenderbot = legacy.load_legacy_tokenizer(str(blenderbot_path))
    framework = transformers.BlenderbotTokenizer.from_pretrained(str(blenderbot_path))
    mask = blenderbot.added_tokens_decoder[4]
    expected = framework.added_tokens_decoder[4]
    assert mask.lstrip is True
    assert mask.rstrip is False
    assert mask.normalized is False
    assert mask.__getstate__() == expected.__getstate__()


def test_xglm_matches_framework(tmp_path):
    path = tmp_path / "xglm"
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps({"model_type": "xglm"}), encoding="utf-8"
    )
    vocab = [
        ("<unk>", 0.0),
        ("<s>", 0.0),
        ("</s>", 0.0),
        ("<pad>", 0.0),
        ("▁hello", -1.0),
        ("▁world", -2.0),
    ]
    framework = transformers.XGLMTokenizer(vocab=vocab)
    framework.save_pretrained(str(path))

    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.XGLMTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "tokenicer.compat.tokenization.legacy_xglm"
    _assert_tokenizers_match(package, framework, text="hello world")


def test_mbart_language_modes_match_framework(tmp_path):
    path = tmp_path / "mbart"
    _write_sentencepiece_checkpoint(
        path,
        model_type="mbart",
        class_name="MBartTokenizer",
        asset_name="sentencepiece.bpe.model",
    )
    framework = transformers.MBartTokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    for tokenizer in (framework, package):
        tokenizer.src_lang = "en_XX"
    assert package.encode("hello world") == framework.encode("hello world")

    package._switch_to_target_mode()
    framework._switch_to_target_mode()
    assert package.encode("hello world") == framework.encode("hello world")

    assert dict(
        package._build_translation_inputs(
            "hello", return_tensors=None, src_lang="en_XX", tgt_lang="de_DE"
        )
    ) == dict(
        framework._build_translation_inputs(
            "hello", return_tensors=None, src_lang="en_XX", tgt_lang="de_DE"
        )
    )


def test_xlm_roberta_aliases_resolve_through_model_type(tmp_path):
    path = tmp_path / "xlm-roberta"
    _write_sentencepiece_checkpoint(
        path,
        model_type="xlm-roberta",
        class_name="XLMRobertaTokenizer",
        asset_name="sentencepiece.bpe.model",
    )
    (path / "tokenizer_config.json").unlink()
    package_class = type(legacy.load_legacy_tokenizer(str(Path(path))))
    assert package_class.__module__ == "tokenicer.compat.tokenization.legacy_xlm_roberta"

    for model_type in ("trocr", "xmod", "gte", "jina_embeddings_v3", "metaclip_2"):
        (path / "config.json").write_text(
            json.dumps({"model_type": model_type}), encoding="utf-8"
        )
        assert type(legacy.load_legacy_tokenizer(str(Path(path)))) is package_class
