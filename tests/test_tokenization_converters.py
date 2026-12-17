# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned slow-to-fast tokenizer converters match the framework."""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

from tokenizers import Tokenizer
from tokenizers.models import Unigram

from gptqmodel.models.ports.runtime import tokenization_converters as converters
from gptqmodel_torch.tokenization import _hf_assets
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    ModelProto,
    SentencePiece,
)


def _framework_converters():
    return importlib.import_module("transformers.convert_slow_tokenizer")


def _spm_proto(model_type=1):
    proto = ModelProto()
    proto.trainer_spec.model_type = model_type
    proto.trainer_spec.unk_id = 0
    proto.trainer_spec.unk_piece = "<unk>"
    proto.trainer_spec.bos_id = 1
    proto.trainer_spec.bos_piece = "<s>"
    proto.trainer_spec.eos_id = 2
    proto.trainer_spec.eos_piece = "</s>"
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, piece_type in (
        ("<unk>", 0.0, 2),
        ("▁a", -1.0, 1),
        ("▁b", -2.0, 1),
        ("<s>", 0.0, 3),
        ("<|user|>", 0.0, 4),
    ):
        entry = SentencePiece()
        entry.piece = piece
        entry.score = score
        entry.type = piece_type
        proto.pieces.append(entry)
    return proto


def test_converter_table_matches_framework():
    framework = _framework_converters()
    assert converters.SLOW_TO_FAST_CONVERTERS.keys() == framework.SLOW_TO_FAST_CONVERTERS.keys()
    for name, framework_class in framework.SLOW_TO_FAST_CONVERTERS.items():
        package_class = converters.SLOW_TO_FAST_CONVERTERS[name]
        assert package_class.__name__ == framework_class.__name__
        assert issubclass(package_class, converters.Converter)


def test_sentencepiece_extractor_matches_framework(tmp_path):
    framework = _framework_converters()
    for model_type in (1, 2):
        path = tmp_path / f"model_{model_type}.model"
        path.write_bytes(_spm_proto(model_type).SerializeToString())
        ours = converters.SentencePieceExtractor(str(path)).extract(None)
        theirs = framework.SentencePieceExtractor(str(path)).extract(None)
        assert ours == theirs


def test_build_tokenizer_from_spm_proto_matches_framework():
    framework = _framework_converters()
    proto = _spm_proto(model_type=2)
    vocab = {piece.piece: index for index, piece in enumerate(proto.pieces)}

    ours = converters.SpmConverter.build_tokenizer_from_spm_proto(proto, vocab=vocab)
    theirs = framework.SpmConverter.build_tokenizer_from_spm_proto(proto, vocab=vocab)

    assert json.loads(ours.to_str()) == json.loads(theirs.to_str())


def test_convert_from_spm_matches_framework_for_every_converter():
    framework = _framework_converters()
    vocab = [("<unk>", 0.0), ("▁a", -1.0), ("▁b", -2.0), ("<mask>", 0.0)]
    kwargs = {
        "vocab": vocab,
        "bos_token": "<s>",
        "pad_token": "<pad>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "mask_token": "<mask>",
        "mask_token_sent": "<mask_2>",
        "extra_ids": 4,
        "offset": 5,
    }
    seen = set()
    for name, package_class in converters.SLOW_TO_FAST_CONVERTERS.items():
        if package_class in seen or not hasattr(package_class, "convert_from_spm"):
            continue
        seen.add(package_class)
        framework_class = framework.SLOW_TO_FAST_CONVERTERS[name]
        assert package_class.convert_from_spm(**kwargs) == framework_class.convert_from_spm(**kwargs)


def test_tiktoken_converter_matches_framework():
    framework = _framework_converters()
    ranks = {b"a": 0, b"b": 1, b"ab": 2, b"c": 3}

    class PackageRankConverter(converters.TikTokenConverter):
        @staticmethod
        def load_tiktoken_bpe(_):
            return ranks

    class FrameworkRankConverter(framework.TikTokenConverter):
        @staticmethod
        def load_tiktoken_bpe(_):
            return ranks

    ours = PackageRankConverter(vocab_file="ranks.tiktoken", extra_special_tokens=["<|end|>"]).converted()
    theirs = FrameworkRankConverter(vocab_file="ranks.tiktoken", extra_special_tokens=["<|end|>"]).converted()

    assert json.loads(ours.to_str()) == json.loads(theirs.to_str())
    assert converters.bytes_to_unicode() == framework.bytes_to_unicode()


def test_gpt2_converter_matches_framework():
    framework = _framework_converters()
    tokenizer = SimpleNamespace(
        encoder={"a": 0, "b": 1, "ab": 2},
        bpe_ranks={("a", "b"): 0},
        add_prefix_space=False,
        add_bos_token=False,
    )
    ours = converters.GPT2Converter(tokenizer).converted()
    theirs = framework.GPT2Converter(tokenizer).converted()
    assert json.loads(ours.to_str()) == json.loads(theirs.to_str())


def test_hf_assets_sentencepiece_path_uses_package_converters(tmp_path):
    model_path = tmp_path / "spiece.model"
    model_path.write_bytes(_spm_proto(model_type=1).SerializeToString())

    class T5Tokenizer:
        model = Unigram

    options = _hf_assets._sentencepiece(T5Tokenizer, str(model_path), {"extra_ids": 3})

    backend = options["tokenizer_object"]
    assert isinstance(backend, Tokenizer)
    assert options["unk_token"] == "<unk>"
    assert options["bos_token"] == "<s>"
    assert options["eos_token"] == "</s>"
    assert "<extra_id_2>" in backend.get_vocab()


def test_hf_assets_rank_file_uses_package_tiktoken_converter(monkeypatch):
    ranks = {b"a": 0, b"b": 1, b"ab": 2}

    def fake_load(_):
        return ranks

    monkeypatch.setattr("gptqmodel_torch.tokenization.engines.tiktoken.load_tiktoken_bpe", fake_load)
    options = _hf_assets._rank_file(
        object,
        "ranks.tiktoken",
        {
            "added_tokens_decoder": {3: "<|reserved|>"},
            "extra_special_tokens": ["<|extra|>"],
        },
    )

    backend = options["tokenizer_object"]
    assert isinstance(backend, Tokenizer)
    contents = {token["content"] for token in json.loads(backend.to_str())["added_tokens"]}
    assert {"<|reserved|>", "<|extra|>"} <= contents
