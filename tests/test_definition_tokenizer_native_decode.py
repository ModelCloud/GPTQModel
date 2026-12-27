# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Definition-owned tokenizer classes must attach the native ByteLevel decoder."""

import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from gptqmodel.models.local import LocalModelLoader
from gptqmodel_torch.tokenization import owned_bytelevel


def _write_bpe(path, *, byte_level=True):
    path.mkdir(parents=True)
    vocab = {"<unk>": 0, "a": 1, "b": 2, "ab": 3, "Ġ": 4, "Ġa": 5}
    backend = Tokenizer(models.BPE(vocab, [("a", "b"), ("Ġ", "a")]))
    if byte_level:
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
    else:
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.decoder = decoders.WordPiece()
    backend.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "unk_token": "<unk>"}),
        encoding="utf-8",
    )
    return str(path)


def _loader(tokenizer_class):
    return LocalModelLoader(
        config_class="gptqmodel.models.ports.ergo.ErgoConfig",
        model_class="gptqmodel.models.ports.ergo.ErgoForCausalLM",
        tokenizer_class=tokenizer_class,
    )


@pytest.mark.parametrize(
    "tokenizer_class",
    [
        "gptqmodel.models.ports.ergo.tokenization_ergo.ErgoTokenizer",
        "gptqmodel.models.ports.raon1_mini.tokenization_raon1_mini.Raon1MiniTokenizer",
        "gptqmodel.models.ports.ricursive.tokenization_ricursive.RicursiveTokenizer",
        "gptqmodel.models.ports.zdtaichu5.tokenization.ZDTaichu5Tokenizer",
        "gptqmodel.models.ports.moss.tokenization_moss.MossTokenizer",
        "gptqmodel.models.ports.minicpm_o.tokenization_minicpmo_fast.MiniCPMOTokenizerFast",
    ],
)
def test_definition_tokenizer_load_enables_owned_bytelevel_decode(tmp_path, monkeypatch, tokenizer_class):
    path = _write_bpe(tmp_path / "checkpoint")
    calls = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            return "native"

    monkeypatch.setattr(owned_bytelevel, "_native_decoder_builder", lambda: NativeDecoder)
    tokenizer = _loader(tokenizer_class).load_tokenizer(path)

    assert tokenizer._owned_decode is not None
    ids = [1, 2] * 64
    assert tokenizer.decode(ids) == "native"
    assert calls == [tuple(ids)]


def test_telechat_serialized_factory_enables_owned_bytelevel_decode(tmp_path, monkeypatch):
    path = _write_bpe(tmp_path / "checkpoint")
    calls = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            return "native"

    monkeypatch.setattr(owned_bytelevel, "_native_decoder_builder", lambda: NativeDecoder)
    tokenizer = _loader(
        "gptqmodel.models.ports.telechat2.tokenization_telechat2.TelechatTokenizerFactory"
    ).load_tokenizer(path)

    assert tokenizer._owned_decode is not None
    ids = [1, 2] * 64
    assert tokenizer.decode(ids) == "native"
    assert calls == [tuple(ids)]


def test_definition_tokenizer_respects_explicit_pipeline(tmp_path, monkeypatch):
    path = _write_bpe(tmp_path / "checkpoint")
    monkeypatch.setattr(owned_bytelevel, "_native_decoder_builder", lambda: lambda pieces: None)
    loader = _loader("gptqmodel.models.ports.ergo.tokenization_ergo.ErgoTokenizer")

    explicit = loader.load_tokenizer(path, tokenizer_file=str(tmp_path / "checkpoint" / "tokenizer.json"))
    assert explicit._owned_decode is None

    slow = loader.load_tokenizer(path, use_fast=False)
    assert slow._owned_decode is None


def test_definition_tokenizer_skips_non_bytelevel_decoder(tmp_path, monkeypatch):
    path = _write_bpe(tmp_path / "checkpoint", byte_level=False)
    monkeypatch.setattr(
        owned_bytelevel,
        "_native_decoder_builder",
        lambda: pytest.fail("non-ByteLevel graphs must not install the native decoder"),
    )
    tokenizer = _loader("gptqmodel.models.ports.ergo.tokenization_ergo.ErgoTokenizer").load_tokenizer(path)
    assert tokenizer._owned_decode is None
