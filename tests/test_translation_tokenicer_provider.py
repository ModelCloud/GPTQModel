# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from transformers.tokenization_python import PythonBackend

from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization.engines import SentencePieceProcessor
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    USER_DEFINED,
    ModelProto,
)


def _sentencepiece(path, ordinary):
    proto = ModelProto()
    proto.trainer_spec.unk_id = 0
    for piece, kind in (
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        *((value, NORMAL) for value in ordinary),
        ("▁literal", USER_DEFINED),
    ):
        proto.pieces.add(piece=piece, score=-1.0, type=kind)
    path.write_bytes(proto.SerializeToString())


def _provider(path, family):
    (path / "config.json").write_text(json.dumps({"model_type": family, "pad_token_id": 1}), encoding="utf-8")
    if family == "marian":
        _sentencepiece(path / "source.spm", ["▁hello", "▁world", "▁!"])
        _sentencepiece(path / "target.spm", ["▁world", "▁!", "▁hello"])
        vocab = {"</s>": 0, "<pad>": 1, "<unk>": 2, "▁hello": 4, "▁world": 5, "▁!": 6, "▁literal": 7}
        (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    else:
        _sentencepiece(path / "sentencepiece.bpe.model", ["▁hello", "▁world", "▁!"])
    return load_hf_tokenizer(str(path), return_tokenicer=True, local_files_only=True)


@pytest.mark.parametrize("family", ["marian", "plbart"])
def test_translation_decode_uses_toke_nicer_for_ordinary_ids(tmp_path, monkeypatch, family):
    wrapper = _provider(tmp_path, family)
    provider = wrapper.tokenizer
    original = SentencePieceProcessor.DecodeIds
    calls = []

    def decode_ids(model, ids):
        calls.append(list(ids))
        return original(model, ids)

    monkeypatch.setattr(SentencePieceProcessor, "DecodeIds", decode_ids)
    ids = [4, provider.eos_token_id, 5, 6]
    assert wrapper.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True) == "hello world!"
    assert calls == [[3, 4, 5]]
    calls.clear()

    for ids in ([4, provider.eos_token_id, 5], [4, 7], [provider.eos_token_id]):
        expected = PythonBackend._decode(provider, ids, skip_special_tokens=False)
        assert wrapper.decode(ids) == expected
    assert calls == []

    provider.add_special_tokens({"additional_special_tokens": ["▁world"]})
    assert wrapper.decode([4, 5, 6], skip_special_tokens=True) == PythonBackend._decode(
        provider, [4, 5, 6], skip_special_tokens=True
    )
