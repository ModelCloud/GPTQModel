# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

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


def _write_model(path, first_piece="▁hello"):
    model = ModelProto()
    for text, kind in (
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        (first_piece, NORMAL),
        ("▁world", NORMAL),
        ("▁!", NORMAL),
        ("▁literal", USER_DEFINED),
    ):
        model.pieces.add(piece=text, score=-1.0, type=kind)
    path.write_bytes(model.SerializeToString())


def test_bert_generation_normal_provider_uses_native_decode(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bert-generation"}), encoding="utf-8")
    model_path = tmp_path / "spiece.model"
    _write_model(model_path)
    wrapper = load_hf_tokenizer(str(tmp_path), return_tokenicer=True, local_files_only=True)
    provider = wrapper.tokenizer
    original = SentencePieceProcessor.DecodeIds
    native_calls = []

    def decode_ids(processor, ids):
        native_calls.append(ids)
        return original(processor, ids)

    monkeypatch.setattr(SentencePieceProcessor, "DecodeIds", decode_ids)
    ids = [3, provider.eos_token_id, 4, 5]
    assert wrapper.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True) == "hello world!"
    assert native_calls == [[3, 4, 5]]
    native_calls.clear()

    for ids in ([3, provider.eos_token_id, 4], [3, 6], [3, 0]):
        assert wrapper.decode(ids) == PythonBackend._decode(provider, ids)
    assert not native_calls

    provider.add_special_tokens({"additional_special_tokens": ["▁world"]})
    ids = [3, 4, 5]
    assert wrapper.decode(ids, skip_special_tokens=True) == PythonBackend._decode(
        provider, ids, skip_special_tokens=True
    )

    native_calls.clear()
    _write_model(model_path, first_piece="▁updated")
    provider.sp_model.Load(model_path)
    assert wrapper.decode([3]) == "updated"
    assert not native_calls
    del provider._decode_piece_types
    assert wrapper.decode([3]) == "updated"
