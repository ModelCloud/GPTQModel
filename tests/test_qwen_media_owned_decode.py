# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from copy import copy

import pytest
from test_package_tokenizer_selection import _write_qwen_bpe
from tokenizers import decoders

from gptqmodel.models.ports.native.auto import NativeTokenizer
from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as VendoredQwen2Tokenizer
from gptqmodel.models.ports.qwen import tokenization_qwen2
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config


@pytest.mark.parametrize("model_type", ["qwen2_5_vl", "qwen3_vl_moe", "qwen2_5_omni", "qwen3_omni_moe"])
def test_released_qwen_media_aliases_use_owned_decode(tmp_path, monkeypatch, model_type):
    path = _write_qwen_bpe(tmp_path / "tokenizer", model_type, "Qwen2Tokenizer")
    probes = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            probes.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: NativeDecoder)
    tokenizer = load_hf_tokenizer(path, model_config=load_model_config(path))
    reference = VendoredQwen2Tokenizer.from_pretrained(path)
    assert type(tokenizer) is tokenization_qwen2.Qwen2Tokenizer
    assert type(NativeTokenizer.from_pretrained(path)) is tokenization_qwen2.Qwen2Tokenizer
    encode_kwargs = {"return_offsets_mapping": True}
    assert tokenizer("ab a", "b", **encode_kwargs).data == reference("ab a", "b", **encode_kwargs).data

    ids = tokenizer.encode("ab a")
    long_ids = (ids * (128 // len(ids) + 1))[:128]
    assert tokenizer.decode(long_ids[:-1], skip_special_tokens=True) == reference.decode(long_ids[:-1], skip_special_tokens=True)
    assert probes == []
    assert tokenizer.decode(long_ids, skip_special_tokens=True) == reference.decode(long_ids, skip_special_tokens=True)
    assert tokenizer.decode(ids, skip_special_tokens=True) == reference.decode(ids, skip_special_tokens=True)
    assert probes == [tuple(long_ids), tuple(ids)]

    backend = copy(tokenizer).backend_tokenizer
    backend.decoder = decoders.WordPiece()
    assert tokenizer._owned_decode is None
    assert tokenizer.decode(ids) == backend.decode(ids, skip_special_tokens=False)

    explicit = load_hf_tokenizer(path, model_config=load_model_config(path), tokenizer_file=tmp_path / "tokenizer" / "tokenizer.json")
    assert type(explicit) is VendoredQwen2Tokenizer
    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: None)
    # Without either capability the vendored provider keeps the path.
    monkeypatch.setattr(tokenization_qwen2, "saved_graph_supported", lambda: False)
    fallback = load_hf_tokenizer(path, model_config=load_model_config(path))
    assert type(fallback) is VendoredQwen2Tokenizer
    assert fallback.decode(ids) == reference.decode(ids)


def test_qwen2_5_vl_retains_authoritative_serialized_graph(tmp_path, monkeypatch):
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    path = _write_qwen_bpe(tmp_path / "tokenizer", "qwen2_5_vl", "Qwen2TokenizerFast", prefix=True)

    def reject_vendored_decoder(_pieces):
        pytest.fail("the serialized provider must own decoding")

    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: reject_vendored_decoder)
    tokenizer = load_hf_tokenizer(path, model_config=load_model_config(path))
    reference = TokenizersBackend.from_pretrained(path)
    assert type(tokenizer) is TokenizersBackend
    assert tokenizer("a", return_offsets_mapping=True).data == reference("a", return_offsets_mapping=True).data
    assert tokenizer.decode([1, 5] * 64) == reference.decode([1, 5] * 64)
