# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
from tokenizers import decoders

from gptqmodel.models.ports.native.auto import NativeTokenizer
from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as VendoredQwen2Tokenizer
from gptqmodel.models.ports.qwen import tokenization_qwen2
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from tests.test_package_tokenizer_selection import _write_qwen_bpe


@pytest.mark.parametrize("model_type", ["llava_onevision1_5", "qwen2_moe", "qwen3_5_text", "qwen3_moe", "qwen3_next"])
def test_qwen_alias_uses_owned_decode_with_vendored_provider(tmp_path, monkeypatch, model_type):
    path = _write_qwen_bpe(tmp_path / "checkpoint", model_type, "Qwen2Tokenizer")
    config = load_model_config(path)
    calls = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: NativeDecoder)
    tokenizer = load_hf_tokenizer(path, model_config=config)
    reference = VendoredQwen2Tokenizer.from_pretrained(path)
    assert type(tokenizer) is tokenization_qwen2.Qwen2Tokenizer
    options = {"return_offsets_mapping": True, "return_special_tokens_mask": True}
    assert tokenizer("ab a", "a b", **options).data == reference("ab a", "a b", **options).data

    ids = [1, 5] * 64
    assert tokenizer.decode(ids[:-1]) == reference.decode(ids[:-1])
    assert calls == []
    assert tokenizer.decode(ids) == reference.decode(ids)
    assert calls == [tuple(ids)]

    backend = tokenizer.backend_tokenizer
    backend.decoder = decoders.WordPiece()
    assert tokenizer.decode(ids) == backend.decode(ids, skip_special_tokens=False)
    assert calls == [tuple(ids)]

    if model_type == "qwen3_5_text":
        direct = NativeTokenizer.from_pretrained(path, config=config)
        assert type(direct) is tokenization_qwen2.Qwen2Tokenizer
        assert direct.decode(ids) == reference.decode(ids)
        assert calls == [tuple(ids), tuple(ids)]
