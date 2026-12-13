# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
from test_package_tokenizer_selection import _write_qwen_bpe
from tokenizers import decoders

from gptqmodel.models.ports.native.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from gptqmodel_torch.tokenization import owned_bytelevel


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
def test_qwen35_normal_provider_keeps_metadata_and_owns_decode(tmp_path, monkeypatch, model_type):
    path = _write_qwen_bpe(tmp_path / "checkpoint", model_type, "Qwen3_5Tokenizer")
    calls = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            calls.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(owned_bytelevel, "_native_decoder_builder", lambda: NativeDecoder)
    reference = Qwen3_5Tokenizer.from_pretrained(path)

    def load(**kwargs):
        return load_hf_tokenizer(path, model_config=load_model_config(path), **kwargs)

    actual = load(return_tokenicer=True)
    options = {"text_pair": "a ab", "return_offsets_mapping": True,
               "return_special_tokens_mask": True}
    expected = reference("ab a", **options)
    assert actual("ab a", **options).data == expected.data
    assert actual("ab a", **options).word_ids() == expected.word_ids()

    ids = (expected.input_ids + [reference.eos_token_id]) * 128
    for skip in (True, False):
        assert actual.decode(ids, skip_special_tokens=skip) == reference.decode(ids, skip_special_tokens=skip)
    assert calls == [tuple(ids), tuple(ids)]

    raw = actual.tokenizer.backend_tokenizer
    raw.decoder = decoders.Fuse()
    assert actual.decode(ids) == raw.decode(ids, skip_special_tokens=False)
    assert calls == [tuple(ids), tuple(ids)]

    explicit = load(tokenizer_file=str(tmp_path / "checkpoint" / "tokenizer.json"))
    assert type(explicit) is Qwen3_5Tokenizer
    assert explicit.decode(ids) == reference.decode(ids)
    assert calls == [tuple(ids), tuple(ids)]
