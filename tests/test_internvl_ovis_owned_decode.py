# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from copy import copy

import pytest
from tokenizers import decoders

from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as VendoredQwen2Tokenizer
from gptqmodel.models.ports.ovis2_6_moe.configuration_ovis2_6 import Ovis2_6_Next_Config
from gptqmodel.models.ports.qwen import tokenization_qwen2
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from tests.test_internvl_chat_local_port import tiny_config as internvl_chat_config
from tests.test_ovis2_5_local_port import _config as ovis2_5_config
from tests.test_ovis2_6_moe_local_port import tiny_config as ovis2_6_config
from tests.test_package_tokenizer_selection import _write_qwen_bpe


@pytest.mark.parametrize("model_type,config_builder", [
    ("internvl_chat", internvl_chat_config),
    ("internvl", None),
    ("ovis2_5", ovis2_5_config),
    ("ovis2_6_moe", ovis2_6_config),
    ("ovis2_6_next", lambda: ovis2_6_config(Ovis2_6_Next_Config)),
])
def test_vendored_internvl_ovis_provider_uses_owned_decode(tmp_path, monkeypatch, model_type, config_builder):
    checkpoint = tmp_path / "checkpoint"
    path = _write_qwen_bpe(checkpoint, model_type, "Qwen2Tokenizer")
    if config_builder is not None:
        config_builder().save_pretrained(checkpoint)
    config = load_model_config(path)
    probes = []

    class NativeDecoder:
        def __init__(self, pieces):
            self.pieces = dict(pieces.items())

        def _try_decode_compact(self, ids):
            probes.append(tuple(ids))
            return decoders.ByteLevel().decode([self.pieces[token_id] for token_id in ids])

    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: NativeDecoder)
    tokenizer = load_hf_tokenizer(path, model_config=config)
    reference = VendoredQwen2Tokenizer.from_pretrained(path)
    assert type(tokenizer) is tokenization_qwen2.Qwen2Tokenizer
    kwargs = {"return_offsets_mapping": True, "return_special_tokens_mask": True}
    assert tokenizer("ab a", "a b", **kwargs).data == reference("ab a", "a b", **kwargs).data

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

    explicit = load_hf_tokenizer(path, model_config=config, tokenizer_file=checkpoint / "tokenizer.json")
    assert type(explicit) is VendoredQwen2Tokenizer
    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: None)
    # Without either capability the vendored provider keeps the path.
    monkeypatch.setattr(tokenization_qwen2, "saved_graph_supported", lambda: False)
    fallback = load_hf_tokenizer(path, model_config=config)
    assert type(fallback) is VendoredQwen2Tokenizer
    assert fallback.decode(ids) == reference.decode(ids)


def test_ovis2_5_retains_authoritative_serialized_graph(tmp_path, monkeypatch):
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    checkpoint = tmp_path / "checkpoint"
    path = _write_qwen_bpe(checkpoint, "ovis2_5", "Qwen2TokenizerFast", prefix=True)
    ovis2_5_config().save_pretrained(checkpoint)

    def reject_vendored_decoder(_pieces):
        pytest.fail("the serialized provider must own decoding")

    monkeypatch.setattr(tokenization_qwen2, "_native_decoder_builder", lambda: reject_vendored_decoder)
    tokenizer = load_hf_tokenizer(path, model_config=load_model_config(path))
    reference = TokenizersBackend.from_pretrained(path)
    assert type(tokenizer) is TokenizersBackend
    assert tokenizer("a", return_offsets_mapping=True).data == reference("a", return_offsets_mapping=True).data
    assert tokenizer.decode([1, 5] * 64) == reference.decode([1, 5] * 64)
