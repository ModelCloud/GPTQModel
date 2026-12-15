# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors

from gptqmodel.models.ports.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
from gptqmodel.models.ports.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization import deepseek, owned_bytelevel


@pytest.mark.parametrize("config_class", [DeepseekV2Config, DeepseekV3Config])
def test_deepseek_release_bytelevel_bos_defaults(tmp_path, config_class, monkeypatch):
    bos, eos = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
    vocab = {token: index for index, token in enumerate(["h", "e", "l", "o", bos, eos])}
    graph = Tokenizer(models.BPE(vocab, []))
    graph.add_special_tokens([bos, eos])
    graph.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\p{L}+"), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    graph.decoder = decoders.ByteLevel()
    graph.post_processor = processors.ByteLevel(trim_offsets=False)
    graph.save(str(tmp_path / "tokenizer.json"))
    config = config_class(vocab_size=len(vocab), bos_token_id=4, eos_token_id=5, pad_token_id=5)
    config.save_pretrained(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LlamaTokenizerFast",
        "add_bos_token": True,
        "add_eos_token": False,
        "bos_token": bos,
        "eos_token": eos,
        "pad_token": eos,
        "clean_up_tokenization_spaces": False,
    }), encoding="utf-8")

    def load(**kwargs):
        return load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True, **kwargs)

    text = "hello"
    ids = [0, 1, 2, 2, 3]
    default = load()
    assert default.encode(text) == [4, *ids]
    assert default.encode(text, add_special_tokens=False) == ids
    assert default(text, text_pair=text)["input_ids"] == [4, *ids, 4, *ids]
    assert load(add_bos_token=True).encode(text) == [4, *ids]
    assert load(add_bos_token=False).encode(text) == ids
    assert load(add_eos_token=True).encode(text) == [4, *ids, 5]
    assert default.decode([4, *ids], skip_special_tokens=True) == text

    native_calls = []

    def builder(_):
        def decode(row):
            native_calls.append(row)
            return text * 32
        return SimpleNamespace(_try_decode_compact=decode)

    monkeypatch.setattr(deepseek, "_native_decoder_builder", lambda: builder)
    native = load()
    row = [4, *(ids * 32)]
    assert native.decode(row, skip_special_tokens=True) == text * 32
    assert native_calls == [row]
    # The explicit graph is left to the existing framework provider.
    explicit = load(tokenizer_file=str(tmp_path / "tokenizer.json"), add_bos_token=False)
    assert explicit.encode(text) == ids
    assert getattr(explicit, "_owned_decode", None) is None

    destination = tmp_path / "saved"
    default.save_pretrained(destination)
    config.save_pretrained(destination)
    saved = load_hf_tokenizer(destination, model_config=config, local_files_only=True)
    assert saved.encode(text) == [4, *ids]

    # The saved-graph encoder does not need the native decoder, so the owned
    # provider still wins when the decoder is unavailable.
    monkeypatch.setattr(deepseek, "_native_decoder_builder", lambda: None)
    monkeypatch.setattr(owned_bytelevel, "_native_decoder_builder", lambda: None)
    monkeypatch.setattr(deepseek, "saved_graph_supported", lambda: True)
    saved_graph = load()
    assert type(saved_graph) is deepseek.TokenizersBackend
    assert saved_graph.encode(text) == [4, *ids]
    assert getattr(saved_graph, "_owned_decode", None) is None

    monkeypatch.setattr(deepseek, "saved_graph_supported", lambda: False)
    fallback = load()
    assert type(fallback) is not deepseek.TokenizersBackend
    assert fallback.encode(text) == [4, *ids]
