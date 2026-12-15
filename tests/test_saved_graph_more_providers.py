# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors

from gptqmodel.models.ports.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
from gptqmodel.models.ports.omniasr.tokenization_omniasr import TokenizersBackend as OmniASRTokenizer
from gptqmodel.utils.hf import load_hf_tokenizer, load_model_config
from gptqmodel_torch.tokenization import Tokenicer, saved_graph_encode
from gptqmodel_torch.tokenization.legacy_bert import BertTokenizer
from gptqmodel_torch.tokenization.owned_serialized import TokenizersBackend


@pytest.fixture(autouse=True)
def _build_immediately(monkeypatch):
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.0)


def _assert_native_encode(tokenizer, text):
    expected = list(tokenizer._tokenizer.encode(text, add_special_tokens=False).ids)
    assert tokenizer.encode(text, add_special_tokens=False) == expected
    assert saved_graph_encode._cache[tokenizer].graph is not None


def test_deepseek_release_bytelevel_uses_the_saved_graph(tmp_path):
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
    config = DeepseekV2Config(vocab_size=len(vocab), bos_token_id=4, eos_token_id=5, pad_token_id=5)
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

    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, local_files_only=True)

    _assert_native_encode(tokenizer, "hello" * 80)


def test_omniasr_tokenizer_uses_the_saved_graph(tmp_path):
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "ab": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend", "unk_token": "<unk>"}),
        encoding="utf-8",
    )

    tokenizer = Tokenicer.load_provider(OmniASRTokenizer, tmp_path)

    _assert_native_encode(tokenizer, "ab a " * 100)


def test_legacy_bert_tokenizer_uses_the_saved_graph(tmp_path):
    (tmp_path / "vocab.txt").write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "##s"]) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BertTokenizer"}),
        encoding="utf-8",
    )

    tokenizer = Tokenicer.load_provider(BertTokenizer, tmp_path)

    _assert_native_encode(tokenizer, "hello worlds " * 100)


def test_llama_bytelevel_tokenizer_adopts_the_owned_saved_graph(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "vocab_size": 8,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "pad_token_id": 0,
    }), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LlamaTokenizer",
        "unk_token": "<unk>",
        "bos_token": "<s>",
        "eos_token": "</s>",
    }), encoding="utf-8")
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "ab": 5, "Ġ": 6, "Ġa": 7}
    backend = Tokenizer(models.BPE(vocab, [("a", "b"), ("Ġ", "a")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(tmp_path / "tokenizer.json"))

    tokenizer = load_hf_tokenizer(
        str(tmp_path),
        model_config=load_model_config(str(tmp_path)),
        local_files_only=True,
    )

    assert type(tokenizer) is TokenizersBackend
    _assert_native_encode(tokenizer, "ab a" * 300)
