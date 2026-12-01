# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Public ``GPTQModel`` integration for the TurboQuant KV cache.

The tiny Llama port is loaded twice from one checkpoint: once dense and once
with ``kv_quant``.  That keeps the weights identical and isolates the cache
policy in the comparison.
"""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import GPTQModel, LeapQuantConfig, TurboQuantConfig
from gptqmodel.utils.turboquant import TurboQuantDynamicCache, make_turboquant_cache


_DEFAULT_KV = TurboQuantConfig(key_bits=4, value_bits=3)


def _tokenizer():
    words = ["[UNK]", "[PAD]", "<s>", "</s>"] + [f"w{index}" for index in range(28)]
    inner = Tokenizer(
        models.WordLevel(vocab={word: index for index, word in enumerate(words)}, unk_token="[UNK]")
    )
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=inner,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="<s>",
        eos_token="</s>",
    )


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("turboquant_tiny")
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=1,
    )
    LlamaForCausalLM(config).save_pretrained(root)
    _tokenizer().save_pretrained(root)
    return str(root)


@pytest.fixture(scope="module")
def loaded_models(source):
    dense = GPTQModel.load(source, device="cpu", dtype=torch.float32)
    quant = GPTQModel.load(source, device="cpu", dtype=torch.float32, kv_quant=_DEFAULT_KV)
    return dense, quant


@pytest.fixture(autouse=True)
def _restore_policy(loaded_models):
    quant = loaded_models[1]
    quant.kv_quant = _DEFAULT_KV
    quant.state_quant = None
    quant._runtime_generate = None
    yield
    quant.kv_quant = _DEFAULT_KV
    quant.state_quant = None
    quant._runtime_generate = None


def _ids(seed=3, batch=2, length=7):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 32, (batch, length), generator=generator)


def test_load_enables_runtime_policy(loaded_models):
    _, quant = loaded_models
    assert quant.kv_quant == _DEFAULT_KV
    assert isinstance(quant.kv_quant, TurboQuantConfig)


def test_load_rejects_combined_policy(source):
    with pytest.raises(ValueError, match="cannot be combined"):
        GPTQModel.load(
            source,
            device="cpu",
            dtype=torch.float32,
            kv_quant=_DEFAULT_KV,
            state_quant=LeapQuantConfig(bits=8),
        )


def test_cache_logits_match_dense(loaded_models):
    dense, quant = loaded_models
    ids = _ids()
    with torch.no_grad():
        dense_output = dense.model(
            ids,
            past_key_values=DynamicCache(config=dense.model.config),
            use_cache=True,
        )
        quant_cache = make_turboquant_cache(quant.model.config, quant.kv_quant)
        quant_output = quant.model(ids, past_key_values=quant_cache, use_cache=True)
    assert isinstance(quant_output.past_key_values, TurboQuantDynamicCache)
    assert quant_output.past_key_values.get_seq_length() == ids.shape[1]
    difference = (dense_output.logits - quant_output.logits).abs()
    assert float(difference.max()) < 0.5
    assert float(difference.mean()) < 0.05


def test_generate_matches_dense_greedy(loaded_models):
    dense, quant = loaded_models
    ids = _ids(seed=5)
    dense_tokens = dense.generate(inputs=ids, max_new_tokens=5, do_sample=False)
    quant_tokens = quant.generate(inputs=ids, max_new_tokens=5, do_sample=False)
    assert torch.equal(dense_tokens, quant_tokens)


def test_generate_input_forms_and_no_cache(loaded_models):
    _, quant = loaded_models
    ids = _ids(seed=7, batch=1, length=5)
    mask = torch.ones_like(ids)

    mapping_tokens = quant.generate(
        inputs={"input_ids": ids, "attention_mask": mask},
        max_new_tokens=3,
        do_sample=False,
    )
    assert mapping_tokens.shape[0] == 1

    text_tokens = quant.generate("w1 w2 w3", max_new_tokens=2, do_sample=False)
    assert text_tokens.ndim == 2

    no_cache_tokens = quant.generate(
        inputs=ids, max_new_tokens=3, do_sample=False, use_cache=False
    )
    assert no_cache_tokens.shape[1] == ids.shape[1] + 3


def test_generate_rejects_unsupported_paths(loaded_models):
    _, quant = loaded_models
    ids = _ids(seed=9, batch=1, length=4)

    with pytest.raises(ValueError, match="TurboQuantDynamicCache"):
        quant.generate(
            inputs=ids,
            max_new_tokens=2,
            past_key_values=DynamicCache(config=quant.model.config),
        )
    mismatched = make_turboquant_cache(
        quant.model.config, TurboQuantConfig(key_bits=3, value_bits=2)
    )
    with pytest.raises(ValueError, match="does not match"):
        quant.generate(inputs=ids, max_new_tokens=2, past_key_values=mismatched)
    with pytest.raises(ValueError, match="dynamic cache"):
        quant.generate(inputs=ids, max_new_tokens=2, cache_implementation="static")
    with pytest.raises(ValueError, match="compiled or"):
        quant.generate(inputs=ids, max_new_tokens=2, compile_config=object())
    with pytest.raises(ValueError, match="assistant_model"):
        quant.generate(inputs=ids, max_new_tokens=2, assistant_model=object())
    with pytest.raises(ValueError, match="prompt_lookup_num_tokens"):
        quant.generate(inputs=ids, max_new_tokens=2, prompt_lookup_num_tokens=4)


def test_toggle_and_combined_policy_guards(loaded_models):
    _, quant = loaded_models
    ids = _ids(seed=11, batch=1, length=4)

    quant.enable_kv_quant(None)
    assert quant.kv_quant is None
    quant.generate(inputs=ids, max_new_tokens=2, do_sample=False)

    quant.enable_kv_quant(_DEFAULT_KV)
    assert quant.kv_quant == _DEFAULT_KV

    quant.state_quant = LeapQuantConfig(bits=8)
    with pytest.raises(ValueError, match="cannot be combined"):
        quant.enable_kv_quant(_DEFAULT_KV)


def test_runtime_generate_guard(loaded_models):
    _, quant = loaded_models
    ids = _ids(seed=13, batch=1, length=4)
    quant.kv_quant = _DEFAULT_KV
    quant._runtime_generate = lambda model, **kwargs: None
    with pytest.raises(ValueError, match="runtime generation"):
        quant.generate(inputs=ids, max_new_tokens=2)


def test_enable_rejects_sliding_window_layout(loaded_models):
    _, quant = loaded_models
    config = quant.model.config
    original_layer_types = getattr(config, "layer_types", None)
    original_sliding_window = getattr(config, "sliding_window", None)
    try:
        config.layer_types = ["sliding_attention"] * config.num_hidden_layers
        config.sliding_window = 8
        with pytest.raises(ValueError, match="sliding-window"):
            quant.enable_kv_quant(_DEFAULT_KV)
    finally:
        config.layer_types = original_layer_types
        if original_sliding_window is not None:
            config.sliding_window = original_sliding_window
        elif hasattr(config, "sliding_window"):
            try:
                del config.sliding_window
            except AttributeError:
                config.sliding_window = None
