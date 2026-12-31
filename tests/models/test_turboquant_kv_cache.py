# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Public ``GPTQModel`` integration for the TurboQuant KV cache.

The tiny Llama port is loaded twice from one checkpoint: once dense and once
with ``kv``.  That keeps the weights identical and isolates the cache
policy in the comparison.
"""

# GPU=-1

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import DynamicCache, GenerationConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import (
    DtypeConfig,
    GPTQModel,
    KVBitsConfig,
    KVCacheConfig,
    LeapQuantConfig,
    PlacementConfig,
    TurboQuantConfig,
)
from gptqmodel.utils.turboquant import TurboQuantDynamicCache, make_turboquant_cache


_DEFAULT_KV = TurboQuantConfig(bits=KVBitsConfig(4, 3))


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
    dense = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    quant = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), kv=KVCacheConfig(quant=_DEFAULT_KV))
    return dense, quant


@pytest.fixture(scope="module")
def bias_source(tmp_path_factory):
    root = tmp_path_factory.mktemp("turboquant_tiny_bias")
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
        attention_bias=True,
    )
    model = LlamaForCausalLM(config)
    # A large per-channel key bias is the case this cache has to survive; make
    # it dominate the projected keys instead of relying on random init noise.
    for layer in model.model.layers:
        bias = layer.self_attn.k_proj.bias
        bias.data.copy_(torch.linspace(-4.0, 4.0, bias.numel()))
    model.save_pretrained(root)
    _tokenizer().save_pretrained(root)
    return str(root)


@pytest.fixture(scope="module")
def bias_models(bias_source):
    dense = GPTQModel.load(bias_source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    quant = GPTQModel.load(bias_source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), kv=KVCacheConfig(quant=_DEFAULT_KV))
    return dense, quant


@pytest.fixture(autouse=True)
def _restore_policy(loaded_models):
    quant = loaded_models[1]
    quant.state_quant = None
    quant._runtime_generate = None
    quant.configure_kv(KVCacheConfig(quant=_DEFAULT_KV))
    yield
    quant.state_quant = None
    quant._runtime_generate = None
    quant.configure_kv(KVCacheConfig(quant=_DEFAULT_KV))


def _ids(seed=3, batch=2, length=7):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 32, (batch, length), generator=generator)


def test_load_enables_runtime_policy(loaded_models):
    _, quant = loaded_models
    assert quant.kv_config.quant == _DEFAULT_KV
    assert isinstance(quant.kv_config.quant, TurboQuantConfig)


@pytest.mark.parametrize(("device", "key_bits", "value_bits"), [
    ("cpu", 2, 2), ("cpu", 3, 3), ("cpu", 4, 4), ("cpu", 4, 2),
    pytest.param("cuda", 4, 2, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_sealkv_generate_across_seal_boundary(source, loaded_models, device, key_bits, value_bits):
    from gptqmodel import KVBitsConfig, SealKVConfig

    model = GPTQModel.load(source, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float32), kv=KVCacheConfig(quant=SealKVConfig(bits=KVBitsConfig(key_bits, value_bits))))
    ids = _ids(batch=1, length=384)
    output = model.generate(ids.to(device), min_new_tokens=3, max_new_tokens=3, return_dict_in_generate=True)
    dense, _ = loaded_models
    baseline = dense.generate(ids, min_new_tokens=3, max_new_tokens=3)
    torch.testing.assert_close(output.sequences[:, :385].cpu(), baseline[:, :385])
    cache = output.cache
    assert cache.get_seq_length() == 386
    assert output.sequences.shape == (1, 387)
    for layer in cache.layers:
        sink, block, tail = layer._chunks
        assert sink["k"].shape[-2] == 128
        assert tail["k"].shape[-2] == 242
        for name, bits in (("k", key_bits), ("v", value_bits)):
            assert block[name + "_codes"].shape == (1, 2, 16, 32 * bits // 8)


def test_load_rejects_combined_policy(source):
    with pytest.raises(ValueError, match="cannot be combined"):
        GPTQModel.load(
            source,
            placement=PlacementConfig(device="cpu"),
            dtypes=DtypeConfig(compute=torch.float32),
            kv=KVCacheConfig(quant=_DEFAULT_KV),
            state=LeapQuantConfig(bits=8),
        )


def test_cache_logits_match_dense(loaded_models):
    dense, quant = loaded_models
    ids = _ids()
    with torch.no_grad():
        dense_output = dense.model(
            ids,
            cache=DynamicCache(config=dense.model.config),
            use_cache=True,
        )
        quant_cache = make_turboquant_cache(quant.model.config, quant.kv_config.quant)
        quant_output = quant.model(ids, cache=quant_cache, use_cache=True)
    assert isinstance(quant_output.cache, TurboQuantDynamicCache)
    assert quant_output.cache.get_seq_length() == ids.shape[1]
    difference = (dense_output.logits - quant_output.logits).abs()
    assert float(difference.max()) < 0.5
    assert float(difference.mean()) < 0.05


def test_attention_bias_model_uses_a_frozen_key_mean(bias_models):
    dense, quant = bias_models
    ids = _ids(seed=11, batch=1, length=32)
    centered_cache = make_turboquant_cache(
        quant.model.config,
        TurboQuantConfig(bits=KVBitsConfig(4, 4), center_keys=True),
    )
    plain_cache = make_turboquant_cache(
        quant.model.config,
        TurboQuantConfig(bits=KVBitsConfig(4, 4), center_keys=False),
    )
    with torch.no_grad():
        dense_output = dense.model(
            ids,
            cache=DynamicCache(config=dense.model.config),
            use_cache=True,
        )
        centered = quant.model(
            ids,
            cache=centered_cache,
            use_cache=True,
        )
        plain = quant.model(
            ids,
            cache=plain_cache,
            use_cache=True,
        )

    centered_error = (dense_output.logits - centered.logits).abs()
    assert centered_cache.layers[0]._mu_k is not None
    assert plain_cache.layers[0]._mu_k is None
    assert torch.isfinite(centered.logits).all()
    assert torch.isfinite(plain.logits).all()
    assert float(centered_error.mean()) < 0.05
    assert float(centered_error.max()) < 0.5

    centered_tokens = quant.generate(
        inputs=ids,
        max_new_tokens=4,
        do_sample=False,
    )
    assert centered_tokens.shape == (1, ids.shape[1] + 4)
    assert torch.isfinite(centered_tokens).all()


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


@pytest.mark.parametrize("option_source", ["keyword", "call_config", "model_config"])
def test_generate_with_explicit_dynamic_cache_implementation(loaded_models, monkeypatch, option_source):
    _, quant = loaded_models
    options = {}
    generation_config = GenerationConfig(cache_implementation="dynamic")
    model_default = "dynamic" if option_source == "model_config" else "static"
    monkeypatch.setattr(quant.model.generation_config, "cache_implementation", model_default)
    if option_source == "keyword":
        options["cache_implementation"] = "dynamic"
    elif option_source == "call_config":
        options["generation_config"] = generation_config
    ids = _ids(batch=1)
    for name in (None, "cache"):
        cache = make_turboquant_cache(quant.model.config, quant.kv_config.quant)
        extra = {name: cache} if name else {}
        output = quant.generate(
            ids, max_new_tokens=2, return_dict_in_generate=True, **options, **extra
        )
        assert isinstance(output.cache, TurboQuantDynamicCache)
        assert output.cache.get_seq_length() == output.sequences.shape[1] - 1
        if extra:
            assert output.cache is cache
    assert generation_config.cache_implementation == "dynamic"
    assert quant.model.generation_config.cache_implementation == model_default


def test_generate_honors_inherited_use_cache(loaded_models, monkeypatch):
    _, quant = loaded_models
    monkeypatch.setattr(quant.model.generation_config, "use_cache", False)
    ids = _ids(batch=1)
    output = quant.generate(
        ids, generation_config=GenerationConfig(max_new_tokens=2, return_dict_in_generate=True)
    )
    assert output.cache is None
    output = quant.generate(ids, max_new_tokens=2, return_dict_in_generate=True, use_cache=True)
    assert isinstance(output.cache, TurboQuantDynamicCache)


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("cache_implementation", "static", "dynamic cache"),
        ("prompt_lookup_num_tokens", 2, "prompt_lookup_num_tokens"),
        ("assistant_early_exit", 1, "assistant_early_exit"),
        ("use_mtp", True, "use_mtp"),
    ],
)
def test_generate_rejects_inherited_unsupported_options(loaded_models, monkeypatch, name, value, match):
    _, quant = loaded_models
    monkeypatch.setattr(quant.model.generation_config, name, value)
    cache = make_turboquant_cache(quant.model.config, quant.kv_config.quant)
    with pytest.raises(ValueError, match=match):
        quant.generate(_ids(batch=1), max_new_tokens=2, cache=cache)
    assert cache.get_seq_length() == 0


def test_generate_rejects_custom_generation_before_calling_it(loaded_models):
    _, quant = loaded_models

    def custom_generate(*args, **kwargs):
        pytest.fail("custom generation bypassed the TurboQuant policy")

    with pytest.raises(ValueError, match="custom_generate"):
        quant.generate(_ids(batch=1), max_new_tokens=2, custom_generate=custom_generate)


def test_generate_rejects_unsupported_paths(loaded_models):
    _, quant = loaded_models
    ids = _ids(seed=9, batch=1, length=4)

    with pytest.raises(ValueError, match="TurboQuantDynamicCache"):
        quant.generate(
            inputs=ids,
            max_new_tokens=2,
            cache=DynamicCache(config=quant.model.config),
        )
    mismatched = make_turboquant_cache(
        quant.model.config, TurboQuantConfig(bits=KVBitsConfig(3, 2))
    )
    with pytest.raises(ValueError, match="does not match"):
        quant.generate(inputs=ids, max_new_tokens=2, cache=mismatched)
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

    quant.configure_kv(None)
    assert quant.kv_config is None
    quant.generate(inputs=ids, max_new_tokens=2, do_sample=False)

    quant.configure_kv(KVCacheConfig(quant=_DEFAULT_KV))
    assert quant.kv_config.quant == _DEFAULT_KV

    with pytest.raises(ValueError, match="cannot be combined"):
        quant.enable_state_quant(LeapQuantConfig(bits=8))
    assert quant.state_quant is None
    quant.state_quant = LeapQuantConfig(bits=8)
    with pytest.raises(ValueError, match="cannot be combined"):
        quant.configure_kv(KVCacheConfig(quant=_DEFAULT_KV))


def test_runtime_generate_guard(loaded_models):
    _, quant = loaded_models
    ids = _ids(seed=13, batch=1, length=4)
    quant.configure_kv(KVCacheConfig(quant=_DEFAULT_KV))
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
            quant.configure_kv(KVCacheConfig(quant=_DEFAULT_KV))
    finally:
        config.layer_types = original_layer_types
        if original_sliding_window is not None:
            config.sliding_window = original_sliding_window
        elif hasattr(config, "sliding_window"):
            try:
                del config.sliding_window
            except AttributeError:
                config.sliding_window = None


def test_enable_rejects_nonstandard_cache_model(loaded_models, monkeypatch):
    # Ports with their own generation cache, such as Brumby, use this capability.
    _, quant = loaded_models
    monkeypatch.setattr(quant.model, "_supports_default_dynamic_cache", lambda: False)
    with pytest.raises(ValueError, match="standard dynamic cache"):
        quant.configure_kv(KVCacheConfig(quant=_DEFAULT_KV))


def test_benchmark_times_completed_decode(loaded_models, monkeypatch):
    from scripts import benchmark_turboquant_kv as benchmark

    _, quant = loaded_models
    device = quant.model.device
    events = []
    times = iter((1.0, 2.0))

    def synchronize(target):
        assert target == device
        events.append("sync")

    def clock():
        events.append("clock")
        return next(times)

    monkeypatch.setattr(benchmark, "torch_sync", synchronize, raising=False)
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(perf_counter=clock))
    steps = 3
    throughput = benchmark._decode_throughput(quant.model, _ids(batch=1), steps, quant.kv_config.quant)
    assert events == ["sync", "clock", "sync", "clock"]
    assert throughput == steps


def test_generate_beam_search_retains_packed_cache(loaded_models):
    _, quant = loaded_models
    output = quant.generate(
        _ids(batch=1), max_new_tokens=3, num_beams=3, return_dict_in_generate=True
    )
    assert output.sequences.shape[0] == 1
    assert isinstance(output.cache, TurboQuantDynamicCache)
    assert output.cache.batch_size == 3
    assert output.cache.get_seq_length() >= 7


def test_paged_generation_and_batching_share_policy(source):
    from gptqmodel import RadixConfig, SealKVConfig

    policy = KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig(max_pages=5),
                           quant=SealKVConfig(bits=KVBitsConfig(4, 3)))
    model = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), kv=policy)
    ids = torch.tensor([[4, 5, 6], [4, 5, 7]])
    options = {"max_new_tokens": 3, "eos_token_id": None}
    generated = model.generate(ids, **options)
    assert generated.shape == (2, 6)
    masked = model.generate({"input_ids": ids, "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]])}, **options)
    assert torch.equal(masked[:1, 3:], model.generate(ids[:1, 1:], **options)[:, 2:])
    with pytest.raises(ValueError, match="left-padding"):
        model.generate(ids, attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]), **options)
    result = model.generate_batch(ids.tolist(), **options)
    assert [item.generated_tokens for item in result.values()] == generated[:, 3:].tolist()
    with model.continuous_batcher() as worker:
        assert list(worker.submit(ids[0].tolist(), max_new_tokens=3).result()) == generated[0, 3:].tolist()
    assert model.kv_config == policy
    dense = model.generate(ids, kv=KVCacheConfig(), **options)
    assert torch.equal(dense, model.generate(ids, kv=KVCacheConfig(backend="static"), **options))
    assert model.kv_config == policy
    with pytest.raises(ValueError, match="greedy"):
        model.generate(ids, do_sample=True, **options)
    with pytest.raises(ValueError, match="Unsupported"):
        model.generate(ids, temperature=0.5, **options)


@pytest.mark.parametrize("invalid", [True, False, _DEFAULT_KV])
def test_load_rejects_unwrapped_kv(source, invalid):
    with pytest.raises(TypeError, match="KVCacheConfig"):
        GPTQModel.load(source, placement=PlacementConfig(device="cpu"), kv=invalid)
