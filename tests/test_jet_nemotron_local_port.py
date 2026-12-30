# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fixture replay and independent invariants for the Jet-Nemotron local port."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from accelerator_gates import requires_nvidia_cuda
from safetensors.torch import load_file, save_file

from gptqmodel.models.definitions.jet_nemotron import JetNemotronQModel
from gptqmodel.models.ports.jet_nemotron import (
    JetNemotronCache,
    JetNemotronConfig,
    JetNemotronForCausalLM,
)
from gptqmodel.models.ports.jet_nemotron.checkpoint import release_names
from gptqmodel.models.ports.jet_nemotron.modeling_jet_nemotron import _bf16_state_mm
from gptqmodel.models.ports.runtime import GenerationConfig


FIXTURE = Path(__file__).parent / "fixtures/cleanroom/jet_nemotron"


def _fixture_config() -> JetNemotronConfig:
    return JetNemotronQModel.loader.load_config(FIXTURE)


def _tiny_config(**overrides):
    values = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "layer_types": ["jet", "attn", "swa"],
        "efficient_attention_config": {
            "jet": {
                "mode": "chunk",
                "conv_size": 4,
                "dconv_generator_reduction": 4,
                "dconv_implementation": "triton",
                "norm_eps": "1e-5",
                "num_heads": 4,
                "head_dim": 8,
                "expand_v": 2.0,
            },
            "swa": {"window_size": 4},
        },
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 64,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 2,
    }
    values.update(overrides)
    config = JetNemotronConfig(**values)
    config._attn_implementation = "eager"
    return config


def _assert_tol(actual, expected, atol):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0.0078125)


def _gpu_fixture_replay_available() -> bool:
    return (
        requires_nvidia_cuda()
        and torch.cuda.is_bf16_supported()
        and importlib.util.find_spec("flash_attn") is not None
    )


@pytest.mark.skipif(not _gpu_fixture_replay_available(), reason="fixture replay requires CUDA BF16 and FlashAttention 2")
def test_fixture_replay_matches_all_frozen_cases():
    config = _fixture_config()
    model = JetNemotronQModel.loader.load(
        FIXTURE / "weights.safetensors",
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        generation_config=GenerationConfig(),
    ).eval().cuda()
    inputs = {key: value.cuda() for key, value in load_file(FIXTURE / "inputs.safetensors").items()}
    expected = {key: value.cuda() for key, value in load_file(FIXTURE / "expected.safetensors").items()}
    ids, mask = inputs["ids"], inputs["mask"]

    with torch.inference_mode():
        short = model(input_ids=ids[:, :16], attention_mask=mask[:, :16], use_cache=True)
        short_cache = short.cache
        short_hidden = model.model(
            input_ids=ids[:, :16], attention_mask=mask[:, :16], use_cache=False
        ).last_hidden_state
        _assert_tol(short_hidden, expected["short.hidden"], 0.03125)
        _assert_tol(short.logits, expected["short.logits"], 0.015625)
        assert [short_cache.get_seq_length(i) for i in range(3)] == expected["short.lengths"].tolist()

        short_conv = short_cache.get_conv_state(0)
        short_rec = short_cache.get_recurrent_state(0)
        assert torch.equal(short_conv, expected["short.conv_state"])
        _assert_tol(short_rec, expected["short.recurrent_state"], 0.000244140625)
        for layer in (1, 2):
            cache_layer = short_cache.layers[layer]
            _assert_tol(cache_layer.keys, expected[f"short.{layer}.k"], 0.015625)
            _assert_tol(cache_layer.values, expected[f"short.{layer}.v"], 0.015625)

        decode_cache = copy.deepcopy(short_cache)
        decode = model(
            input_ids=ids[:, 16:17],
            attention_mask=mask[:, :17],
            cache=decode_cache,
            use_cache=True,
        )
        decode_hidden = model.model(
            input_ids=ids[:, 16:17],
            attention_mask=mask[:, :17],
            cache=copy.deepcopy(short_cache),
            use_cache=True,
        ).last_hidden_state
        _assert_tol(decode_hidden, expected["decode.hidden"], 0.03125)
        _assert_tol(decode.logits, expected["decode.logits"], 0.015625)
        assert [decode_cache.get_seq_length(i) for i in range(3)] == expected["decode.lengths"].tolist()
        assert torch.equal(decode_cache.get_conv_state(0), expected["decode.conv_state"])
        _assert_tol(decode_cache.get_recurrent_state(0), expected["decode.recurrent_state"], 0.000244140625)
        for layer in (1, 2):
            cache_layer = decode_cache.layers[layer]
            _assert_tol(cache_layer.keys, expected[f"decode.{layer}.k"], 0.015625)
            _assert_tol(cache_layer.values, expected[f"decode.{layer}.v"], 0.015625)
        assert decode_cache.layers[2].keys.shape[-2] == 16

        full = model(input_ids=ids[:, :17], attention_mask=mask[:, :17], use_cache=False)
        full_hidden = model.model(
            input_ids=ids[:, :17], attention_mask=mask[:, :17], use_cache=False
        ).last_hidden_state
        _assert_tol(full_hidden, expected["full.hidden"], 0.03125)
        _assert_tol(full.logits, expected["full.logits"], 0.015625)
        assert (decode.logits - full.logits[:, -1:]).abs().max().item() <= 0.015625

        chunk = model(input_ids=ids, attention_mask=mask, use_cache=True)
        chunk_cache = chunk.cache
        chunk_hidden = model.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        _assert_tol(chunk_hidden, expected["chunk.hidden"], 0.03125)
        _assert_tol(chunk.logits, expected["chunk.logits"], 0.015625)
        assert [chunk_cache.get_seq_length(i) for i in range(3)] == expected["chunk.lengths"].tolist()
        assert torch.equal(chunk_cache.get_conv_state(0), expected["chunk.conv_state"])
        _assert_tol(chunk_cache.get_recurrent_state(0), expected["chunk.recurrent_state"], 0.000244140625)
        for layer in (1, 2):
            cache_layer = chunk_cache.layers[layer]
            _assert_tol(cache_layer.keys, expected[f"chunk.{layer}.k"], 0.015625)

        padded_mask = mask[:, :16].clone()
        padded_mask[:, :3] = 0
        padded = model(input_ids=ids[:, :16], attention_mask=padded_mask, use_cache=False)
        _assert_tol(padded.logits[:, 3:], expected["padded.logits"][:, 3:], 0.015625)

        cached = model.generate(
            input_ids=ids[:, :16],
            attention_mask=mask[:, :16],
            max_new_tokens=4,
            do_sample=False,
            use_cache=True,
            pad_token_id=2,
            eos_token_id=2,
        )
        uncached = model.generate(
            input_ids=ids[:, :16],
            attention_mask=mask[:, :16],
            max_new_tokens=4,
            do_sample=False,
            use_cache=False,
            pad_token_id=2,
            eos_token_id=2,
        )
        assert torch.equal(cached, expected["cached"])
        assert torch.equal(uncached, expected["uncached"])


def test_config_release_defaults_and_validation():
    config = JetNemotronConfig()
    assert (config.vocab, config.hidden_size, config.intermediate_size) == (151936, 1536, 8960)
    assert (config.layers_hidden, config.attn_heads, config.key_value_heads) == (28, 12, 2)
    assert config.max_position_embeddings == 32768
    assert config.rope_parameters["rope_theta"] == 1000000.0
    assert config.layer_types == ["full_attention"] * 28

    config = _fixture_config()
    assert config.layer_types == ["linear_attention", "full_attention", "sliding_attention"]
    assert config.jet_value_head_dim == 256
    assert config.jet_value_dim == 1024
    assert config.sliding_window == 16
    assert config.to_dict()["layer_types"] == ["jet", "attn", "swa"]
    reloaded = JetNemotronConfig.from_dict(config.to_dict())
    assert reloaded.layer_types == config.layer_types
    assert reloaded.jet_value_dim == config.jet_value_dim
    assert reloaded.sliding_window == config.sliding_window

    base = {
        "vocab_size": 128,
        "hidden_size": 512,
        "intermediate_size": 512,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "layer_types": ["jet", "attn", "swa"],
        "efficient_attention_config": {
            "jet": {
                "mode": "chunk",
                "conv_size": 4,
                "dconv_generator_reduction": 8,
                "dconv_implementation": "triton",
                "norm_eps": "1e-5",
                "num_heads": 4,
                "head_dim": 96,
                "expand_v": 2.6666666667,
            },
            "swa": {"window_size": 16},
        },
    }
    fused = JetNemotronConfig(**{**base, "efficient_attention_config": {
        **base["efficient_attention_config"],
        "jet": {**base["efficient_attention_config"]["jet"], "mode": "fused_recurrent"},
    }})
    assert fused.jet_mode == "fused_recurrent"

    invalid = [
        {"layer_types": ["unknown"] * 3},
        {"layer_types": ["jet", "attn"]},
        {**base, "efficient_attention_config": {"swa": {"window_size": 16}}},
        {**base, "efficient_attention_config": {"jet": base["efficient_attention_config"]["jet"]}},
        {**base, "efficient_attention_config": {**base["efficient_attention_config"], "jet": {**base["efficient_attention_config"]["jet"], "mode": "bad"}}},
        {**base, "efficient_attention_config": {**base["efficient_attention_config"], "jet": {**base["efficient_attention_config"]["jet"], "dconv_implementation": "torch"}}},
        {**base, "efficient_attention_config": {**base["efficient_attention_config"], "jet": {**base["efficient_attention_config"]["jet"], "norm_eps": "not-a-decimal"}}},
        {**base, "efficient_attention_config": {**base["efficient_attention_config"], "jet": {**base["efficient_attention_config"]["jet"], "head_dim": 95}}},
        {**base, "efficient_attention_config": {**base["efficient_attention_config"], "jet": {**base["efficient_attention_config"]["jet"], "dconv_generator_reduction": 2048}}},
        {**base, "efficient_attention_config": {**base["efficient_attention_config"], "jet": {**base["efficient_attention_config"]["jet"], "value_dim": 1000}}},
        {**base, "hidden_act": "gelu"},
        {**base, "attention_dropout": 0.1},
        {**base, "rope_scaling": {"type": "linear", "factor": 2.0}},
        {**base, "rope_parameters": {"rope_type": "linear"}},
        {**base, "num_attention_heads": 3},
        {**base, "layer_types": ["__import__('os').system('true')"] * 3},
    ]
    for overrides in invalid:
        with pytest.raises((ValueError, TypeError)):
            JetNemotronConfig(**{**base, **overrides})

    # Absent layer_types is the released all-attention default.
    attention_only = JetNemotronConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    assert attention_only.layer_types == ["full_attention", "full_attention"]
    assert attention_only.sliding_window is None


def test_hostile_auto_map_is_ignored(tmp_path):
    marker = tmp_path / "EXECUTED"
    (tmp_path / "evil.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise RuntimeError('remote')\n"
    )
    config = _tiny_config().to_dict()
    config["auto_map"] = {
        "AutoConfig": "evil.Config",
        "AutoModel": "evil.Model",
        "AutoModelForCausalLM": "evil.Model",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = JetNemotronQModel.loader.load_config(tmp_path, trust_remote_code=False)
    assert type(loaded) is JetNemotronConfig
    assert not marker.exists()


def test_tokenizer_chat_rendering_special_tokens_and_unicode(tmp_path):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

    from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import PRETOKENIZE_REGEX

    chat = json.loads((FIXTURE / "chat.json").read_text())
    bytelevel = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)

    def byte_token(text):
        return "".join(piece for piece, _ in bytelevel.pre_tokenize_str(text))

    # The public payload has no tokenizer assets. Build a minimal Qwen2 BPE
    # vocabulary for the fixture tokens so the exact ID and template path can
    # be exercised without an external tokenizer download.
    token_texts = {
        "system": 8948,
        "\n": 198,
        "You": 2610,
        " are": 525,
        " a": 264,
        " helpful": 10950,
        " assistant": 17847,
        ".": 13,
        "user": 872,
        "Hello": 9707,
        ",": 11,
        " ": 220,
        "世界": 99489,
        "!": 0,
        "assistant": 77091,
    }
    target_tokens = {byte_token(text): token_id for text, token_id in token_texts.items()}
    special = {
        "<|endoftext|>": 151643,
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
    }
    vocab = {**special, **target_tokens}
    next_id = 200000
    for token in target_tokens:
        for char in token:
            if char not in vocab:
                vocab[char] = next_id
                next_id += 1
    merges = []
    seen = set()
    for token in target_tokens:
        prefix = token[0]
        for index in range(1, len(token)):
            combined = token[: index + 1]
            if combined not in vocab:
                vocab[combined] = next_id
                next_id += 1
            pair = (prefix, token[index])
            if pair not in seen:
                seen.add(pair)
                merges.append(pair)
            prefix = combined
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    for token in special:
        tokenizer.add_tokens([AddedToken(token, special=True)])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    template = (
        "{% if messages[0]['role'] != 'system' %}"
        "{% set messages = [{'role': 'system', 'content': 'You are a helpful assistant.'}] + messages %}"
        "{% endif %}"
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "bos_token": None,
                "add_bos_token": False,
                "chat_template": template,
            }
        )
    )
    loaded = JetNemotronQModel.loader.load_tokenizer(tmp_path)
    assert type(loaded).__module__ == "gptqmodel.models.ports.jet_nemotron.tokenization_jet_nemotron"
    assert loaded.bos_token is None
    assert loaded.eos_token == "<|endoftext|>"
    assert loaded.pad_token == "<|endoftext|>"
    rendered = loaded.apply_chat_template(
        chat["messages"], tokenize=False, add_generation_prompt=True
    )
    assert rendered == chat["rendered"]
    encoded = loaded.apply_chat_template(
        chat["messages"], tokenize=True, add_generation_prompt=True, return_dict=True
    )
    direct = loaded(rendered, add_special_tokens=False)
    assert encoded["input_ids"] == chat["input_ids"]
    assert encoded["attention_mask"] == chat["attention_mask"]
    assert encoded["input_ids"] == direct["input_ids"]
    assert encoded["attention_mask"] == direct["attention_mask"]
    assert all(value == 1 for value in encoded["attention_mask"])
    assert encoded["input_ids"][0] == special["<|im_start|>"]

    saved = tmp_path / "saved"
    loaded.save(saved)
    restored = JetNemotronQModel.loader.load_tokenizer(saved)
    assert restored.apply_chat_template(
        chat["messages"], tokenize=False, add_generation_prompt=True
    ) == rendered
    assert restored.apply_chat_template(
        chat["messages"], tokenize=True, add_generation_prompt=True, return_dict=True
    )["input_ids"] == chat["input_ids"]


def test_meta_inventory_matches_released_482_entry_digest():
    labels = ["jet"] * 28
    for index in (14, 19):
        labels[index] = "attn"
    for index in (20, 21):
        labels[index] = "swa"
    config = JetNemotronConfig(
        layer_types=labels,
        efficient_attention_config={
            "jet": {
                "mode": "chunk",
                "conv_size": 4,
                "dconv_generator_reduction": 8,
                "dconv_implementation": "triton",
                "norm_eps": "1e-5",
                "num_heads": 12,
                "head_dim": 96,
                "expand_v": 2.6666666667,
            },
            "swa": {"window_size": 1152},
        },
        max_position_embeddings=131072,
        bos_token_id=151643,
        eos_token_id=151643,
        pad_token_id=151643,
    )
    with torch.device("meta"):
        model = JetNemotronForCausalLM(config)
    released = release_names(config)
    inventory = {}
    for name, tensor in model.state_dict().items():
        if name == "lm_head.weight":
            continue
        source = released.get(name)
        if source is None:
            # Non-renamed runtime names share the released spelling.
            source = name
        inventory[source] = list(tensor.shape)
    assert len(inventory) == 482
    digest = hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == "b95be3db17ebc5548c8e01e7bd8edf312684361687c314c6f20d509d1ee3ac64"


def test_fp32_decay_sentinel_survives_half_precision_load(tmp_path):
    config = _tiny_config()
    model = JetNemotronForCausalLM(config)
    mixer = model.model.layers[0].self_attn
    sentinel_a = torch.tensor([-1.23456789, 0.987654321, 2.5, -3.25], dtype=torch.float32)
    sentinel_dt = torch.tensor([0.123456789, -0.5, 0.25, 1.75], dtype=torch.float32)
    with torch.no_grad():
        mixer.A_log.copy_(sentinel_a)
        mixer.dt_bias.copy_(sentinel_dt)
    assert mixer.A_log.dtype == torch.float32
    assert mixer.dt_bias.dtype == torch.float32
    state = {name: value.contiguous() for name, value in model.state_dict().items()}
    state.pop("lm_head.weight", None)
    model.config.save(tmp_path)
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})

    loaded = JetNemotronQModel.loader.load(
        tmp_path, dtype=torch.bfloat16, attn_implementation="eager"
    )
    loaded_mixer = loaded.model.layers[0].self_attn
    assert loaded_mixer.A_log.dtype == torch.float32
    assert loaded_mixer.dt_bias.dtype == torch.float32
    assert torch.equal(loaded_mixer.A_log, sentinel_a)
    assert torch.equal(loaded_mixer.dt_bias, sentinel_dt)


def test_tied_save_reload_and_untied_checkpoint(tmp_path):
    torch.manual_seed(17)
    config = _tiny_config()
    model = JetNemotronForCausalLM(config).eval()
    ids = torch.tensor([[2, 5, 7, 9]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
    saved = tmp_path / "tied"
    model.save(saved)
    tensors = load_file(saved / "model.safetensors")
    assert "lm_head.weight" not in tensors
    reloaded = JetNemotronQModel.loader.load(saved, attn_implementation="eager").eval()
    assert reloaded.lm_head.weight is reloaded.model.token_embedding.weight
    with torch.inference_mode():
        torch.testing.assert_close(reloaded(ids, use_cache=False).logits, expected, atol=0, rtol=0)

    untied_config = _tiny_config(tie_word_embeddings=False)
    untied = JetNemotronForCausalLM(untied_config).eval()
    assert untied.lm_head.weight is not untied.model.token_embedding.weight
    untied_dir = tmp_path / "untied"
    untied.save(untied_dir)
    assert "lm_head.weight" in load_file(untied_dir / "model.safetensors")
    restored = JetNemotronQModel.loader.load(untied_dir, attn_implementation="eager").eval()
    assert restored.lm_head.weight is not restored.model.token_embedding.weight


def test_missing_slots_initialize_from_config_and_embedding_replacement(tmp_path):
    torch.manual_seed(23)
    config = _tiny_config()
    model = JetNemotronForCausalLM(config).eval()
    state = {name: value.contiguous() for name, value in model.state_dict().items()}
    state.pop("lm_head.weight", None)
    for suffix in (
        "self_attn.A_log",
        "self_attn.dt_bias",
        "self_attn.norm.weight",
    ):
        state.pop(f"model.layers.0.{suffix}")
    model.config.save(tmp_path)
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})

    loaded = JetNemotronQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    mixer = loaded.model.layers[0].self_attn
    torch.testing.assert_close(
        mixer.A_log, torch.log(torch.arange(1, 5, dtype=torch.float32)), atol=0, rtol=0
    )
    torch.testing.assert_close(mixer.dt_bias, torch.ones(4, dtype=torch.float32), atol=0, rtol=0)
    torch.testing.assert_close(mixer.norm.weight, torch.ones(16, dtype=torch.float32), atol=0, rtol=0)

    original = loaded.get_input_embeddings()
    replacement = torch.nn.Embedding(config.vocab, config.hidden_size)
    with torch.no_grad():
        replacement.weight.copy_(torch.randn_like(replacement.weight))
    loaded.set_input_embeddings(replacement)
    assert loaded.get_input_embeddings() is replacement
    assert loaded.model.token_embedding is replacement

    calls = {"original": 0, "replacement": 0}
    handles = [
        original.register_forward_hook(lambda *_: calls.__setitem__("original", calls["original"] + 1)),
        replacement.register_forward_hook(
            lambda *_: calls.__setitem__("replacement", calls["replacement"] + 1)
        ),
    ]
    try:
        with torch.inference_mode():
            loaded(input_ids=torch.tensor([[2, 5, 7]]), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    assert calls == {"original": 0, "replacement": 1}


def test_strict_translated_load_reports_no_missing_or_unexpected_keys():
    config = _fixture_config()
    model, info = JetNemotronQModel.loader.load(
        FIXTURE / "weights.safetensors",
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        generation_config=GenerationConfig(),
        output_loading_info=True,
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert model.model.layers[0].self_attn.A_log.dtype == torch.float32


def test_causal_mask_window_rollover_and_isolated_requests():
    torch.manual_seed(31)
    config = _tiny_config()
    model = JetNemotronForCausalLM(config).eval()
    ids = torch.tensor([[3, 5, 7, 11, 13, 17, 19, 23, 29, 31]])
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        first = model(input_ids=ids, attention_mask=mask, use_cache=False)
        changed_ids = ids.clone()
        changed_ids[0, 7] = 61
        changed = model(input_ids=changed_ids, attention_mask=mask, use_cache=False)
        torch.testing.assert_close(first.logits[:, :7], changed.logits[:, :7], atol=0, rtol=0)
        assert not torch.equal(first.logits[:, 7:], changed.logits[:, 7:])

        prefixed = model(input_ids=ids[:, :8], attention_mask=mask[:, :8], use_cache=True)
        cache = prefixed.cache
        assert cache.layers[0].conv_states[0].shape[-1] == 4
        assert cache.layers[0].recurrent_states[0].shape == (1, 4, 8, 16)
        assert cache.layers[2].keys.shape[-2] == 4
        assert [cache.get_seq_length(i) for i in range(3)] == [8, 8, 8]

        decoded = model(
            input_ids=ids[:, 8:9],
            attention_mask=mask[:, :9],
            cache=cache,
            use_cache=True,
        )
        full = model(input_ids=ids[:, :9], attention_mask=mask[:, :9], use_cache=False)
        torch.testing.assert_close(decoded.logits, full.logits[:, -1:], atol=0.03125, rtol=0.0078125)
        assert cache.layers[2].keys.shape[-2] == 4
        assert [cache.get_seq_length(i) for i in range(3)] == [9, 9, 9]

        other = torch.tensor([[2, 4, 6, 8]])
        first_other = model(input_ids=other, attention_mask=torch.ones_like(other), use_cache=False)
        repeated = model(input_ids=other, attention_mask=torch.ones_like(other), use_cache=False)
        torch.testing.assert_close(first_other.logits, repeated.logits, atol=0, rtol=0)
        again = model(input_ids=ids, attention_mask=mask, use_cache=False)
        torch.testing.assert_close(first.logits, again.logits, atol=0, rtol=0)


@pytest.mark.parametrize("window", [1, 4])
def test_generation_retains_only_compact_window(window):
    config = _tiny_config()
    config.sliding_window = window
    model = JetNemotronForCausalLM(config).eval()
    ids = torch.arange(3, 23).unsqueeze(0)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=ids, max_new_tokens=3, eos_token_id=None,
            return_dict_in_generate=True, use_cache=True,
        )
        direct = model(generated.sequences[:, :-1], use_cache=True)

    for cache in (direct.cache, generated.cache):
        layer = cache.layers[2]
        for actual, expected in zip(
            (layer.keys, layer.values), (direct.cache.layers[2].keys, direct.cache.layers[2].values), strict=True
        ):
            assert actual.size(-2) == window
            assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
            torch.testing.assert_close(actual, expected)


def test_static_generation_matches_dynamic_on_left_padded_prompt():
    torch.manual_seed(38)
    model = JetNemotronForCausalLM(_tiny_config()).eval()
    ids = torch.tensor([[2, 2, 3, 5, 7, 11, 13, 17, 19], [2, 3, 5, 7, 11, 13, 17, 19, 23]])
    kwargs = {
        "attention_mask": ids.ne(2),
        "max_new_tokens": 4,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    dynamic = model.generate(ids, **kwargs)
    static = model.generate(ids, cache_implementation="static", **kwargs)

    torch.testing.assert_close(static.sequences, dynamic.sequences)
    for actual, expected in zip(static.logits, dynamic.logits, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("cache_source", ["direct", "generation"])
def test_hybrid_cache_rolls_back_multiple_tokens(cache_source):
    torch.manual_seed(39)
    model = JetNemotronForCausalLM(_tiny_config()).eval()
    ids = torch.arange(3, 16).unsqueeze(0)
    with torch.inference_mode():
        if cache_source == "generation":
            generated = model.generate(
                input_ids=ids[:, :8], max_new_tokens=1, return_dict_in_generate=True, use_cache=True
            )
            cache = generated.cache
        else:
            cache = model(ids[:, :8], use_cache=True).cache

        # Verify a three-token proposal, retaining the first token only.
        cache.activate_past_recording(recurrent_states_to_keep=3)
        model(ids[:, 8:11], cache=cache, use_cache=True)
        cache.crop(-2)
        reference = model(ids[:, :9], use_cache=True).cache
        assert [cache.get_seq_length(i) for i in range(3)] == [9, 9, 9]
        torch.testing.assert_close(cache.get_conv_state(0), reference.get_conv_state(0))
        torch.testing.assert_close(cache.get_recurrent_state(0), reference.get_recurrent_state(0))
        torch.testing.assert_close(cache.layers[2].keys, reference.layers[2].keys)
        torch.testing.assert_close(cache.layers[2].values, reference.layers[2].values)

        actual = model(ids[:, 11:], cache=cache, use_cache=True)
        expected = model(torch.cat((ids[:, :9], ids[:, 11:]), dim=1), use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits[:, -2:], atol=1e-5, rtol=1e-5)


def test_recording_cache_continues_after_one_token_prefill():
    model = JetNemotronForCausalLM(_tiny_config()).eval()
    ids = torch.tensor([[3, 5, 7]])
    cache = JetNemotronCache(model.config)
    cache.activate_past_recording(recurrent_states_to_keep=2)

    with torch.inference_mode():
        model(ids[:, :1], cache=cache, use_cache=True)
        actual = model(ids[:, 1:], cache=cache, use_cache=True)
        expected = model(ids, use_cache=False)

    torch.testing.assert_close(actual.logits, expected.logits[:, 1:])


def test_recurrent_loss_backward_with_padding():
    torch.manual_seed(41)
    model = JetNemotronForCausalLM(_tiny_config()).train()
    ids = torch.tensor([[2, 5, 7, 11], [13, 17, 19, 23]])
    mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    output = model(ids, attention_mask=mask, labels=ids.masked_fill(~mask.bool(), -100), use_cache=False)
    output.loss.backward()

    mixer = model.model.layers[0].self_attn
    for projection in (mixer.q, mixer.k, mixer.v, mixer.gate):
        grad = projection.weight.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_chunk_state_product_preserves_gradients_after_inference():
    torch.manual_seed(43)
    left = torch.randn(2, 1, 16, 24, device="cuda", requires_grad=True)
    right = torch.randn(1, 3, 24, 40, device="cuda", requires_grad=True)
    with torch.no_grad():
        native = _bf16_state_mm(left, right)
    reference = left.bfloat16().float() @ right.bfloat16().float()
    torch.testing.assert_close(native, reference, atol=1e-5, rtol=1e-5)
    expected = torch.autograd.grad(reference.square().mean(), (left, right))
    actual = torch.autograd.grad(_bf16_state_mm(left, right).square().mean(), (left, right))
    for grad, reference_grad in zip(actual, expected, strict=True):
        torch.testing.assert_close(grad, reference_grad)


def test_fused_recurrent_and_padded_long_prompt_paths():
    torch.manual_seed(37)
    ids = torch.randint(0, 64, (1, 70))
    all_valid = torch.ones_like(ids)
    padded = all_valid.clone()
    padded[:, :3] = 0
    cases = (("chunk", all_valid), ("chunk", padded), ("fused_recurrent", padded))
    for mode, attention_mask in cases:
        config = _tiny_config()
        config.jet_mode = mode
        model = JetNemotronForCausalLM(config).eval()
        with torch.inference_mode():
            output = model(
                input_ids=ids, attention_mask=attention_mask, use_cache=True
            )
        assert output.logits.shape == (1, 70, 64)
        assert torch.isfinite(output.logits).all()
        assert [output.cache.get_seq_length(i) for i in range(3)] == [70, 70, 70]
        assert output.cache.layers[2].keys.shape[-2] == 4

    ids = torch.randint(0, 64, (1, 71))
    mask = torch.ones_like(ids)
    model = JetNemotronForCausalLM(_tiny_config()).eval()
    with torch.inference_mode():
        prefill = model(input_ids=ids[:, :70], attention_mask=mask[:, :70], use_cache=True)
        cache = prefill.cache
        decoded = model(
            input_ids=ids[:, 70:71],
            attention_mask=mask[:, :71],
            cache=cache,
            use_cache=True,
        )
        full = model(input_ids=ids, attention_mask=mask, use_cache=False)
        torch.testing.assert_close(
            decoded.logits, full.logits[:, -1:], atol=0.01, rtol=0.01
        )
        assert [cache.get_seq_length(i) for i in range(3)] == [71, 71, 71]
        assert cache.layers[2].keys.shape[-2] == 4


def test_greedy_eos_termination_and_request_reset():
    torch.manual_seed(47)
    config = _tiny_config()
    model = JetNemotronForCausalLM(config).eval()
    ids = torch.tensor([[2, 5, 7, 9]])
    with torch.inference_mode():
        first = model.generate(
            input_ids=ids, max_new_tokens=1, do_sample=False, use_cache=True, pad_token_id=2
        )
        assert first.shape[1] == ids.shape[1] + 1
        next_token = int(first[0, -1])
        stopped = model.generate(
            input_ids=ids,
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
            pad_token_id=2,
            eos_token_id=next_token,
        )
        assert stopped.shape[1] == ids.shape[1] + 1
        repeated = model.generate(
            input_ids=ids, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=2
        )
        again = model.generate(
            input_ids=ids, max_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=2
        )
    assert torch.equal(repeated, again)


def test_input_contract_selection_and_loss():
    torch.manual_seed(41)
    config = _tiny_config()
    model = JetNemotronForCausalLM(config).eval()
    ids = torch.tensor([[2, 5, 7, 9]])
    embeds = model.get_input_embeddings()(ids)
    with pytest.raises(ValueError, match="exactly one"):
        model(input_ids=ids, inputs_embeds=embeds)
    with pytest.raises(ValueError, match="exactly one"):
        model()
    with torch.inference_mode():
        by_ids = model(input_ids=ids, use_cache=False)
        by_embeds = model(inputs_embeds=embeds, use_cache=False)
        torch.testing.assert_close(by_ids.logits, by_embeds.logits, atol=0, rtol=0)

        all_logits = model(input_ids=ids, logits_to_keep=0, use_cache=False).logits
        suffix = model(input_ids=ids, logits_to_keep=2, use_cache=False).logits
        selected = model(input_ids=ids, logits_to_keep=torch.tensor([1, 3]), use_cache=False).logits
        torch.testing.assert_close(suffix, all_logits[:, -2:], atol=0.01, rtol=0.01)
        torch.testing.assert_close(selected, all_logits[:, [1, 3]], atol=0.01, rtol=0.01)

        labels = torch.tensor([[-100, 5, 7, 9]])
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        assert loss.ndim == 0 and torch.isfinite(loss)
        expected = torch.nn.functional.cross_entropy(
            all_logits.float().view(-1, config.vocab),
            torch.tensor([5, 7, 9, -100]),
            ignore_index=-100,
        )
        torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA")
def test_chunk_state_product_strided_history_matches_wide_dot():
    torch.manual_seed(61)
    history = torch.randn((1, 8, 4, 16, 128), device="cuda")[:, :, 1]
    state = torch.randn((1, 8, 128, 128), device="cuda")
    expected = (history.bfloat16().double() @ state.bfloat16().double()).float()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        actual = _bf16_state_mm(history, state)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
