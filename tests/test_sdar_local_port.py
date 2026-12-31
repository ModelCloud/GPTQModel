# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SDAR local port: config, equations, cache, block generation, tokenizer and loading."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.sdar import SDARQModel
from gptqmodel.models.ports.qwen.tokenization_qwen2 import Qwen2Tokenizer
from gptqmodel.models.ports.runtime import DynamicCache, StaticCache
from gptqmodel.models.ports.sdar import SDARConfig, SDARForCausalLM, filter_scores
from gptqmodel.models.ports.sdar.modeling_sdar import _grouped_attn
from gptqmodel.weight_loader import safe_open


FIXTURE = Path(__file__).resolve().parent / "fixtures/cleanroom/sdar"
RELEASE = Path(__file__).resolve().parent / "fixtures/ports/sdar/release"
CHECKPOINT_SHAPES_SHA256 = "d92ffd3717c69f43dc0093099f9381cc401da8d029aeea1ca875e40f09a847d5"
ATTN_DEVICES = (
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires an accelerator"
    )),
)


def tiny_config(**kwargs):
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    values.update(kwargs)
    return SDARConfig(**values)


def tiny_model(**kwargs):
    torch.manual_seed(783)
    return SDARForCausalLM(tiny_config(**kwargs)).eval()


def runtime_to_released(name):
    name = name.replace(".post_attn_layernorm.", ".post_attention_layernorm.")
    if name.startswith("model.token_embedding."):
        return name.replace("model.token_embedding.", "model.embed_tokens.", 1)
    if name.startswith("model.final_layernorm."):
        return name.replace("model.final_layernorm.", "model.norm.", 1)
    for old, new in (
        (".self_attn.q.", ".self_attn.q_proj."),
        (".self_attn.k.", ".self_attn.k_proj."),
        (".self_attn.v.", ".self_attn.v_proj."),
        (".self_attn.out.", ".self_attn.o_proj."),
        (".mlp.gate.", ".mlp.gate_proj."),
        (".mlp.up.", ".mlp.up_proj."),
        (".mlp.down.", ".mlp.down_proj."),
    ):
        name = name.replace(old, new)
    return name


def prepare_checkpoint(path, *, weights_source=FIXTURE / "weights.safetensors"):
    path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIXTURE / "config.json", path / "config.json")
    shutil.copy2(weights_source, path / "model.safetensors")
    return path


def write_tiny_tokenizer(path):
    vocabulary = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "hello": 3,
        "Ġworld": 4,
        "w": 5,
        "1": 6,
        "2": 7,
    }
    tokenizer = Qwen2Tokenizer(
        vocab=vocabulary,
        merges=[],
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<pad>",
    )
    tokenizer.save(path)


def block_mask(length, block_size):
    positions = torch.arange(length)
    blocks = positions // block_size
    visible = blocks[:, None] >= blocks[None, :]
    return visible.unsqueeze(0).unsqueeze(0)


def test_config_normalization_and_validation():
    config = SDARConfig.load(FIXTURE)
    assert config.model_type == "sdar"
    assert config.vocab == config.vocab_size == 128
    assert config.hidden_size == 256
    assert config.intermediate_size == 512
    assert config.layers_hidden == config.num_hidden_layers == 2
    assert config.attn_heads == config.num_attention_heads == 2
    assert config.kv_heads == config.num_key_value_heads == 1
    assert config.head_dim == 128
    assert config.rms_norm_eps == 1e-6
    assert config.rope_theta == 1e6
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 1e6}
    assert config.layer_types == ["full_attention", "full_attention"]
    assert config.dtype == torch.bfloat16
    assert config.use_sliding_window is False
    assert config.sliding_window is None
    assert config.max_window_layers == 28
    assert config.fuse_cross_entropy is True
    assert config.tie_word_embeddings is False
    assert config.pad_token_id == 151643

    released = SDARConfig.load(RELEASE)
    assert (released.vocab, released.hidden_size, released.intermediate_size) == (151936, 2048, 6144)
    assert (released.layers_hidden, released.attn_heads, released.kv_heads) == (28, 16, 8)
    assert released.head_dim == 128 and released.rope_theta == 1e6
    assert released.bos_token_id == released.eos_token_id == released.pad_token_id == 151643
    serialized = released.to_dict()
    assert serialized["dtype"] == "bfloat16"
    assert serialized["rope_parameters"]["rope_type"] == "default"

    defaults = SDARConfig()
    assert (defaults.vocab, defaults.hidden_size, defaults.intermediate_size) == (151936, 4096, 22016)
    assert (defaults.layers_hidden, defaults.attn_heads, defaults.kv_heads) == (32, 32, 32)
    assert defaults.head_dim == 128 and defaults.sliding_window == 4096
    assert defaults.layer_types == ["full_attention"] * 32
    assert defaults.rope_parameters == {"rope_type": "default", "rope_theta": 10000.0}

    inferred = SDARConfig(num_key_value_heads=None, num_attention_heads=4)
    assert inferred.kv_heads == 4
    assert SDARConfig(rope_scaling={"type": "default", "rope_theta": 5000}).rope_theta == 5000

    with pytest.raises(ValueError):
        SDARConfig(rope_scaling={"type": "linear", "factor": 2.0})
    with pytest.raises(ValueError):
        SDARConfig(rope_parameters={"rope_type": "dynamic", "rope_theta": 10000})
    with pytest.raises(ValueError):
        SDARConfig(use_sliding_window=True)
    with pytest.raises(ValueError):
        SDARConfig(layer_types=["sliding_attention", "full_attention"], num_hidden_layers=2)
    with pytest.raises(ValueError):
        SDARConfig(layer_types=["full_attention"], num_hidden_layers=2)
    with pytest.raises(ValueError):
        SDARConfig(num_attention_heads=3, num_key_value_heads=2)
    with pytest.raises(ValueError):
        SDARConfig(head_dim=7)
    with pytest.raises(ValueError):
        SDARConfig(hidden_act="gelu")




def test_released_inventory_digest_and_shapes():
    config = SDARConfig.load(RELEASE)
    with torch.device("meta"):
        model = SDARForCausalLM(config)
    released = {
        runtime_to_released(name): list(tensor.shape)
        for name, tensor in model.state_dict().items()
    }
    assert len(released) == 311
    assert released["model.embed_tokens.weight"] == [151936, 2048]
    assert released["lm_head.weight"] == [151936, 2048]
    assert released["model.norm.weight"] == [2048]
    for layer in (0, 27):
        prefix = f"model.layers.{layer}."
        assert released[prefix + "input_layernorm.weight"] == [2048]
        assert released[prefix + "post_attention_layernorm.weight"] == [2048]
        assert released[prefix + "self_attn.q_proj.weight"] == [2048, 2048]
        assert released[prefix + "mlp.down_proj.weight"] == [2048, 6144]
    canonical = json.dumps(dict(sorted(released.items())), separators=(",", ":"))
    assert hashlib.sha256(canonical.encode()).hexdigest() == CHECKPOINT_SHAPES_SHA256


def test_strict_load_canonical_roundtrip_and_sentinels(tmp_path):
    source = prepare_checkpoint(tmp_path / "source")
    model, info = SDARQModel.loader.load(str(source), output_loading_info=True)
    assert type(model) is SDARForCausalLM
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    with safe_open(str(source / "model.safetensors"), framework="pt") as handle:
        released = {key: handle.get_tensor(key) for key in handle.keys()}
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, released[runtime_to_released(name)]), name
    assert model.model.layers[0].self_attn.q_norm.weight.shape == (128,)
    assert model.model.layers[0].self_attn.k_norm.weight.shape == (128,)

    exported = tmp_path / "exported"
    model.save(exported)
    with safe_open(str(exported / "model.safetensors"), framework="pt") as handle:
        exported_keys = set(handle.keys())
    required = {
        "model.token_embedding.weight",
        "model.final_layernorm.weight",
        "model.layers.0.self_attn.q.weight",
        "model.layers.0.mlp.gate.weight",
        "lm_head.weight",
    }
    assert required <= exported_keys
    for forbidden in ("model.norm.", "embed_tokens", "q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"):
        assert not any(forbidden in key for key in exported_keys), forbidden
    reloaded, info = SDARQModel.loader.load(str(exported), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for name, tensor in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], tensor), name

    missing = tmp_path / "missing"
    missing.mkdir()
    shutil.copy2(source / "config.json", missing / "config.json")
    from safetensors.torch import load_file, save_file

    weights = load_file(source / "model.safetensors")
    weights.pop("model.norm.weight")
    save_file(weights, missing / "model.safetensors")
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig

    with pytest.raises((ValueError, RuntimeError, KeyError)):
        GPTQModel.load(str(missing), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float32))


def test_initialization_embedding_replacement_and_nodes():
    model = tiny_model()
    assert model.get_input_embeddings() is model.model.token_embedding
    assert model.get_output_embeddings() is model.lm_head
    assert model.get_decoder() is model.model
    norm = model.model.layers[0].input_layernorm
    assert torch.equal(norm.weight, torch.ones_like(norm.weight))
    assert torch.equal(model.model.final_layernorm.weight, torch.ones_like(model.model.final_layernorm.weight))
    assert model.model.rotary_emb.inv_freq.dtype == torch.bfloat16
    expected_inv = (1.0 / (1e6 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8))).to(torch.bfloat16)
    assert torch.equal(model.model.rotary_emb.inv_freq, expected_inv)
    assert torch.count_nonzero(model.model.token_embedding.weight[0]) == 0
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter).all(), name
    assert model.model.layers[0].self_attn.q.weight.std() > 0

    assert model.model.node_path == ".text"
    assert model.model.token_embedding.node_path == ".text.token_embedding"
    assert model.model.layers[0].node_path == ".text.layer.0"
    assert model.model.layers[0].self_attn.node_name == "self_attn"
    assert model.model.layers[0].self_attn.node_path == ".text.layer.0.self_attn"
    assert model.model.layers[0].mlp.gate.node_path == ".text.layer.0.mlp.gate"
    assert model.model.final_layernorm.node_path == ".text.final_layernorm"
    assert model.lm_head.node_path == ".text.lm_head"

    old_embedding = model.model.token_embedding
    replacement = nn.Embedding(32, 16, padding_idx=0)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert replacement.node_name == old_embedding.node_name
    assert replacement.node_path == old_embedding.node_path

    old_head = model.lm_head
    new_head = nn.Linear(16, 32, bias=False)
    model.set_output_embeddings(new_head)
    assert model.get_output_embeddings() is new_head
    assert new_head.node_name == old_head.node_name
    assert new_head.node_path == old_head.node_path


def test_forward_mask_cache_and_position_semantics():
    model = tiny_model()
    ids = torch.tensor([[1, 4, 7, 9]])
    embeds = model.model.token_embedding(ids)
    visible = block_mask(4, 2)
    with torch.inference_mode():
        with pytest.raises(ValueError, match="attention_mask"):
            model(ids)
        with pytest.raises(ValueError):
            model(input_ids=ids, inputs_embeds=embeds, attention_mask=visible)
        with pytest.raises(ValueError):
            model(attention_mask=visible)
        with pytest.raises(ValueError):
            model(ids, attention_mask=torch.ones(1, 1, 4, 5, dtype=torch.bool))
        with pytest.raises(ValueError):
            model(ids, attention_mask=torch.ones(1, 1, 3, 4, dtype=torch.bool))

        logits = model(ids, attention_mask=visible, position_ids=torch.arange(4).unsqueeze(0), use_cache=False).logits
        assert logits.shape == (1, 4, 32)
        assert model(ids, attention_mask=visible, use_cache=False).cache is None
        assert torch.equal(
            logits,
            model(ids, attention_mask=visible, position_ids=torch.arange(4).unsqueeze(0)).logits,
        )
        assert torch.equal(
            logits,
            model(ids, attention_mask=visible.int(), position_ids=torch.arange(4).unsqueeze(0)).logits,
        )
        assert torch.equal(
            logits,
            model(inputs_embeds=embeds, attention_mask=visible, position_ids=torch.arange(4).unsqueeze(0)).logits,
        )
        for mask in (visible[0, 0], visible[0], visible[0, 0].unsqueeze(0), visible[0, 0].unsqueeze(0).unsqueeze(0)):
            assert torch.equal(
                logits,
                model(ids, attention_mask=mask, position_ids=torch.arange(4).unsqueeze(0)).logits,
            )
        assert torch.equal(
            logits,
            model(ids, attention_mask=visible, position_ids=torch.arange(4).unsqueeze(0), use_cache=True).logits,
        )
        outputs = model(ids, attention_mask=visible, position_ids=torch.arange(4).unsqueeze(0), use_cache=True)
        assert outputs.cache is not None and outputs.cache.get_seq_length() == 0

        prefix = DynamicCache()
        model.model(
            ids,
            attention_mask=visible,
            position_ids=torch.arange(0, 4).unsqueeze(0),
            cache=prefix,
            use_cache=True,
            store_kv=True,
        )
        assert prefix.get_seq_length() == 4
        before = [(layer.keys.clone(), layer.values.clone()) for layer in prefix.layers]
        suffix = torch.tensor([[10, 12, 14, 16]])
        suffix_mask = torch.ones(1, 1, 4, 8, dtype=torch.bool)
        outputs = model(
            suffix,
            attention_mask=suffix_mask,
            position_ids=torch.arange(0, 4).unsqueeze(0),
            cache=prefix,
            use_cache=True,
        )
        assert outputs.cache.get_seq_length() == 4
        for layer, (keys, values) in zip(prefix.layers, before, strict=True):
            assert torch.equal(layer.keys, keys) and torch.equal(layer.values, values)
        default_positions = model(suffix, attention_mask=suffix_mask, cache=prefix, use_cache=True).logits
        explicit_positions = model(
            suffix, attention_mask=suffix_mask, position_ids=torch.arange(4, 8).unsqueeze(0),
            cache=prefix, use_cache=True,
        ).logits
        shifted_positions = model(
            suffix, attention_mask=suffix_mask, position_ids=torch.arange(0, 4).unsqueeze(0),
            cache=prefix, use_cache=True,
        ).logits
        assert torch.equal(default_positions, explicit_positions)
        assert not torch.equal(default_positions, shifted_positions)

        stored = model(
            suffix,
            attention_mask=suffix_mask,
            position_ids=torch.arange(0, 4).unsqueeze(0),
            cache=prefix,
            use_cache=True,
            store_kv=True,
        )
        assert stored.cache.get_seq_length() == 8


def test_visibility_mask_broadcasts_across_batch():
    model = tiny_model()
    ids = torch.tensor([[1, 4, 7, 9], [2, 5, 8, 10]])
    positions = torch.arange(4).unsqueeze(0).expand(2, -1)
    visible = block_mask(4, 2)
    explicit = visible.expand(2, -1, -1, -1)
    with torch.inference_mode():
        expected = model(
            ids, attention_mask=explicit, position_ids=positions, use_cache=False
        ).logits
        for mask in (visible, visible.squeeze(0), visible[0, 0]):
            actual = model(
                ids, attention_mask=mask, position_ids=positions, use_cache=False
            ).logits
            assert torch.equal(actual, expected), mask.shape

        all_visible = torch.ones(2, 1, 4, 4, dtype=torch.bool)
        expected_all = model(
            ids, attention_mask=all_visible, position_ids=positions, use_cache=False
        ).logits
        broadcast_all = model(
            ids,
            attention_mask=torch.ones(4, dtype=torch.bool),
            position_ids=positions,
            use_cache=False,
        ).logits
        assert torch.equal(broadcast_all, expected_all)

        key_mask = torch.tensor([[True, False, True, True]])
        expected_keys = model(
            ids, attention_mask=key_mask[:, None, None, :], use_cache=False
        ).logits
        assert torch.equal(model(ids, attention_mask=key_mask, use_cache=False).logits, expected_keys)
        with pytest.raises(ValueError, match="0/1 visibility"):
            model(ids, attention_mask=torch.tensor([0.0, float("-inf"), 0.0, 0.0]), use_cache=False)


@pytest.mark.parametrize("device", ATTN_DEVICES)
@torch.inference_mode()
def test_head_specific_visibility_matches_dense_attention(device):
    generator = torch.Generator(device=device).manual_seed(31)
    query = torch.randn(2, 4, 5, 8, device=device, generator=generator)
    key = torch.randn(2, 2, 7, 8, device=device, generator=generator)
    value = torch.randn(2, 2, 7, 8, device=device, generator=generator)
    visible = torch.ones(2, 5, 4, 7, dtype=torch.bool, device=device).transpose(1, 2)
    visible[0, 1, ::2, 1] = False
    visible[1, 2, 1::2, 0] = False
    visible[1, 3, 2, :] = False

    keys = key.double().repeat_interleave(2, dim=1)
    values = value.double().repeat_interleave(2, dim=1)
    scores = query.double() @ keys.transpose(-2, -1) / (8 ** 0.5)
    weights = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1).nan_to_num()
    expected = (weights @ values).to(query.dtype)

    torch.testing.assert_close(_grouped_attn(query, key, value, visible), expected)


@pytest.mark.parametrize("device", ATTN_DEVICES)
@torch.inference_mode()
def test_dense_cache_reads_only_committed_positions(device):
    model = tiny_model().to(device)
    cache = StaticCache(config=model.config, max_cache_len=12)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]], device=device)
    visible = block_mask(8, 4).to(device)
    dense = model(ids, attention_mask=visible, use_cache=False).logits[:, 4:]

    model(ids[:, :4], attention_mask=visible[..., :4, :4], cache=cache, store_kv=True)
    assert cache.get_seq_length() == 4
    before = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
    kwargs = {"attention_mask": visible[..., 4:, :], "cache": cache}
    trial = model(ids[:, 4:], **kwargs).logits
    torch.testing.assert_close(trial, dense)
    assert cache.get_seq_length() == 4
    for layer, (keys, values) in zip(cache.layers, before, strict=True):
        assert torch.equal(layer.keys, keys)
        assert torch.equal(layer.values, values)

    committed = model(ids[:, 4:], store_kv=True, **kwargs).logits
    torch.testing.assert_close(committed, dense)
    assert cache.get_seq_length() == 8
    for layer, (keys, values) in zip(cache.layers, before, strict=True):
        assert torch.equal(layer.keys[..., :4, :], keys[..., :4, :])
        assert torch.equal(layer.values[..., :4, :], values[..., :4, :])

    with pytest.raises(ValueError, match="static KV cache capacity"):
        model(ids, attention_mask=torch.ones(16, dtype=torch.bool, device=device), cache=cache, store_kv=True)
    assert all(layer.get_seq_length() == 8 for layer in cache.layers)


@torch.inference_mode()
def test_lm_forward_returns_requested_hidden_states():
    model = tiny_model()
    ids = torch.tensor([[1, 4, 7, 9]])
    kwargs = {"attention_mask": block_mask(4, 2), "use_cache": False}
    decoder = model.model(ids, output_hidden_states=True, **kwargs)
    output = model(ids, output_hidden_states=True, **kwargs)
    assert len(output.hidden_states) == len(model.model.layers) + 1
    for actual, expected in zip(output.hidden_states, decoder.hidden_states, strict=True):
        assert torch.equal(actual, expected)
    assert model(ids, **kwargs).hidden_states is None


def test_block_visibility_is_bidirectional_within_a_block_and_forward_across_blocks():
    model = tiny_model()
    ids = torch.arange(16).unsqueeze(0) % 32
    visible = block_mask(16, 8)
    positions = torch.arange(16).unsqueeze(0)
    with torch.inference_mode():
        base = model(ids, attention_mask=visible, position_ids=positions, use_cache=False).logits

        later = ids.clone()
        later[0, 8] = 20
        moved = model(later, attention_mask=visible, position_ids=positions, use_cache=False).logits
        assert torch.equal(moved[:, :8], base[:, :8])
        assert not torch.equal(moved[:, 8:], base[:, 8:])

        earlier = ids.clone()
        earlier[0, 7] = 20
        moved = model(earlier, attention_mask=visible, position_ids=positions, use_cache=False).logits
        assert not torch.equal(moved[:, :8], base[:, :8])


def test_filter_scores():
    scores = torch.tensor([[[4.0, 3.0, 2.0, 1.0]]], dtype=torch.float32)
    actual = filter_scores(scores, temperature=1.0, top_k=3, top_p=0.8)
    expected = torch.tensor([[[4.0, 3.0, float("-inf"), float("-inf")]]])
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
    assert torch.equal(filter_scores(scores), scores)
    tied = torch.tensor([[[4.0, 4.0, 1.0]]], dtype=torch.float32)
    assert torch.equal(filter_scores(tied, top_k=1), torch.tensor([[[4.0, 4.0, float("-inf")]]]))
    top_p = filter_scores(tied, top_p=0.4)
    assert top_p[0, 0, 0] == 4.0 and top_p[0, 0, 1] == float("-inf")
    with pytest.raises(ValueError):
        filter_scores(scores, temperature=0.0)
    with pytest.raises(ValueError):
        filter_scores(scores, top_p=0.0)
    with pytest.raises(ValueError):
        filter_scores(scores, top_p=1.5)
    with pytest.raises(ValueError):
        filter_scores(scores, top_k=-1)


def test_released_tokenizer_chat_and_literal_cases():
    tokenizer = Qwen2Tokenizer.load(str(RELEASE))
    chat = json.loads((FIXTURE / "chat.json").read_text())
    messages = [{"role": "user", "content": "Hi"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert text in chat
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True
    )
    assert encoded["input_ids"] == chat[text]["input_ids"]
    assert encoded["attention_mask"] == chat[text]["attention_mask"]
    for literal in ("<|MASK|>", "<MASK>"):
        assert tokenizer.encode(literal, add_special_tokens=False) == chat[literal]["input_ids"]
        encoded = tokenizer(literal, add_special_tokens=False)
        assert encoded["attention_mask"] == chat[literal]["attention_mask"]
    loaded = SDARQModel.loader.load_tokenizer(str(RELEASE))
    assert isinstance(loaded, Qwen2Tokenizer)
    assert loaded.encode("<MASK>", add_special_tokens=False) == [33274, 7384, 29]


def test_generation_validation_and_partial_blocks():
    model = tiny_model()
    prompt = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]])
    mask_id = 31
    with pytest.raises(ValueError):
        model.generate(prompt, strategy="bogus", mask_token_id=mask_id)
    with pytest.raises(ValueError):
        model.generate(prompt, strategy="entropy", mask_token_id=mask_id)
    with pytest.raises(ValueError):
        model.generate(prompt, block_size=0, mask_token_id=mask_id)
    with pytest.raises(ValueError):
        model.generate(prompt, rounds=0, mask_token_id=mask_id)
    with pytest.raises(ValueError):
        model.generate(prompt, temperature=0.0, mask_token_id=mask_id)
    with pytest.raises(ValueError):
        model.generate(prompt, top_p=1.5, mask_token_id=mask_id)
    with pytest.raises(ValueError):
        model.generate(prompt, mask_token_id=32)
    with pytest.raises(ValueError):
        model.generate(torch.tensor([[1, 2], [3, 4]]), mask_token_id=mask_id)
    with pytest.raises(ValueError):
        model.generate(torch.tensor([[1, 2, 3]], dtype=torch.long), mask_token_id=mask_id,
                       attention_mask=torch.tensor([[1, 0, 1]]))

    torch.manual_seed(391)
    partial = model.generate(
        prompt,
        max_new_tokens=4,
        block_size=8,
        rounds=8,
        mask_token_id=mask_id,
        strategy="sequential",
        top_k=1,
        top_p=1.0,
        temperature=1.0,
        use_cache=True,
    )
    assert partial.shape == (1, 16)
    assert torch.equal(partial[:, :12], prompt)
    assert partial.min() >= 0 and partial.max() < 32

    torch.manual_seed(391)
    full = model.generate(
        prompt,
        max_new_tokens=4,
        block_size=8,
        rounds=8,
        mask_token_id=mask_id,
        strategy="sequential",
        top_k=1,
        top_p=1.0,
        temperature=1.0,
        use_cache=False,
    )
    assert full.shape == (1, 16)
    assert torch.equal(full[:, :12], prompt)
    assert torch.equal(partial, full)

    short_prompt = prompt[:, :8]
    torch.manual_seed(391)
    baseline = model.generate(
        short_prompt,
        max_new_tokens=8,
        block_size=8,
        rounds=8,
        mask_token_id=mask_id,
        strategy="sequential",
        top_k=1,
        top_p=1.0,
    )
    assert baseline.shape == (1, 16)
    stop_id = int(baseline[0, 8])
    torch.manual_seed(391)
    stopped = model.generate(
        short_prompt,
        max_new_tokens=16,
        block_size=8,
        rounds=8,
        mask_token_id=mask_id,
        strategy="sequential",
        top_k=1,
        top_p=1.0,
        stop_token_ids=[stop_id],
    )
    assert stopped.shape == (1, 24)
    assert torch.equal(stopped[:, :16], baseline)
    assert torch.equal(stopped[:, 16:], torch.full((1, 8), mask_id))


def test_gptqmodel_generate_accepts_tensor_and_tokenized_prompt(tmp_path):
    from gptqmodel import BACKEND, CompileConfig, GPTQModel, PlacementConfig

    tiny_model().save(tmp_path)
    write_tiny_tokenizer(tmp_path)
    wrapper = GPTQModel.load(str(tmp_path), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    text = "hello world"
    prompt = wrapper.tokenizer(text, return_tensors="pt")
    options = {"max_new_tokens": 2, "block_size": 2, "mask_token_id": 31, "top_k": 1}
    torch.manual_seed(31)
    expected = wrapper.model.generate(prompt["input_ids"], **options)
    for inputs in (prompt["input_ids"], prompt["input_ids"].int(), prompt, text):
        torch.manual_seed(31)
        assert torch.equal(wrapper.generate(inputs, **options), expected)
    wrapper.model.config.return_dict = False
    torch.manual_seed(31)
    actual = wrapper.generate(input_ids=prompt["input_ids"], compile=CompileConfig(enabled=False), **options)
    assert torch.equal(actual, expected)


def test_gptqmodel_continuous_dispatch_rejects_sdar():
    wrapper = SDARQModel(model=tiny_model(), quantized=False, quantization=None)
    with pytest.raises(ValueError, match="has no supported generative decoding head"):
        wrapper.continuous_dispatch()


@torch.inference_mode()
def test_calibration_keeps_block_boundaries_for_left_padding():
    from gptqmodel.utils.attn_mask import normalize_seq_mask

    model = tiny_model()
    wrapper = SDARQModel(model=model, quantized=False, quantization=None)
    ids = torch.arange(3, 12).unsqueeze(0)
    mask = torch.ones_like(ids)
    example = {"input_ids": ids, "attention_mask": mask}
    padded_ids = torch.cat((torch.zeros(1, 2, dtype=ids.dtype), ids), dim=-1)
    padded_mask = (padded_ids != 0).long()
    padded = {"input_ids": padded_ids, "attention_mask": padded_mask}
    expected = wrapper.run_input_capture(example, use_cache=False, data_device=torch.device("cpu")).logits
    actual = wrapper.run_input_capture(padded, use_cache=False, data_device=torch.device("cpu")).logits
    torch.testing.assert_close(actual[:, 2:], expected)
    padding_only = torch.zeros_like(mask)
    for keep in (padded_mask, padding_only):
        visibility = wrapper._block_visibility(keep)
        assert torch.equal(normalize_seq_mask(visibility), keep.bool())


@pytest.mark.parametrize("keep", [2, torch.tensor([3, 1, 0, 2])])
def test_loss_selects_matching_label_positions(keep):
    model = tiny_model()
    ids = torch.tensor([[1, 4, 7, 9]])
    labels = torch.tensor([[4, 7, 9, -100]])
    with torch.inference_mode():
        output = model(ids, attention_mask=block_mask(4, 2), labels=labels, logits_to_keep=keep)
    targets = labels[:, -keep:] if isinstance(keep, int) else labels[:, keep]
    expected = torch.nn.functional.cross_entropy(output.logits.float().reshape(-1, 32), targets.flatten())
    assert torch.equal(output.loss, expected)


def test_loss_logits_to_keep_and_generation_strategies():
    import torch.nn.functional as F

    model = tiny_model()
    ids = torch.tensor([[1, 4, 7, 9]])
    mask = block_mask(4, 2)
    positions = torch.arange(4).unsqueeze(0)
    labels = torch.tensor([[4, 7, 9, -100]])
    with torch.inference_mode():
        output = model(
            ids, attention_mask=mask, position_ids=positions, labels=labels, use_cache=False
        )
        expected = F.cross_entropy(
            output.logits.float().reshape(-1, 32),
            labels.reshape(-1),
            ignore_index=-100,
        )
        assert torch.equal(output.loss, expected)
        assert output.loss is not None and output.loss.ndim == 0
        with pytest.raises(ValueError):
            model(
                ids, attention_mask=mask, position_ids=positions,
                use_cache=False, logits_to_keep=-1,
            )

        prompt = torch.tensor([[3, 4, 5, 6]])
        torch.manual_seed(17)
        static = model.generate(
            prompt,
            max_new_tokens=4,
            block_size=4,
            rounds=4,
            mask_token_id=31,
            strategy="static",
            top_k=2,
            top_p=0.9,
            temperature=0.8,
        )
        assert static.shape == (1, 8)
        assert torch.equal(static[:, :4], prompt)
        assert int(static.min()) >= 0 and int(static.max()) < 32

        torch.manual_seed(17)
        dynamic = model.generate(
            prompt,
            max_new_tokens=4,
            block_size=4,
            rounds=4,
            mask_token_id=31,
            strategy="dynamic",
            confidence_threshold=0.5,
            top_k=2,
            top_p=0.9,
            temperature=0.8,
        )
        assert dynamic.shape == (1, 8)
        assert torch.equal(dynamic[:, :4], prompt)


def test_awq_plain_quantization_without_folds(tmp_path):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig

    source = tmp_path / "awq-source"
    tiny_model().save(source)
    write_tiny_tokenizer(source)
    settings = AWQConfig(
        bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), fallback=None
    )
    wrapper = GPTQModel.load(
        str(source), quantization=settings, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16)
    )
    before = {
        name: tensor.clone()
        for name, tensor in wrapper.model.state_dict().items()
        if not (name.startswith("model.layers.") and name.endswith(".weight"))
        or name.endswith(("input_layernorm.weight", "post_attn_layernorm.weight",
                          "self_attn.q_norm.weight", "self_attn.k_norm.weight"))
    }
    calibration = [
        {"input_ids": [3, 4, 5, 6, 7, 8, 9, 10], "attention_mask": [1] * 8},
        {"input_ids": [4, 5, 6, 7, 8, 9, 10, 11], "attention_mask": [1] * 8},
    ]
    wrapper.quantize(
        CalibrationConfig(dataset=calibration, concat_size=None, min_length=1, batch_size=1),
        backend=BACKEND.TORCH,
    )
    packed = {
        name for name, module in wrapper.model.named_modules()
        if isinstance(module, AwqTorchLinear)
    }
    expected = {
        f"model.layers.{layer}.{projection}"
        for layer in range(2)
        for projection in (
            "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
            "mlp.gate", "mlp.up", "mlp.down",
        )
    }
    assert packed == expected
    state = wrapper.model.state_dict()
    for name, value in before.items():
        assert torch.equal(state[name], value), name
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]])
    with torch.inference_mode():
        logits = wrapper.model(
            ids, attention_mask=block_mask(8, 4), position_ids=torch.arange(8).unsqueeze(0),
            use_cache=False,
        ).logits
    assert torch.isfinite(logits).all()
    destination = tmp_path / "awq-packed"
    wrapper.save(str(destination))
    restored = GPTQModel.load(
        str(destination), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )
    assert {
        name for name, module in restored.model.named_modules()
        if isinstance(module, AwqTorchLinear)
    } == expected
    with torch.inference_mode():
        actual = restored.model(
            ids, attention_mask=block_mask(8, 4), position_ids=torch.arange(8).unsqueeze(0),
            use_cache=False,
        ).logits
    torch.testing.assert_close(actual, logits, atol=0.01, rtol=0.01)


def test_sdar_loads_without_transformers(tmp_path):
    source = tmp_path / "no-transformers-source"
    tiny_model().save(source)
    write_tiny_tokenizer(source)
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import torch
        from gptqmodel import BACKEND, GPTQModel
        from gptqmodel.models.ports.qwen.tokenization_qwen2 import Qwen2Tokenizer
        from gptqmodel.models.ports.sdar import SDARForCausalLM

        loaded = GPTQModel.load(
            sys.argv[1], device="cpu", backend=BACKEND.TORCH, dtype=torch.float32
        )
        assert type(loaded.model) is SDARForCausalLM
        assert isinstance(loaded.tokenizer, Qwen2Tokenizer)
        ids = torch.tensor([[3, 4, 5, 6]])
        mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
        for row in range(4):
            for column in range(4):
                mask[0, 0, row, column] = row // 2 >= column // 2
        with torch.inference_mode():
            logits = loaded.model(
                ids,
                attention_mask=mask,
                position_ids=torch.arange(4).unsqueeze(0),
                use_cache=False,
            ).logits
        assert logits.shape == (1, 4, 32)
        assert torch.isfinite(logits).all()
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_SDAR_OK")
        """
    )
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(root), env.get("PYTHONPATH", "")) if part
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(source)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    assert "WITHOUT_TRANSFORMERS_SDAR_OK" in completed.stdout


def test_gptq_load_hostile_auto_map_and_tiny_quantization(tmp_path):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig, QuantizeConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear

    source = tmp_path / "source"
    tiny_model().save(source)
    write_tiny_tokenizer(source)
    marker = source / "CHECKPOINT_PYTHON_EXECUTED"
    (source / "checkpoint_python.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        "raise RuntimeError('checkpoint python imported')\n"
    )
    config = json.loads((source / "config.json").read_text())
    config["auto_map"] = {
        "AutoConfig": "checkpoint_python.SDARConfig",
        "AutoModel": "checkpoint_python.SDARModel",
        "AutoModelForCausalLM": "checkpoint_python.SDARForCausalLM",
    }
    (source / "config.json").write_text(json.dumps(config))
    tokenizer_config = json.loads((source / "tokenizer_config.json").read_text())
    tokenizer_config["auto_map"] = {"AutoTokenizer": ["checkpoint_python.Qwen2Tokenizer", None]}
    (source / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))

    loaded = GPTQModel.load(str(source), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float32))
    assert type(loaded.model) is SDARForCausalLM
    assert not marker.exists()
    assert loaded.tokenizer.encode("w1 w2", add_special_tokens=False) == [5, 6, 5, 7]
    ids = torch.tensor([[4, 5, 6, 7]])
    mask = block_mask(4, 2)
    with torch.inference_mode():
        logits = loaded.model(ids, attention_mask=mask, position_ids=torch.arange(4).unsqueeze(0), use_cache=False).logits
    assert logits.shape == (1, 4, 32)

    settings = QuantizeConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), desc_act=False, offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(str(source), quantization=settings, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    expected_linears = {
        name for name, module in wrapper.model.named_modules()
        if isinstance(module, nn.Linear) and name.startswith("model.layers.")
    }
    calibration = [
        {"input_ids": [3, 4, 5, 6, 7, 8, 9, 10], "attention_mask": [1] * 8},
        {"input_ids": [4, 5, 6, 7, 8, 9, 10, 11], "attention_mask": [1] * 8},
    ]
    wrapper.quantize(
        CalibrationConfig(dataset=calibration, concat_size=None, min_length=1, batch_size=1),
        backend=BACKEND.TORCH,
    )
    packed = {
        name for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear) and name.startswith("model.layers.")
    }
    assert packed == expected_linears and len(packed) == 14
    assert not isinstance(wrapper.model.model.layers[0].self_attn.q_norm, BaseQuantLinear)

    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]])
    mask = block_mask(8, 4)
    positions = torch.arange(8).unsqueeze(0)
    with torch.inference_mode():
        expected = wrapper.model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    destination = tmp_path / "packed"
    wrapper.save(str(destination))
    assert not marker.exists()
    assert not list(destination.rglob("*.py"))
    saved_config = json.loads((destination / "config.json").read_text())
    assert "auto_map" not in saved_config
    restored = GPTQModel.load(str(destination), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    with torch.inference_mode():
        actual = restored.model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
    assert not marker.exists()

    torch.manual_seed(5)
    generated = restored.generate(
        torch.tensor([[3, 4, 5, 6]]),
        max_new_tokens=4,
        block_size=4,
        rounds=4,
        mask_token_id=31,
        strategy="sequential",
        top_k=1,
        top_p=1.0,
        temperature=1.0,
    )
    assert generated.shape == (1, 8)
    assert torch.equal(generated[:, :4], torch.tensor([[3, 4, 5, 6]]))


def assert_exact(actual, expected, name):
    expected = expected.to(device=actual.device)
    assert actual.shape == expected.shape, name
    assert actual.dtype == expected.dtype, name
    if not torch.equal(actual, expected):
        difference = (actual.float() - expected.float()).abs().max().item()
        pytest.fail(f"{name} differs from frozen reference by {difference}")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="SDAR frozen numerical replay requires CUDA BF16",
)
def test_frozen_fixture_replay_cuda_bf16(tmp_path):
    from safetensors.torch import load_file

    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        device = torch.device("cuda")
        source = prepare_checkpoint(tmp_path / "fixture")
        model, info = SDARQModel.loader.load(
            str(source), dtype=torch.bfloat16, output_loading_info=True
        )
        assert not info["missing_keys"] and not info["unexpected_keys"]
        model = model.to(device).eval()
        assert next(model.parameters()).dtype == torch.bfloat16

        inputs = load_file(FIXTURE / "inputs.safetensors")
        expected = load_file(FIXTURE / "expected.safetensors")
        ids = inputs["ids"].to(device)
        positions = inputs["positions"].to(device)
        visible = inputs["visible"].to(device)
        full_mask = visible[:, None, :, :]

        with torch.inference_mode():
            hidden = model.model(
                ids, attention_mask=full_mask, position_ids=positions, use_cache=False
            ).last_hidden_state
            assert_exact(hidden, expected["full.hidden"], "full.hidden")
            logits = model(
                ids, attention_mask=full_mask, position_ids=positions, use_cache=False
            ).logits
            assert_exact(logits, expected["full.logits"], "full.logits")
            tail_logits = model(
                ids, attention_mask=full_mask, position_ids=positions, use_cache=False, logits_to_keep=2
            ).logits
            assert_exact(tail_logits, expected["tail.logits"], "tail.logits")
            assert_exact(hidden, expected["tail.hidden"], "tail.hidden")
            indices = torch.tensor([23, 0], device=device)
            indexed = model(
                ids, attention_mask=full_mask, position_ids=positions, use_cache=False,
                logits_to_keep=indices,
            ).logits
            assert_exact(indexed, model.lm_head(hidden[:, indices, :]), "tensor logits_to_keep")

            prefix_mask = visible[:, :16, :16][:, None]
            prefix_cache = DynamicCache()
            prefix_hidden = model.model(
                ids[:, :16], attention_mask=prefix_mask, position_ids=positions[:, :16],
                cache=prefix_cache, use_cache=True, store_kv=True,
            ).last_hidden_state
            assert_exact(prefix_hidden, expected["prefix.hidden"], "prefix.hidden")
            for layer in range(2):
                assert_exact(prefix_cache.layers[layer].keys, expected[f"prefix.{layer}.k"], f"prefix.{layer}.k")
                assert_exact(prefix_cache.layers[layer].values, expected[f"prefix.{layer}.v"], f"prefix.{layer}.v")
            assert prefix_cache.get_seq_length() == 16
            fresh = DynamicCache()
            prefix_logits = model(
                ids[:, :16], attention_mask=prefix_mask, position_ids=positions[:, :16],
                cache=fresh, use_cache=True, store_kv=True,
            ).logits
            assert_exact(prefix_logits, expected["prefix.logits"], "prefix.logits")

            before = [(layer.keys.clone(), layer.values.clone()) for layer in prefix_cache.layers]
            trial_mask = visible[:, 16:24, :24][:, None]
            trial_hidden = model.model(
                ids[:, 16:24], attention_mask=trial_mask, position_ids=positions[:, 16:24],
                cache=prefix_cache, use_cache=True,
            ).last_hidden_state
            assert_exact(trial_hidden, expected["trial.hidden"], "trial.hidden")
            trial_logits = model(
                ids[:, 16:24], attention_mask=trial_mask, position_ids=positions[:, 16:24],
                cache=prefix_cache, use_cache=True,
            ).logits
            assert_exact(trial_logits, expected["trial.logits"], "trial.logits")
            for layer, (keys, values) in enumerate(before):
                assert torch.equal(prefix_cache.layers[layer].keys, keys)
                assert torch.equal(prefix_cache.layers[layer].values, values)
                assert_exact(keys, expected[f"trial.{layer}.k"], f"trial.{layer}.k")
                assert_exact(values, expected[f"trial.{layer}.v"], f"trial.{layer}.v")

            new_tokens = expected["cached"][:, 16:24].to(device)
            commit_mask = visible[:, 16:24, :24][:, None]
            commit_cache = DynamicCache()
            model.model(
                ids[:, :16], attention_mask=prefix_mask, position_ids=positions[:, :16],
                cache=commit_cache, use_cache=True, store_kv=True,
            )
            commit_hidden = model.model(
                new_tokens, attention_mask=commit_mask, position_ids=positions[:, 16:24],
                cache=commit_cache, use_cache=True, store_kv=True,
            ).last_hidden_state
            assert_exact(commit_hidden, expected["commit.hidden"], "commit.hidden")
            assert commit_cache.get_seq_length() == 24
            for layer in range(2):
                assert_exact(commit_cache.layers[layer].keys, expected[f"commit.{layer}.k"], f"commit.{layer}.k")
                assert_exact(commit_cache.layers[layer].values, expected[f"commit.{layer}.v"], f"commit.{layer}.v")
            commit_logits_cache = DynamicCache()
            model.model(
                ids[:, :16], attention_mask=prefix_mask, position_ids=positions[:, :16],
                cache=commit_logits_cache, use_cache=True, store_kv=True,
            )
            commit_logits = model(
                new_tokens, attention_mask=commit_mask, position_ids=positions[:, 16:24],
                cache=commit_logits_cache, use_cache=True, store_kv=True,
            ).logits
            assert_exact(commit_logits, expected["commit.logits"], "commit.logits")

            sequence = ids.clone()
            for index in range(16, 24):
                step_hidden = model.model(
                    sequence, attention_mask=full_mask, position_ids=positions, use_cache=False
                ).last_hidden_state
                assert_exact(step_hidden, expected[f"step{index}.hidden"], f"step{index}.hidden")
                step_logits = model(
                    sequence, attention_mask=full_mask, position_ids=positions, use_cache=False
                ).logits
                assert_exact(step_logits, expected[f"step{index}.logits"], f"step{index}.logits")
                sequence[0, index] = step_logits[0, index].argmax()
            assert_exact(sequence, expected["uncached"], "uncached")
            assert_exact(sequence, expected["cached"], "cached vs uncached")

            prompt = ids[:, :16]
            torch.manual_seed(391)
            cached_out = model.generate(
                prompt,
                max_new_tokens=8,
                block_size=8,
                rounds=8,
                mask_token_id=101,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                strategy="sequential",
                use_cache=True,
            )
            assert_exact(cached_out, expected["cached"], "cached")
            dynamic_out = model.generate(
                prompt,
                max_new_tokens=5,
                block_size=8,
                rounds=8,
                mask_token_id=101,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                strategy="dynamic",
                confidence_threshold=0.85,
                use_cache=True,
            )
            assert_exact(dynamic_out, expected["dynamic"], "dynamic")
            torch.manual_seed(391)
            full_out = model.generate(
                prompt,
                max_new_tokens=8,
                block_size=8,
                rounds=8,
                mask_token_id=101,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                strategy="sequential",
                use_cache=False,
            )
            assert_exact(full_out, expected["uncached"], "full recomputation")
            filtered = filter_scores(
                torch.tensor([[[4.0, 3.0, 2.0, 1.0]]], dtype=torch.float32, device=device),
                temperature=1.0,
                top_k=3,
                top_p=0.8,
            )
            assert_exact(filtered, expected["filtered"], "filtered")
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=True)
