# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent behavioral checks for the Phi-3-small port."""

from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from gptqmodel.models.definitions.phi3small import Phi3SmallQModel
from gptqmodel.models.ports.phi3small import (
    Phi3SmallConfig,
    Phi3SmallForCausalLM,
    Phi3SmallTokenizer,
    gegelu,
    released_checkpoint_name,
    runtime_checkpoint_name,
)
from gptqmodel.models.ports.phi3small.modeling_phi3small import _block_sparse_attention
from gptqmodel.models.ports.runtime import StaticCache


def tiny_config(**overrides):
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "ff_intermediate_size": 12,
        "gegelu_pad_to_256": False,
        "gegelu_limit": 2.0,
        "max_position_embeddings": 64,
        "blocksparse_block_size": 4,
        "blocksparse_num_local_blocks": 2,
        "blocksparse_vert_stride": 3,
        "blocksparse_homo_head_pattern": False,
        "dense_attention_every_n_layers": 2,
        "embedding_dropout_prob": 0.0,
        "attention_dropout_prob": 0.0,
        "ffn_dropout_prob": 0.0,
        "layer_norm_epsilon": 1e-5,
        "mup_use_scaling": True,
        "mup_attn_multiplier": 1.5,
        "mup_width_multiplier": 2.0,
        "mup_embedding_multiplier": 3.0,
        "dummy_token_indices": [31],
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    return Phi3SmallConfig(**(values | overrides))


def randomize(model, seed=11):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "layernorm" in name:
                if name.endswith(".weight"):
                    parameter.copy_(1.0 + torch.randn(parameter.shape, generator=generator) * 0.05)
                else:
                    parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
            else:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)


def _rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _rope_oracle(config, head_dim, seq_len):
    parameters = config.rope_parameters
    base = parameters["rope_theta"]
    powers = base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    if parameters["rope_type"] == "longrope":
        original = parameters["original_max_position_embeddings"]
        use_long = seq_len > original
        factors = parameters["long_factor" if use_long else "short_factor"]
        inverse = 1.0 / (torch.tensor(factors, dtype=torch.float32) * powers)
        mscale = parameters.get("long_mscale" if use_long else "short_mscale", -1)
        if mscale > 0:
            scale = float(mscale)
        elif use_long:
            factor = config.max_position_embeddings / original
            scale = (
                1.0
                if factor <= 1.0
                else math.sqrt(1 + math.log(factor) / math.log(original))
            )
        else:
            scale = 1.0
    else:
        inverse = (1.0 / powers) * config.rope_position_scale
        scale = 1.0
    return inverse, scale


def _apply_rope(x, position_ids, config, seq_len):
    head_dim = x.shape[-1]
    inverse, scale = _rope_oracle(config, head_dim, seq_len)
    assert inverse.numel() == head_dim // 2
    angles = position_ids.float()[..., None] * inverse
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1) * scale
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1) * scale
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    return x * cos + _rotate_half(x) * sin


def _layer_norm(x, weight, bias, eps):
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def _gegelu_oracle(values, limit):
    a_gelu, a_linear = values[..., ::2], values[..., 1::2]
    if limit is not None:
        a_gelu = torch.where(torch.isinf(a_gelu), a_gelu, a_gelu.clamp(max=limit))
        a_linear = torch.where(torch.isinf(a_linear), a_linear, a_linear.clamp(-limit, limit))
    quick = a_gelu * torch.sigmoid(1.702 * a_gelu)
    return quick * (a_linear + 1.0)


def _attention_oracle(config, q, k, v, query_positions, key_positions, query_valid, key_valid, layer_idx, dense):
    """Per-token explicit attention, independent of the port's block gather."""
    batch, heads, query_len, head_dim = q.shape
    kv_heads = k.shape[1]
    groups = heads // kv_heads
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    scale = (
        config.mup_attn_multiplier / head_dim
        if config.mup_use_scaling
        else head_dim ** -0.5
    )
    block_size = config.blocksparse_block_size
    local_blocks = config.blocksparse_num_local_blocks
    stride = config.blocksparse_vert_stride
    step = max(1, int(stride / heads))
    result = torch.zeros_like(q)
    for b in range(batch):
        for h in range(heads):
            effective_head = 0 if config.blocksparse_homo_head_pattern else h
            for i in range(query_len):
                if not query_valid[b, i]:
                    continue
                q_position = int(query_positions[b, i])
                allowed = []
                for j in range(k.shape[2]):
                    if not key_valid[b, j]:
                        continue
                    key_position = int(key_positions[b, j])
                    if key_position > q_position:
                        continue
                    if dense:
                        allowed.append(j)
                        continue
                    q_block = q_position // block_size
                    k_block = key_position // block_size
                    local = q_block - k_block < local_blocks
                    strided = (k_block + effective_head * step + 1) % stride == 0
                    if q_block >= k_block and (local or strided):
                        allowed.append(j)
                if not allowed:
                    continue
                index = torch.tensor(allowed, dtype=torch.long)
                scores = (q[b, h, i] @ k[b, h, index].T) * scale
                weights = scores.softmax(dim=-1)
                result[b, h, i] = weights @ v[b, h, index]
    return result


def oracle_logits(config, state, input_ids, attention_mask, position_ids):
    """Dense, non-vectorized reference for the exact pinned equations."""
    mask = attention_mask.bool()
    real_positions = mask.long().cumsum(-1) - 1
    rope_seq_len = int(position_ids.max()) + 1
    x = F.embedding(input_ids, state["model.token_embedding.weight"])
    if config.mup_embedding_multiplier > 0:
        x = x * config.mup_embedding_multiplier
    for index in range(config.num_hidden_layers):
        prefix = f"model.layers.{index}"
        residual = x
        normalized = _layer_norm(
            x,
            state[f"{prefix}.input_layernorm.weight"],
            state[f"{prefix}.input_layernorm.bias"],
            config.layer_norm_epsilon,
        )
        packed = F.linear(
            normalized,
            state[f"{prefix}.self_attn.fused_qkv.weight"],
            state[f"{prefix}.self_attn.fused_qkv.bias"],
        )
        batch, length, _ = packed.shape
        kv_heads = config.num_key_value_heads
        per_kv = config.num_attention_heads // kv_heads
        head_dim = config.hidden_size // config.num_attention_heads
        packed = packed.view(batch, length, kv_heads, per_kv + 2, head_dim)
        q = packed[:, :, :, :per_kv, :].reshape(batch, length, -1, head_dim).transpose(1, 2)
        k = packed[:, :, :, per_kv, :].transpose(1, 2)
        v = packed[:, :, :, per_kv + 1, :].transpose(1, 2)
        q = _apply_rope(q, position_ids, config, rope_seq_len)
        k = _apply_rope(k, position_ids, config, rope_seq_len)
        dense = bool(
            config.dense_attention_every_n_layers
            and (index + 1) % config.dense_attention_every_n_layers == 0
        )
        attended = _attention_oracle(
            config,
            q,
            k,
            v,
            real_positions,
            real_positions,
            mask,
            mask,
            index,
            dense,
        )
        attended = attended.transpose(1, 2).reshape(batch, length, -1)
        x = residual + F.linear(
            attended,
            state[f"{prefix}.self_attn.out.weight"],
            state[f"{prefix}.self_attn.out.bias"],
        )
        residual = x
        normalized = _layer_norm(
            x,
            state[f"{prefix}.post_attention_layernorm.weight"],
            state[f"{prefix}.post_attention_layernorm.bias"],
            config.layer_norm_epsilon,
        )
        up = F.linear(
            normalized,
            state[f"{prefix}.mlp.fused_gate_up.weight"],
            state[f"{prefix}.mlp.fused_gate_up.bias"],
        )
        hidden = _gegelu_oracle(up, config.gegelu_limit)
        x = residual + F.linear(
            hidden,
            state[f"{prefix}.mlp.down.weight"],
            state[f"{prefix}.mlp.down.bias"],
        )
    x = _layer_norm(
        x,
        state["model.final_layernorm.weight"],
        state["model.final_layernorm.bias"],
        config.layer_norm_epsilon,
    )
    logits = F.linear(x, state["model.token_embedding.weight"]).float()
    if config.mup_width_multiplier:
        logits = logits / config.mup_width_multiplier
    dummy = torch.zeros(config.vocab_size, dtype=torch.bool)
    dummy[list(config.dummy_token_indices)] = True
    return logits.masked_fill(dummy, torch.finfo(logits.dtype).min)


def test_config_normalization_and_validation():
    config = tiny_config()
    assert config.layers_hidden == 4
    assert config.attention_heads == 4
    assert config.key_value_heads == 2
    assert config.head_dim == 4
    assert config.intermediate_size == 12
    assert config.layer_types == ["full_attention"] * 4
    assert config.rope_parameters["rope_theta"] == 1_000_000
    assert config.dummy_token_indices == (31,)

    default = Phi3SmallConfig()
    assert default.intermediate_size == 14336
    assert len(default.dummy_token_indices) == 91
    assert default.dummy_token_indices[0] == 100256

    multiplied = Phi3SmallConfig(
        hidden_size=104,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        ff_dim_multiplier=2,
        ff_intermediate_size=None,
        gegelu_pad_to_256=True,
    )
    assert multiplied.intermediate_size == 256

    with pytest.raises(ValueError):
        Phi3SmallConfig(ff_dim_multiplier=None, ff_intermediate_size=None)
    with pytest.raises(ValueError):
        Phi3SmallConfig(ff_dim_multiplier=2, ff_intermediate_size=16)
    with pytest.raises(ValueError):
        Phi3SmallConfig(hidden_act="silu")
    with pytest.raises(ValueError, match="even head_dim"):
        tiny_config(hidden_size=20)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        tiny_config(num_key_value_heads=0)
    with pytest.raises(ValueError, match="blocksparse_vert_stride"):
        Phi3SmallConfig(blocksparse_vert_stride=0)

    longrope = tiny_config(
        rope_scaling={
            "type": "longrope",
            "short_factor": [1.0, 1.0],
            "long_factor": [2.0, 2.0],
            "original_max_position_embeddings": 16,
        }
    )
    assert longrope.rope_parameters["rope_type"] == "longrope"
    assert longrope.rope_parameters["original_max_position_embeddings"] == 16
    assert longrope.rope_parameters["short_mscale"] == 1.0
    assert longrope.rope_parameters["long_mscale"] == pytest.approx(
        math.sqrt(1 + math.log(64 / 16) / math.log(16))
    )

    modern = tiny_config(
        rope_parameters={
            "rope_type": "longrope",
            "short_factor": [1.0, 1.0],
            "long_factor": [2.0, 2.0],
            "original_max_position_embeddings": 16,
            "short_mscale": 0.8,
            "long_mscale": 1.3,
        }
    )
    assert modern.rope_parameters["rope_type"] == "longrope"
    assert modern.rope_parameters["short_mscale"] == 0.8
    assert modern.rope_parameters["long_mscale"] == 1.3

    legacy_su = tiny_config(
        rope_scaling={
            "type": "su",
            "short_factor": [1.0, 1.0],
            "long_factor": [2.0, 2.0],
            "original_max_position_embeddings": 16,
        }
    )
    assert legacy_su.rope_parameters["rope_type"] == "longrope"

    with pytest.raises(ValueError, match="short_factor"):
        tiny_config(
            rope_scaling={
                "type": "longrope",
                "short_factor": [1.0],
                "long_factor": [2.0, 2.0],
                "original_max_position_embeddings": 16,
            }
        )
    with pytest.raises(ValueError, match="unsupported keys"):
        tiny_config(
            rope_scaling={
                "type": "longrope",
                "short_factor": [1.0, 1.0],
                "long_factor": [2.0, 2.0],
                "original_max_position_embeddings": 16,
                "attention_factor": 1.2,
            }
        )


def test_released_checkpoint_names_and_meta_inventory():
    config = tiny_config()
    with torch.device("meta"):
        model = Phi3SmallForCausalLM(config)
    runtime_keys = set(model.state_dict())
    assert "model.token_embedding.weight" in runtime_keys
    assert "model.layers.0.self_attn.fused_qkv.weight" in runtime_keys
    assert "model.layers.0.self_attn.out.bias" in runtime_keys
    assert "model.layers.0.mlp.fused_gate_up.bias" in runtime_keys
    assert "model.layers.0.mlp.down.weight" in runtime_keys
    assert not any("query_key_value" in key or "up_proj" in key for key in runtime_keys)

    assert runtime_checkpoint_name("model.embed_tokens.weight") == "model.token_embedding.weight"
    assert runtime_checkpoint_name("model.layers.0.self.layer_placeholder") is None
    assert released_checkpoint_name("model.token_embedding.weight") == "model.embed_tokens.weight"
    assert released_checkpoint_name("model.layers.0.self.layer_placeholder") is None
    for runtime, released_name in (
        ("model.token_embedding.weight", "model.embed_tokens.weight"),
        ("model.layers.3.self_attn.fused_qkv.weight", "model.layers.3.self_attn.query_key_value.weight"),
        ("model.layers.3.self_attn.out.bias", "model.layers.3.self_attn.dense.bias"),
        ("model.layers.3.mlp.fused_gate_up.bias", "model.layers.3.mlp.up_proj.bias"),
        ("model.layers.3.mlp.down.weight", "model.layers.3.mlp.down_proj.weight"),
    ):
        assert runtime_checkpoint_name(released_name) == runtime
        assert runtime in runtime_keys
    assert runtime_checkpoint_name("model.layers.0.self.layer_placeholder") is None


def test_full_size_release_inventory_matches_pinned_shapes():
    fixture = Path(__file__).parent / "fixtures/ports/phi3small/released_config.json"
    config = Phi3SmallConfig.from_dict(json.loads(fixture.read_text()))
    with torch.device("meta"):
        model = Phi3SmallForCausalLM(config)
    inventory = {}
    for name, tensor in model.state_dict().items():
        if name == "lm_head.weight":
            continue
        released = released_checkpoint_name(name)
        assert released is not None, name
        inventory[released] = list(tensor.shape)
    assert len(inventory) == 387
    digest = hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == "d056f7eea48cbc6c66992050e000a5aa203a94f468923122cfdc6214ab6e3dd5"


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize(("homogeneous", "stride"), [(False, 3), (False, 9), (True, 3)])
def test_prefill_and_cached_decode_match_independent_oracle(backend, homogeneous, stride):
    torch.manual_seed(23)
    config = tiny_config(
        blocksparse_homo_head_pattern=homogeneous,
        blocksparse_vert_stride=stride,
    )
    config._attn_implementation = backend
    model = Phi3SmallForCausalLM(config).eval()
    randomize(model)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    input_ids = torch.tensor([[0, 0, 5, 7, 9, 11, 13, 15, 17, 19], [0, 4, 6, 8, 10, 12, 14, 16, 18, 20]])
    attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, *([1] * 6)]])
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)

    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=True)
    expected = oracle_logits(config, state, input_ids, attention_mask, position_ids)
    valid = attention_mask.bool()
    torch.testing.assert_close(outputs.logits[valid], expected[valid], atol=2e-5, rtol=2e-5)
    assert outputs.cache.get_seq_length() == input_ids.shape[1]

    next_ids = torch.tensor([[21], [22]])
    next_mask = torch.cat((attention_mask, torch.ones((2, 1), dtype=torch.long)), dim=-1)
    next_positions = next_mask.long().cumsum(-1)[:, -1:] - 1
    with torch.inference_mode():
        cached = model(
            input_ids=next_ids,
            attention_mask=next_mask,
            position_ids=next_positions,
            cache=outputs.cache,
            use_cache=True,
        )
        full_ids = torch.cat((input_ids, next_ids), dim=-1)
        full = model(
            input_ids=full_ids,
            attention_mask=next_mask,
            position_ids=torch.where(
                next_mask.bool(),
                next_mask.long().cumsum(-1) - 1,
                torch.zeros_like(next_mask),
            ),
            use_cache=False,
        )
    expected_next = oracle_logits(
        config,
        state,
        full_ids,
        next_mask,
        torch.where(next_mask.bool(), next_mask.long().cumsum(-1) - 1, torch.zeros_like(next_mask)),
    )
    torch.testing.assert_close(cached.logits, expected_next[:, -1:], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(cached.logits, full.logits[:, -1:], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("custom_mscale", [False, True])
def test_longrope_short_long_factors_and_scaling_match_oracle(custom_mscale):
    torch.manual_seed(29)
    rope_scaling = {
        "type": "longrope",
        "short_factor": [1.0, 1.25],
        "long_factor": [2.0, 2.5],
        "original_max_position_embeddings": 8,
    }
    if custom_mscale:
        rope_scaling |= {"short_mscale": 0.8, "long_mscale": 1.3}
    config = tiny_config(
        max_position_embeddings=16,
        rope_scaling=rope_scaling,
    )
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    randomize(model, seed=29)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    for length in (6, 8, 10, 6):
        input_ids = torch.arange(1, length + 1).unsqueeze(0) % config.vocab_size
        attention_mask = torch.ones_like(input_ids)
        position_ids = torch.arange(length).unsqueeze(0)
        with torch.inference_mode():
            actual = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).logits
        expected = oracle_logits(
            config, state, input_ids, attention_mask, position_ids
        )
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        expected_scale = (
            (0.8 if custom_mscale else 1.0)
            if length <= 8
            else (
                1.3
                if custom_mscale
                else math.sqrt(
                    1 + math.log(config.max_position_embeddings / 8) / math.log(8)
                )
            )
        )
        assert model.model.rotary_emb.attention_scaling == pytest.approx(
            expected_scale
        )


def test_longrope_rotary_compiles_across_context_boundary():
    config = tiny_config(
        max_position_embeddings=16,
        rope_parameters={
            "rope_type": "longrope",
            "short_factor": [1.0, 1.25],
            "long_factor": [2.0, 2.5],
            "original_max_position_embeddings": 8,
            "short_mscale": 0.8,
            "long_mscale": 1.3,
        },
    )
    eager = Phi3SmallForCausalLM(config).eval().model.rotary_emb
    rotary = Phi3SmallForCausalLM(config).eval().model.rotary_emb
    compiled = torch.compile(rotary, backend="eager", fullgraph=True)
    for length in (8, 10, 6):
        hidden_states = torch.zeros(1, length, config.hidden_size)
        positions = torch.arange(length).unsqueeze(0)
        torch.testing.assert_close(compiled(hidden_states, positions), eager(hidden_states, positions))


def test_gegelu_limits_preserve_infinities_and_interleaving():
    values = torch.tensor([[-100.0, 100.0, 3.0, 0.0, 1.0, float("inf"), float("-inf"), 0.0]])
    actual = gegelu(values, limit=2.0)
    expected = _gegelu_oracle(values, limit=2.0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    assert torch.isfinite(actual[0, 0]) and actual[0, 0] <= 0
    assert 1.9 < actual[0, 1].item() < 2.0
    assert torch.isinf(actual[0, 2]) and actual[0, 2] > 0
    assert torch.isnan(actual[0, 3])


def test_released_checkpoint_roundtrip(tmp_path):
    config = tiny_config()
    model = Phi3SmallForCausalLM(config).eval()
    randomize(model)
    reference = {key: value.detach().clone() for key, value in model.state_dict().items()}

    source = tmp_path / "source"
    source.mkdir()
    released = {}
    for key, value in reference.items():
        if key == "lm_head.weight":
            continue
        name = released_checkpoint_name(key)
        assert name is not None
        released[name] = value
    for layer in range(config.num_hidden_layers):
        released[f"model.layers.{layer}.self_attn.rotary_emb.inv_freq"] = torch.zeros(2)
    save_file(released, source / "model.safetensors")
    (source / "config.json").write_text(json.dumps(config.to_dict()))

    loaded, info = Phi3SmallQModel.loader.from_pretrained(
        source, attn_implementation="eager", output_loading_info=True
    )
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]
    loaded.eval()
    for key, value in reference.items():
        torch.testing.assert_close(loaded.state_dict()[key], value, atol=0, rtol=0)

    saved = tmp_path / "saved"
    loaded.save_pretrained(saved)
    saved_keys = set()
    for shard in saved.glob("*.safetensors"):
        saved_keys.update(load_file(str(shard)))
    assert saved_keys == reference.keys() - {"lm_head.weight"}
    original_format = tmp_path / "original-format"
    loaded.save_pretrained(original_format, save_original_format=True)
    original_keys = set(load_file(str(original_format / "model.safetensors")))
    assert original_keys == {
        key for key in released if "rotary_emb.inv_freq" not in key
    }
    reloaded, info = Phi3SmallQModel.loader.from_pretrained(
        saved, attn_implementation="eager", output_loading_info=True
    )
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]
    for key, value in reference.items():
        torch.testing.assert_close(reloaded.state_dict()[key], value, atol=0, rtol=0)


def test_tokenizer_uses_package_tiktoken_engine(tmp_path):
    vocab_file = tmp_path / "cl100k_base.tiktoken"
    with vocab_file.open("wb") as stream:
        for byte in range(256):
            stream.write(base64.b64encode(bytes([byte])) + b" " + str(byte).encode() + b"\n")
    tokenizer = Phi3SmallTokenizer(
        vocab_file=str(vocab_file),
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    ids = tokenizer.encode("hello <|endoftext|>", allowed_special="all")
    assert ids == [ord(c) for c in "hello "] + [100257]
    assert tokenizer.decode(ids) == "hello <|endoftext|>"
    assert tokenizer.vocab_size == 100352
    assert tokenizer.eos_token_id == 100257
    assert tokenizer.dummy_token_indices[:5] == [100256, 100258, 100259, 100260, 100264]
    assert len(tokenizer.dummy_token_indices) == 91
    assert tuple(tokenizer.dummy_token_indices) == Phi3SmallConfig().dummy_token_indices
    assert tokenizer.decode([100275, 100276, 100277]) == "<|dummy_id_11|><|endofprompt|><|dummy_id_12|>"


def test_loader_loads_package_tokenizer(tmp_path):
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    fixture = Path(__file__).parent / "fixtures/ports/phi3small/released_config.json"
    (tokenizer_dir / "config.json").write_text(fixture.read_text())
    (tokenizer_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|endoftext|>",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "model_max_length": 8192,
                "tokenizer_class": "Phi3SmallTokenizer",
            }
        )
    )
    with (tokenizer_dir / "cl100k_base.tiktoken").open("wb") as stream:
        for byte in range(256):
            stream.write(base64.b64encode(bytes([byte])) + b" " + str(byte).encode() + b"\n")
        for rank, token in enumerate((b"small", b"'re", b"ady", b"'ready", b"we"), 256):
            stream.write(base64.b64encode(token) + b" " + str(rank).encode() + b"\n")
    tokenizer = Phi3SmallQModel.loader.load_tokenizer(tokenizer_dir)
    assert tokenizer.encode("hi <|endoftext|>", allowed_special="all") == [
        ord("h"), ord("i"), ord(" "), 100257
    ]
    assert tokenizer.decode([104, 105]) == "hi"
    assert tokenizer.decode([104, 100256, 100262, 105, 100351], skip_special_tokens=True) == "hi"
    assert tokenizer.decode([100256]) == "<|dummy_id_2|>"
    assert tokenizer.encode("small") == [256]
    assert tokenizer.encode("we'ready") == [260, 257, 258]
    assert tokenizer.decode([260, 257, 258]) == "we'ready"


def test_greedy_generation_uses_cache_and_matches_manual_steps():
    torch.manual_seed(31)
    config = tiny_config(num_hidden_layers=2)
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    randomize(model)
    ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19]])
    with torch.inference_mode():
        generated = model.generate(
            ids, max_new_tokens=2, do_sample=False, use_cache=True
        )
        first = model(ids, use_cache=False).logits[:, -1].argmax(dim=-1, keepdim=True)
        first_ids = torch.cat((ids, first), dim=-1)
        second = model(first_ids, use_cache=False).logits[:, -1].argmax(dim=-1, keepdim=True)
    expected = torch.cat((first, second), dim=-1)
    torch.testing.assert_close(generated[:, ids.shape[1]:], expected, atol=0, rtol=0)


def test_output_hidden_states_and_sparse_attention_contract():
    torch.manual_seed(37)
    config = tiny_config(num_hidden_layers=4)
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    randomize(model, seed=37)
    ids = torch.tensor([[3, 5, 7, 9, 11, 13, 15, 17]])

    with torch.inference_mode():
        outputs = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    assert len(outputs.hidden_states) == config.num_hidden_layers + 1
    for state in outputs.hidden_states:
        assert state.shape == (1, ids.shape[1], config.hidden_size)
        assert torch.isfinite(state).all()
    expected_input = model.model.token_embedding(ids) * config.mup_embedding_multiplier
    torch.testing.assert_close(outputs.hidden_states[0], expected_input, atol=0, rtol=0)
    with torch.inference_mode():
        final_hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    torch.testing.assert_close(outputs.hidden_states[-1], final_hidden, atol=0, rtol=0)
    with pytest.raises(ValueError, match="does not expose attention weights"):
        model(input_ids=ids, output_attentions=True, use_cache=False)


def test_dense_only_model_captures_causal_attention_weights():
    torch.manual_seed(41)
    config = tiny_config(
        num_hidden_layers=2, dense_attention_every_n_layers=1
    )
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    randomize(model, seed=41)
    ids = torch.tensor([[3, 5, 7, 9, 11, 13]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    with torch.inference_mode():
        outputs = model(
            input_ids=ids,
            attention_mask=mask,
            output_attentions=True,
            use_cache=False,
        )
    assert len(outputs.attentions) == config.num_hidden_layers
    future = torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool).triu(1)
    valid = mask[0].bool()
    for weights in outputs.attentions:
        assert weights.shape == (1, config.num_attention_heads, ids.shape[1], ids.shape[1])
        for position in torch.where(valid)[0].tolist():
            assert torch.all(weights[0, :, position, future[position]] == 0)
            assert torch.all(weights[0, :, position, :2] == 0)
            torch.testing.assert_close(
                weights[0, :, position].sum(dim=-1),
                torch.ones(config.num_attention_heads),
                atol=1e-6,
                rtol=0,
            )


def test_loss_matches_shifted_cross_entropy():
    torch.manual_seed(43)
    config = tiny_config(num_hidden_layers=2)
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    randomize(model, seed=43)
    ids = torch.tensor([[3, 5, 7, 9, 11, 13]])
    with torch.inference_mode():
        outputs = model(input_ids=ids, labels=ids, use_cache=False)
    expected = F.cross_entropy(
        outputs.logits[:, :-1].reshape(-1, config.vocab_size),
        ids[:, 1:].reshape(-1),
    )
    torch.testing.assert_close(outputs.loss, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("attention_backend", ["eager", "sdpa"])
def test_tiny_awq_quantize_save_reload(tmp_path, attention_backend):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig

    torch.manual_seed(47)
    config = tiny_config(num_hidden_layers=2, pad_token_id=None)
    config._attn_implementation = attention_backend
    model = Phi3SmallForCausalLM(config).eval()
    randomize(model, seed=47)
    source = tmp_path / "source"
    model.save_pretrained(source)

    vocab = tmp_path / "cl100k_base.tiktoken"
    with vocab.open("wb") as stream:
        for byte in range(256):
            stream.write(
                base64.b64encode(bytes([byte]))
                + b" "
                + str(byte).encode()
                + b"\n"
            )
    tokenizer = Phi3SmallTokenizer(
        vocab_file=str(vocab),
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    tokenizer.save_pretrained(source)

    qcfg = AWQConfig(
        device="cpu",
        group_size=16,
        fallback=None,
        offload_to_disk=False,
    )
    wrapper = GPTQModel.load(
        str(source),
        quantize_config=qcfg,
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        attn_implementation=attention_backend,
    )
    ids = torch.arange(2, 18).reshape(2, 8)
    padding_mask = torch.ones_like(ids)
    observed_masks = []

    def record_mask(_module, _args, kwargs):
        mask = kwargs["attention_mask"]
        if mask is not None and mask.dtype != torch.bool:
            mask = mask >= 0
        observed_masks.append(None if mask is None else mask.detach().clone())

    dense_attention = wrapper.model.model.layers[1].self_attn
    batch_size, seq_len = ids.shape
    expected_mask = torch.ones((batch_size, 1, seq_len, seq_len), dtype=torch.bool).tril()
    handle = dense_attention.register_forward_pre_hook(record_mask, with_kwargs=True)
    try:
        with torch.inference_mode():
            wrapper.model(ids, attention_mask=padding_mask, use_cache=False)
        native_mask = observed_masks.pop()
        if attention_backend == "eager":
            torch.testing.assert_close(native_mask, expected_mask)
        else:
            assert native_mask is None
        wrapper.quantize(
            CalibrationConfig(
                dataset=[
                    {"input_ids": row, "attention_mask": mask}
                    for row, mask in zip(ids, padding_mask, strict=True)
                ],
                batch_size=batch_size,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
        )
    finally:
        handle.remove()
    packed_mask = torch.block_diag(*expected_mask[:, 0]).unsqueeze(0).unsqueeze(0)
    assert {None if mask is None else mask.shape for mask in observed_masks} == {
        expected_mask.shape, packed_mask.shape,
    }
    for mask in observed_masks:
        expected_replay_mask = expected_mask if mask.shape == expected_mask.shape else packed_mask
        torch.testing.assert_close(mask, expected_replay_mask, atol=0, rtol=0)
    quantized = {
        name
        for name, module in wrapper.model.named_modules()
        if isinstance(module, AwqTorchLinear)
    }
    assert quantized == {
        f"model.layers.{layer}.{owner}"
        for layer in range(config.num_hidden_layers)
        for owner in (
            "self_attn.fused_qkv",
            "self_attn.out",
            "mlp.fused_gate_up",
            "mlp.down",
        )
    }
    with torch.inference_mode():
        expected = wrapper.model(ids, use_cache=False).logits
    assert torch.isfinite(expected).all()

    packed = tmp_path / "packed"
    wrapper.save(str(packed))
    saved_keys = set(load_file(str(packed / "model.safetensors")))
    assert "model.token_embedding.weight" in saved_keys
    for name in quantized:
        assert f"{name}.qweight" in saved_keys
    assert "model.layers.0.self_attn.query_key_value.qweight" not in saved_keys

    reloaded = GPTQModel.load(
        str(packed),
        backend=BACKEND.AWQ_TORCH,
        device="cpu",
        dtype=torch.float16,
        attn_implementation=attention_backend,
    )
    with torch.inference_mode():
        actual = reloaded.model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_mlp_dropout_masks_down_projection_bias_during_training():
    config = tiny_config(num_hidden_layers=1, ffn_dropout_prob=1.0)
    model = Phi3SmallForCausalLM(config)
    mlp = model.model.layers[0].mlp
    bias = torch.linspace(-0.75, 0.75, config.hidden_size)
    with torch.no_grad():
        mlp.down.weight.zero_()
        mlp.down.bias.copy_(bias)
    mlp.train()
    hidden = torch.randn(2, 3, config.hidden_size)
    with torch.no_grad():
        dropped_output = mlp(hidden)
    torch.testing.assert_close(dropped_output, torch.zeros_like(dropped_output), atol=0, rtol=0)

    mlp.eval()
    with torch.no_grad():
        dense_output = mlp(hidden)
    torch.testing.assert_close(dense_output, bias.expand_as(dense_output), atol=0, rtol=0)


def test_sparse_attention_rejects_unsupported_query_key_length_pair():
    config = tiny_config(
        num_hidden_layers=1,
        dense_attention_every_n_layers=None,
        blocksparse_block_size=4,
        blocksparse_num_local_blocks=2,
    )
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    with torch.inference_mode():
        prefill = model(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            use_cache=True,
        )
        decoded = model(
            input_ids=torch.tensor([[5]]),
            attention_mask=torch.ones(1, 5, dtype=torch.long),
            position_ids=torch.tensor([[4]]),
            cache=prefill.cache,
            use_cache=True,
        )
    assert decoded.logits.shape == (1, 1, config.vocab_size)

    with torch.inference_mode(), pytest.raises(ValueError, match="prefill .* single-token decode"):
        model(
            input_ids=torch.tensor([[5, 6]]),
            attention_mask=torch.ones(1, 6, dtype=torch.long),
            position_ids=torch.tensor([[4, 5]]),
            cache=prefill.cache,
            use_cache=True,
        )
    assert prefill.cache.get_seq_length() == 5

    next_token = torch.tensor([[6]])
    with torch.inference_mode(), pytest.raises(ValueError, match="complete key sequence"):
        model(input_ids=next_token, attention_mask=torch.ones(1, 5), cache=prefill.cache)
    assert prefill.cache.get_seq_length() == 5
    with torch.inference_mode():
        decoded = model(
            input_ids=next_token,
            attention_mask=torch.ones(1, 6, dtype=torch.long),
            cache=prefill.cache,
        )
    assert decoded.cache.get_seq_length() == 6


def test_sparse_attention_rejects_static_cache_before_writing():
    config = tiny_config()
    model = Phi3SmallForCausalLM(config).eval()
    cache = StaticCache(config, max_cache_len=16)

    with torch.inference_mode(), pytest.raises(ValueError, match="requires a growing cache"):
        model(input_ids=torch.tensor([[1, 2, 3]]), cache=cache)
    assert not cache.is_initialized


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")),
    ],
)
def test_sparse_bf16_attention_keeps_score_differences_before_softmax(device):
    config = tiny_config(hidden_size=4, num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1)
    attention = Phi3SmallForCausalLM(config).eval().model.layers[0].self_attn
    options = {"device": device, "dtype": torch.bfloat16}
    query = torch.tensor([[[[16.0, 1.0, 0.0, 0.0]]]], **options)
    keys = torch.tensor([[[[16.0, 0.0, 0.0, 0.0], [16.0, 0.5, 0.0, 0.0]]]], **options)
    values = torch.tensor([[[[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]], **options)

    actual = _block_sparse_attention(attention, query, keys, values, None, scaling=0.25)
    scores = (query.double() @ keys.double().transpose(-1, -2)) * 0.25
    expected = (scores.softmax(-1) @ values.double()).to(torch.bfloat16).transpose(1, 2)

    assert expected[0, 0, 0, 0] != 0.5
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_sparse_training_uses_the_released_attention_without_dropout():
    config = tiny_config(attention_dropout_prob=1.0)
    model = Phi3SmallForCausalLM(config)
    attention = model.model.layers[0].self_attn
    query = torch.zeros(1, config.attention_heads, 1, config.head_dim)
    key = torch.zeros(1, config.key_value_heads, 1, config.head_dim)
    value = torch.ones_like(key)

    output = _block_sparse_attention(attention, query, key, value, None, scaling=0.25)

    torch.testing.assert_close(output, torch.ones_like(output), atol=0, rtol=0)


def test_embedding_replacement_is_used_for_input_ids():
    torch.manual_seed(53)
    config = tiny_config(num_hidden_layers=1)
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval()
    original = model.get_input_embeddings()
    assert original is model.model.token_embedding

    replacement = torch.nn.Embedding(config.vocab_size, config.hidden_size)
    with torch.no_grad():
        replacement.weight.copy_(torch.randn_like(replacement.weight))
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.model.token_embedding is replacement

    calls = {"original": 0, "replacement": 0}
    handles = [
        original.register_forward_hook(lambda *_: calls.__setitem__("original", calls["original"] + 1)),
        replacement.register_forward_hook(
            lambda *_: calls.__setitem__("replacement", calls["replacement"] + 1)
        ),
    ]
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([[2, 5]]), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    assert calls == {"original": 0, "replacement": 1}


def test_default_rope_phase_tables_and_logits_use_fp32():
    torch.manual_seed(59)
    config = tiny_config(num_hidden_layers=1)
    config._attn_implementation = "eager"
    model = Phi3SmallForCausalLM(config).eval().to(torch.bfloat16)
    ids = torch.tensor([[1, 2, 3, 4]])
    positions = torch.arange(ids.shape[1]).unsqueeze(0)
    with torch.inference_mode():
        embedded = model.model.token_embedding(ids) * config.mup_embedding_multiplier
        cos, sin = model.model.rotary_emb(embedded, positions)
        logits = model(input_ids=ids, use_cache=False).logits
    assert cos.dtype is torch.float32
    assert sin.dtype is torch.float32
    assert logits.dtype is torch.float32
    assert torch.isfinite(logits).all()


def test_training_preserves_token_positions_in_hidden_states_and_cache():
    model = Phi3SmallForCausalLM(tiny_config(num_hidden_layers=2)).train()
    randomize(model)
    ids = torch.tensor([[3, 5, 7, 9, 11, 13]])
    mask = torch.ones_like(ids)
    prefix = model(ids[:, :-1], attention_mask=mask[:, :-1], output_hidden_states=True, use_cache=True)
    assert prefix.cache.get_seq_length() == 5
    assert len(prefix.hidden_states) == 3
    assert all(state.shape[1] == 5 for state in prefix.hidden_states)

    step = model(ids[:, -1:], attention_mask=mask, cache=prefix.cache, use_cache=True)
    assert step.cache.get_seq_length() == 6
    step.logits[..., 0].sum().backward()
    assert model.model.layers[0].self_attn.fused_qkv.weight.grad.isfinite().all()
    with torch.no_grad():
        full = model(ids, attention_mask=mask, use_cache=False)
    torch.testing.assert_close(step.logits[:, -1], full.logits[:, -1], atol=2e-5, rtol=2e-5)


def test_null_mup_embedding_multiplier_disables_scaling():
    model = Phi3SmallForCausalLM(tiny_config(mup_embedding_multiplier=None)).eval()
    ids = torch.tensor([[3, 5, 7]])
    with torch.inference_mode():
        outputs = model(ids, output_hidden_states=True, use_cache=False)
    torch.testing.assert_close(outputs.hidden_states[0], model.model.token_embedding(ids))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two accelerators")
def test_mixed_placement_masks_logits_on_the_output_device():
    from gptqmodel.utils.model import simple_dispatch_model
    from gptqmodel.weight_loader import Placement

    model = Phi3SmallForCausalLM(tiny_config(num_hidden_layers=2)).eval()
    randomize(model)
    model.to("cuda:0")
    ids = torch.tensor([[3, 5, 7, 9, 11, 13]], device="cuda:0")
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
    simple_dispatch_model(
        model, Placement({"": "cuda:0", "model.layers.1": "cuda:1", "dummy_tokens_mask": "cuda:1"})
    )
    assert model.model.layers[1].self_attn.fused_qkv.weight.device == torch.device("cuda:1")
    with torch.inference_mode():
        prefix = model(ids[:, :-1], use_cache=True)
        step = model(ids[:, -1:], cache=prefix.cache, use_cache=True)
    assert model.dummy_tokens_mask.device == torch.device("cuda:1")
    assert step.logits[0, 0, 31] == torch.finfo(torch.float32).min
    torch.testing.assert_close(prefix.logits, expected[:, :-1], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(step.logits, expected[:, -1:], atol=2e-5, rtol=2e-5)


def test_mlp_down_initialization_respects_depth_and_loaded_weights(tmp_path):
    torch.manual_seed(61)
    config = tiny_config(hidden_size=64, ff_intermediate_size=128, num_hidden_layers=2)
    model = Phi3SmallForCausalLM(config)
    with torch.no_grad():
        model.model.layers[0].mlp.down.weight.fill_(0.125)
    model.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    tensors = load_file(str(path))
    missing = "model.layers.1.mlp.down.weight"
    del tensors[missing]
    save_file(tensors, path, metadata={"format": "pt"})
    loaded, info = Phi3SmallQModel.loader.from_pretrained(tmp_path, output_loading_info=True)
    assert set(info["missing_keys"]) == {missing}
    torch.testing.assert_close(loaded.model.layers[0].mlp.down.weight, model.model.layers[0].mlp.down.weight)
    expected_std = config.initializer_range / math.sqrt(2 * config.layers_hidden)
    assert loaded.model.layers[1].mlp.down.weight.std().item() == pytest.approx(expected_std, rel=0.05)
