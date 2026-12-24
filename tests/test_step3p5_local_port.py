# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tiny synthetic qualification for Step-3.5-Flash without a real checkpoint."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from gptqmodel import BACKEND, GPTQModel
from gptqmodel.models.base import _LAYER_TYPE_REPLAY_KWARGS_KEY
from gptqmodel.models.definitions.step3p5 import Step3p5QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.step3p5.configuration_step3p5 import Step3p5Config
from gptqmodel.models.ports.step3p5.modeling_step3p5 import (
    Step3p5Attention,
    Step3p5ForCausalLM,
    Step3p5MLP,
    Step3p5MoE,
    Step3p5Router,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import (
    AWQConfig,
    CalibrationConfig,
    GPTQConfig,
    QuantizeConfig,
)
from gptqmodel.utils.hf import load_model_config, resolve_trust_remote_code


_INFERENCE_DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU unavailable")
    ),
]


def tiny_config(**overrides):
    values = {
        "vocab_size": 48,
        "hidden_size": 16,
        "intermediate_size": 32,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_attention_groups": 2,
        "head_dim": 8,
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "share_expert_dim": 16,
        "max_seq_len": 262144,
        "max_position_embeddings": 262144,
        "layer_types": [
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "sliding_window": 4,
        "moe_layers_enum": "1,2,3",
        "rope_theta": [5_000_000.0, 10_000.0, 10_000.0, 5_000_000.0],
        "partial_rotary_factors": [0.5, 1.0, 1.0, 0.5],
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 2.0,
            "original_max_position_embeddings": 131072,
            "low_freq_factor": 1.0,
            "high_freq_factor": 32.0,
        },
        "yarn_only_types": ["full_attention"],
        "attention_other_setting": {
            "num_attention_heads": 6,
            "num_attention_groups": 2,
            "head_dim": 8,
        },
        "swiglu_limits": [0.0, 7.0, 7.0, 7.0],
        "swiglu_limits_shared": [0.0, 0.0, 0.0, 16.0],
        "use_rope_layers": [],
        "moe_router_scaling_factor": 3.0,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    values.update(overrides)
    config = Step3p5Config(**values)
    config._attn_implementation = "eager"
    return config


def tiny_model(**overrides):
    torch.manual_seed(271)
    model = Step3p5ForCausalLM(tiny_config(**overrides)).eval()
    model.set_attn_implementation("eager")
    return model


def published_config():
    layer_types = [
        "full_attention" if index % 4 == 0 else "sliding_attention"
        for index in range(48)
    ]
    full = [index for index, kind in enumerate(layer_types) if kind == "full_attention"]
    return Step3p5Config(
        architectures=["Step3p5ForCausalLM"],
        model_type="step3p5",
        vocab_size=128896,
        hidden_size=4096,
        intermediate_size=11264,
        num_hidden_layers=45,
        max_seq_len=262144,
        max_position_embeddings=262144,
        num_attention_heads=64,
        num_attention_groups=8,
        head_dim=128,
        moe_num_experts=288,
        moe_top_k=8,
        moe_intermediate_size=1280,
        share_expert_dim=1280,
        rms_norm_eps=1e-5,
        layer_types=layer_types,
        sliding_window=512,
        moe_layers_enum=",".join(str(index) for index in range(3, 45)),
        num_nextn_predict_layers=3,
        rope_theta=[5_000_000.0 if index in full else 10_000.0 for index in range(48)],
        partial_rotary_factors=[0.5 if index in full else 1.0 for index in range(48)],
        rope_scaling={
            "rope_type": "llama3",
            "factor": 2.0,
            "original_max_position_embeddings": 131072,
            "low_freq_factor": 1.0,
            "high_freq_factor": 32.0,
        },
        yarn_only_types=["full_attention"],
        attention_other_setting={
            "attention_type": "sliding_attention",
            "num_attention_heads": 96,
            "num_attention_groups": 8,
            "head_dim": 128,
        },
        swiglu_limits=[7.0 if index in (43, 44) else 0.0 for index in range(48)],
        swiglu_limits_shared=[16.0 if index == 44 else 0.0 for index in range(48)],
        use_rope_layers=[],
        moe_router_scaling_factor=3.0,
        moe_router_activation="sigmoid",
        norm_expert_weight=True,
        use_moe=True,
        use_moe_router_bias=True,
        need_fp32_gate=True,
        use_qk_norm=True,
        use_head_wise_attn_gate=True,
        zero_centered=True,
        sink=False,
        moe_layer_offset=0,
        moe_every_n_layer=1,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=[1, 2, 128007],
    )


def write_tokenizer(path):
    tokenizer = Tokenizer(
        WordLevel(
            {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 48)}},
            unk_token="<unk>",
        )
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    ).save_pretrained(path)


def _double_state(model):
    return {name: value.detach().double() for name, value in model.state_dict().items()}


def _key(prefix, name):
    return f"{prefix}.{name}" if prefix else name


def _oracle_rms(x, weight, eps):
    values = x.double()
    variance = values.square().mean(dim=-1, keepdim=True)
    return values * torch.rsqrt(variance + eps) * (1.0 + weight.double())


def _oracle_rope_tables(config, kind, positions):
    parameters = config.rope_parameters[kind]
    head_dim = config.sliding_attention_head_dim if kind == "sliding_attention" else config.head_dim
    width = int(head_dim * float(parameters["partial_rotary_factor"]))
    powers = torch.arange(0, width, 2, dtype=torch.float64) / width
    theta = float(parameters["rope_theta"])
    inv_freq = theta ** (-powers)
    if parameters["rope_type"] == "llama3":
        factor = float(parameters["factor"])
        original = float(parameters["original_max_position_embeddings"])
        low_factor = float(parameters["low_freq_factor"])
        high_factor = float(parameters["high_freq_factor"])
        wavelength = 2.0 * torch.pi / inv_freq
        low_wavelength = original / low_factor
        high_wavelength = original / high_factor
        scaled = torch.where(wavelength > low_wavelength, inv_freq / factor, inv_freq)
        smooth = (original / wavelength - low_factor) / (high_factor - low_factor)
        smoothed = (1.0 - smooth) * scaled / factor + smooth * scaled
        medium = (wavelength >= high_wavelength) & (wavelength <= low_wavelength)
        inv_freq = torch.where(medium, smoothed, scaled)
    phase = positions.double().unsqueeze(-1) * inv_freq
    angles = torch.cat((phase, phase), dim=-1)
    return angles.cos(), angles.sin()


def _oracle_rope(x, cos, sin):
    width = cos.shape[-1]
    rotated = x[..., :width]
    passed = x[..., width:]
    left, right = rotated.chunk(2, dim=-1)
    rotate_half = torch.cat((-right, left), dim=-1)
    out = rotated * cos.unsqueeze(1) + rotate_half * sin.unsqueeze(1)
    return torch.cat((out, passed), dim=-1) if passed.shape[-1] else out


def _oracle_allowed(config, layer_idx, positions, attention_mask=None):
    query = positions.unsqueeze(-1)
    key = positions.unsqueeze(-2)
    allowed = key <= query
    if config.layer_types[layer_idx] == "sliding_attention":
        allowed = allowed & ((query - key) < config.sliding_window)
    if attention_mask is not None:
        allowed = allowed & attention_mask.bool()[:, None, :]
    return allowed[:, None, :, :]


def _oracle_attention_values(normed, state, prefix, config, layer_idx, positions, allowed):
    q_key = _key(prefix, "q.weight")
    k_key = _key(prefix, "k.weight")
    v_key = _key(prefix, "v.weight")
    o_key = _key(prefix, "out.weight")
    heads = (
        config.sliding_attention_heads
        if config.layer_types[layer_idx] == "sliding_attention"
        else config.attention_heads
    )
    kv_heads = (
        config.sliding_attention_key_value_heads
        if config.layer_types[layer_idx] == "sliding_attention"
        else config.key_value_heads
    )
    head_dim = (
        config.sliding_attention_head_dim
        if config.layer_types[layer_idx] == "sliding_attention"
        else config.head_dim
    )
    batch, length, _ = normed.shape
    query = F.linear(normed, state[q_key]).view(batch, length, heads, head_dim).transpose(1, 2)
    key = F.linear(normed, state[k_key]).view(batch, length, kv_heads, head_dim).transpose(1, 2)
    value = F.linear(normed, state[v_key]).view(batch, length, kv_heads, head_dim).transpose(1, 2)
    if config.use_qk_norm:
        query = _oracle_rms(query, state[_key(prefix, "q_norm.weight")], config.rms_norm_eps)
        key = _oracle_rms(key, state[_key(prefix, "k_norm.weight")], config.rms_norm_eps)
    if config.use_rope_layers[layer_idx]:
        kind = config.layer_types[layer_idx]
        cos, sin = _oracle_rope_tables(config, kind, positions)
        query = _oracle_rope(query, cos, sin)
        key = _oracle_rope(key, cos, sin)
    groups = heads // kv_heads
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    scores = (query @ key.transpose(-1, -2)) / head_dim**0.5
    scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1)
    context = (weights @ value).transpose(1, 2).contiguous()
    if config.use_head_wise_attn_gate:
        gate = torch.sigmoid(F.linear(normed, state[_key(prefix, "gate.weight")]))
        context = context * gate.unsqueeze(-1)
    return F.linear(context.reshape(batch, length, -1), state[o_key])


def _oracle_mlp(x, state, prefix, limit):
    x = x.double()
    gate = F.linear(x, state[_key(prefix, "gate.weight")])
    up = F.linear(x, state[_key(prefix, "up.weight")])
    gate = F.silu(gate)
    if limit and limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return F.linear(gate * up, state[_key(prefix, "down.weight")])


def _oracle_moe(x, state, prefix, config, layer_idx):
    tokens = x.double().reshape(-1, config.hidden_size)
    router_weight = state[_key(prefix, "router.weight")]
    router_bias = state[_key(prefix, "router_bias")]
    probabilities = torch.sigmoid(F.linear(tokens, router_weight))
    selection = probabilities + router_bias
    selected = torch.argsort(selection, dim=-1, descending=True, stable=True)[..., : config.experts_per_token]
    weights = probabilities.gather(-1, selected)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * config.moe_router_scaling_factor

    gate_weight = state[_key(prefix, "experts.gate")]
    up_weight = state[_key(prefix, "experts.up")]
    down_weight = state[_key(prefix, "experts.down")]
    limit = config.swiglu_limits[layer_idx]
    output = torch.zeros_like(tokens)
    for expert_idx in range(config.experts):
        slot, token = torch.where(selected.transpose(0, 1) == expert_idx)
        if token.numel() == 0:
            continue
        expert_input = tokens[token]
        gate = F.silu(F.linear(expert_input, gate_weight[expert_idx]))
        up = F.linear(expert_input, up_weight[expert_idx])
        if limit and limit > 0:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        expert_output = F.linear(gate * up, down_weight[expert_idx])
        output.index_add_(0, token, expert_output * weights[token, slot, None])
    shared = _oracle_mlp(
        tokens,
        state,
        _key(prefix, "shared_experts"),
        config.swiglu_limits_shared[layer_idx],
    )
    return (output + shared).reshape_as(x)


def oracle_logits(model, ids, attention_mask=None, position_ids=None):
    config = model.config
    state = _double_state(model)
    batch, length = ids.shape
    if position_ids is None:
        position_ids = torch.arange(length).unsqueeze(0).expand(batch, -1)
    hidden = state["model.token_embedding.weight"][ids]
    for layer_idx in range(config.layers_hidden):
        prefix = f"model.layers.{layer_idx}"
        normed = _oracle_rms(
            hidden, state[f"{prefix}.input_layernorm.weight"], config.rms_norm_eps
        )
        allowed = _oracle_allowed(config, layer_idx, position_ids, attention_mask)
        attended = _oracle_attention_values(
            normed, state, f"{prefix}.self_attn", config, layer_idx, position_ids, allowed
        )
        hidden = hidden + attended
        normed = _oracle_rms(
            hidden, state[f"{prefix}.post_attention_layernorm.weight"], config.rms_norm_eps
        )
        if config.use_moe and layer_idx in config.moe_layers:
            updated = _oracle_moe(normed, state, f"{prefix}.mlp", config, layer_idx)
        else:
            updated = _oracle_mlp(
                normed,
                state,
                f"{prefix}.mlp",
                config.swiglu_limits_shared[layer_idx],
            )
        hidden = hidden + updated
    hidden = _oracle_rms(hidden, state["model.norm.weight"], config.rms_norm_eps)
    return F.linear(hidden, state["lm_head.weight"])


def released_state_dict(model):
    result = {}
    for name, value in model.state_dict().items():
        if name == "model.token_embedding.weight":
            released = "model.embed_tokens.weight"
        elif name == "model.norm.weight" or name == "lm_head.weight":
            released = name
        elif name.startswith("model.layers."):
            _, _, index, rest = name.split(".", 3)
            prefix = f"model.layers.{index}"
            replacements = (
                (".self_attn.q.weight", ".self_attn.q_proj.weight"),
                (".self_attn.k.weight", ".self_attn.k_proj.weight"),
                (".self_attn.v.weight", ".self_attn.v_proj.weight"),
                (".self_attn.out.weight", ".self_attn.o_proj.weight"),
                (".self_attn.gate.weight", ".self_attn.g_proj.weight"),
                (".mlp.gate.weight", ".mlp.gate_proj.weight"),
                (".mlp.up.weight", ".mlp.up_proj.weight"),
                (".mlp.down.weight", ".mlp.down_proj.weight"),
                (f"{prefix}.mlp.router.weight", f"{prefix}.moe.gate.weight"),
                (f"{prefix}.mlp.router_bias", f"{prefix}.moe.router_bias"),
                (f"{prefix}.mlp.experts.gate", f"{prefix}.moe.gate_proj.weight"),
                (f"{prefix}.mlp.experts.up", f"{prefix}.moe.up_proj.weight"),
                (f"{prefix}.mlp.experts.down", f"{prefix}.moe.down_proj.weight"),
                (f"{prefix}.mlp.shared_experts.gate.weight", f"{prefix}.share_expert.gate_proj.weight"),
                (f"{prefix}.mlp.shared_experts.up.weight", f"{prefix}.share_expert.up_proj.weight"),
                (f"{prefix + '.mlp.shared_experts.down.weight'}", f"{prefix}.share_expert.down_proj.weight"),
            )
            released = name
            for old, new in replacements:
                if old.startswith(".") and name.endswith(old):
                    released = prefix + new
                    break
                if old == name:
                    released = new
                    break
        else:
            raise AssertionError(f"Unmapped canonical tensor {name}")
        assert released not in result, released
        result[released] = value.clone()
    return result


def test_published_config_normalization_and_roundtrip():
    config = published_config()
    assert config.vocab == 128896
    assert config.layers_hidden == 45
    assert config.max_position_embeddings == 262144
    assert config.attention_heads == 64
    assert config.key_value_heads == 8
    assert config.experts == 288
    assert config.experts_per_token == 8
    assert config.share_expert_dim == 1280
    assert len(config.layer_types) == 48
    assert config.layer_types[0] == "full_attention"
    assert config.layer_types[1] == "sliding_attention"
    assert config.layer_types[4] == "full_attention"
    assert config.moe_layers == tuple(range(3, 45))
    assert config.sliding_attention_heads == 96
    assert config.sliding_attention_key_value_heads == 8
    assert config.sliding_attention_head_dim == 128
    assert config.swiglu_limits[43:45] == [7.0, 7.0]
    assert config.swiglu_limits_shared[44] == 16.0
    assert config.use_rope_layers == [True] * 45
    assert config.rope_parameters["full_attention"] == {
        "rope_type": "llama3",
        "factor": 2.0,
        "original_max_position_embeddings": 131072,
        "low_freq_factor": 1.0,
        "high_freq_factor": 32.0,
        "rope_theta": 5_000_000.0,
        "partial_rotary_factor": 0.5,
    }
    assert config.rope_parameters["sliding_attention"]["rope_type"] == "default"
    assert config.rope_parameters["sliding_attention"]["rope_theta"] == 10_000.0
    assert config.rope_parameters["sliding_attention"]["partial_rotary_factor"] == 1.0

    restored = Step3p5Config.from_dict(config.to_dict())
    assert restored.vocab == config.vocab
    assert restored.layers_hidden == config.layers_hidden
    assert restored.max_position_embeddings == config.max_position_embeddings
    assert restored.rope_parameters == config.rope_parameters
    assert restored.moe_layers == config.moe_layers
    assert restored.swiglu_limits == config.swiglu_limits
    assert restored.swiglu_limits_shared == config.swiglu_limits_shared


def test_constructor_defaults_and_hybrid_policy_are_not_guessed():
    config = Step3p5Config()
    assert config.vocab == 128815
    assert config.layers_hidden == 45
    assert config.max_seq_len == 128000
    assert config.max_position_embeddings == 128000
    assert config.layer_types is None
    assert config.sliding_window is None
    assert config.experts == 288
    assert config.experts_per_token == 8
    with pytest.raises(ValueError, match="explicit layer_types"):
        Step3p5ForCausalLM(config)


def test_sliding_window_required_only_for_sliding_backbone():
    with pytest.raises(ValueError, match="sliding_window"):
        tiny_model(sliding_window=None)

    model = tiny_model(
        layer_types=["full_attention"] * 4,
        rope_theta=10_000.0,
        partial_rotary_factors=[0.5] * 4,
        sliding_window=None,
    )
    assert model(torch.tensor([[1, 2]]), use_cache=True).logits.shape == (1, 2, 48)


def test_config_rejects_aliases_conflicts_and_bad_schedules():
    assert Step3p5Config(num_attention_groups=4).key_value_heads == 4
    assert Step3p5Config(num_key_value_heads=4).key_value_heads == 4
    assert Step3p5Config(key_value_heads=4).key_value_heads == 4
    with pytest.raises(ValueError, match="Conflicting num_attention_groups"):
        Step3p5Config(num_attention_groups=8, num_key_value_heads=4)
    with pytest.raises(ValueError, match="Conflicting key_value_heads"):
        Step3p5Config(num_attention_groups=8, key_value_heads=4)
    with pytest.raises(ValueError, match="Conflicting key_value_heads"):
        Step3p5Config(num_key_value_heads=4, key_value_heads=8)
    with pytest.raises(ValueError, match="Conflicting max_seq_len"):
        Step3p5Config(max_seq_len=32, max_position_embeddings=64)
    with pytest.raises(ValueError, match="Conflicting moe_num_experts"):
        Step3p5Config(moe_num_experts=4, experts=5)
    with pytest.raises(ValueError, match="Conflicting share_expert_dim"):
        Step3p5Config(share_expert_dim=8, share_expert_dims=16)
    with pytest.raises(ValueError, match="rope_parameters and legacy rope_scaling"):
        Step3p5Config(
            rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 10000}},
            rope_scaling={"rope_type": "default"},
        )
    with pytest.raises(ValueError, match="rope_theta conflicts"):
        Step3p5Config(
            num_hidden_layers=1,
            moe_layers_enum="",
            layer_types=["full_attention"],
            rope_theta=[10000.0],
            rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 5000.0}},
        )
    with pytest.raises(ValueError, match="Unsupported layer_types"):
        Step3p5Config(num_hidden_layers=1, layer_types=["linear_attention"])
    with pytest.raises(
        ValueError, match="layer_types must have length"
    ):
        Step3p5Config(num_hidden_layers=2, layer_types=["full_attention"])
    with pytest.raises(
        ValueError, match="moe_layers_enum contains duplicate"
    ):
        Step3p5Config(
            num_hidden_layers=3, layer_types=["full_attention"] * 3, moe_layers_enum="1,1"
        )
    with pytest.raises(
        ValueError, match="outside"
    ):
        Step3p5Config(
            num_hidden_layers=3, layer_types=["full_attention"] * 3, moe_layers_enum="3"
        )

    aliases = Step3p5Config(
        num_hidden_layers=2,
        layer_types=["full_attention", "sliding_attention"],
        moe_layers_enum="",
        experts=6,
        experts_per_token=3,
        share_expert_dims=24,
        sliding_window=8,
        rope_theta=[5_000_000.0, 10_000.0],
        partial_rotary_factors=[0.5, 1.0],
        rope_scaling={
            "rope_type": "llama3",
            "factor": 2.0,
            "original_max_position_embeddings": 131072,
            "low_freq_factor": 1.0,
            "high_freq_factor": 32.0,
        },
        yarn_only_types=["full_attention"],
    )
    assert aliases.experts == 6
    assert aliases.experts_per_token == 3
    assert aliases.share_expert_dim == 24
    payload = aliases.to_dict()
    assert payload["moe_num_experts"] == 6
    assert payload["moe_top_k"] == 3
    assert payload["share_expert_dim"] == 24
    assert payload["rope_parameters"]["full_attention"]["rope_type"] == "llama3"
    assert payload["rope_parameters"]["sliding_attention"]["rope_type"] == "default"

    nested = Step3p5Config(
        num_hidden_layers=2,
        moe_layers_enum="",
        layer_types=["full_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {
                "rope_type": "llama3",
                "factor": 2.0,
                "original_max_position_embeddings": 131072,
                "low_freq_factor": 1.0,
                "high_freq_factor": 32.0,
                "rope_theta": 5_000_000.0,
                "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10_000.0,
                "partial_rotary_factor": 1.0,
            },
        },
    )
    restored_nested = Step3p5Config.from_dict(nested.to_dict())
    assert restored_nested.rope_parameters == nested.rope_parameters

    short = Step3p5Config(
        num_hidden_layers=5,
        layer_types=["sliding_attention"] * 5,
        rope_theta=[10_000.0] * 5,
        partial_rotary_factors=[1.0] * 5,
        rope_scaling=None,
        yarn_only_types=None,
    )
    assert short.moe_layers == (3, 4)
    dense_only = Step3p5Config(
        num_hidden_layers=1,
        layer_types=["full_attention"],
        use_moe=False,
        rope_theta=[10_000.0],
        partial_rotary_factors=[1.0],
        rope_scaling=None,
        yarn_only_types=None,
    )
    assert dense_only.moe_layers == ()


def test_sliding_rotary_uses_its_attention_head_width():
    settings = {"num_attention_heads": 6, "num_attention_groups": 2, "head_dim": 4}
    model = tiny_model(
        attention_other_setting=settings,
        rope_scaling=None,
        rope_parameters={
            "full_attention": {"rope_type": "default"},
            "sliding_attention": {"rope_type": "linear", "factor": 2.0},
        },
    )
    expected = torch.tensor([0.5, 0.005])
    torch.testing.assert_close(model.model.rotary_emb.sliding_attention_inv_freq, expected)
    restored = Step3p5Config.from_dict(model.config.to_dict())
    assert Step3p5ForCausalLM(restored).model.layers[1].self_attn.head_dim == 4

    with pytest.raises(ValueError, match="RoPE width for sliding_attention"):
        tiny_config(
            attention_other_setting={**settings, "head_dim": 6},
            partial_rotary_factors=[0.5] * 4,
        )


def test_published_meta_inventory_excludes_mtp_and_reports_prefixes():
    config = published_config()
    with torch.device("meta"):
        model = Step3p5QModel.loader.from_config(config, dtype=torch.bfloat16)
    state = model.state_dict()
    assert len(model.model.layers) == 45
    assert not any(name.startswith("model.layers.45.") for name in state)
    assert state["model.token_embedding.weight"].shape == (128896, 4096)
    assert state["model.layers.0.self_attn.q.weight"].shape == (8192, 4096)
    assert state["model.layers.1.self_attn.q.weight"].shape == (12288, 4096)
    assert state["model.layers.1.self_attn.k.weight"].shape == (1024, 4096)
    assert state["model.layers.3.mlp.router.weight"].shape == (288, 4096)
    assert state["model.layers.3.mlp.router_bias"].shape == (288,)
    assert state["model.layers.3.mlp.router_bias"].dtype == torch.float32
    assert state["model.layers.3.mlp.experts.gate"].shape == (288, 1280, 4096)
    assert state["model.layers.3.mlp.experts.down"].shape == (
        288,
        4096,
        1280,
    )
    assert state["lm_head.weight"].shape == (128896, 4096)

    # Backbone keys in the pinned model.safetensors.index.json (see NOTICE).
    released_keys = sorted(released_state_dict(model))
    assert len(released_keys) == 753
    assert hashlib.sha256("\n".join(released_keys).encode()).hexdigest() == (
        "1d00f729270fc8112881fe8dd07e8ad8dcf19ccb3e9c04579268a6dd9776a645"
    )

    wrapper = Step3p5QModel(model=model, quantized=False, quantize_config=None)
    assert wrapper.out_of_model_tensors == {
        "prefixes": ["model.layers.45", "model.layers.46", "model.layers.47"]
    }
    assert Step3p5QModel.dynamic_expert_index == "experts"
    assert Step3p5QModel.pre_lm_head_norm_module == "model.norm"


def test_attention_full_and_sliding_match_independent_oracle():
    config = tiny_config(
        num_hidden_layers=1,
        layer_types=["full_attention"],
        moe_layers_enum="",
        use_moe=False,
        swiglu_limits=[0.0],
        swiglu_limits_shared=[0.0],
        rope_theta=[5_000_000.0],
        partial_rotary_factors=[0.5],
        max_seq_len=262144,
        max_position_embeddings=262144,
    )
    torch.manual_seed(13)
    attention = Step3p5Attention(config, 0).double().eval()
    hidden = torch.randn(1, 5, config.hidden_size, dtype=torch.float64)
    positions = torch.tensor([[0, 1, 131071, 131072, 262143]])
    state = {name: value.detach() for name, value in attention.state_dict().items()}
    allowed = _oracle_allowed(config, 0, positions)
    expected = _oracle_attention_values(
        hidden, state, "", config, 0, positions, allowed
    )
    cos, sin = _oracle_rope_tables(config, "full_attention", positions)
    with torch.no_grad():
        actual, _ = attention(
            hidden,
            (cos, sin),
            attention_mask=allowed,
        )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    sliding_config = tiny_config(
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        moe_layers_enum="",
        use_moe=False,
        swiglu_limits=[0.0],
        swiglu_limits_shared=[0.0],
        rope_theta=[10_000.0],
        partial_rotary_factors=[1.0],
        max_seq_len=64,
        max_position_embeddings=64,
    )
    torch.manual_seed(17)
    sliding = Step3p5Attention(sliding_config, 0).double().eval()
    hidden = torch.randn(2, 5, sliding_config.hidden_size, dtype=torch.float64)
    positions = torch.arange(5).unsqueeze(0).expand(2, -1)
    state = {name: value.detach() for name, value in sliding.state_dict().items()}
    allowed = _oracle_allowed(sliding_config, 0, positions)
    expected = _oracle_attention_values(
        hidden, state, "", sliding_config, 0, positions, allowed
    )
    cos, sin = _oracle_rope_tables(sliding_config, "sliding_attention", positions)
    with torch.no_grad():
        actual, _ = sliding(
            hidden,
            (cos, sin),
            attention_mask=allowed,
        )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("attention_mask", [None, "left_padding"])
def test_full_decoder_matches_independent_float64_oracle(attention_mask):
    model = tiny_model()
    ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]],
        dtype=torch.long,
    )
    mask = None
    positions = None
    if attention_mask == "left_padding":
        mask = torch.tensor(
            [[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]],
            dtype=torch.long,
        )
        positions = torch.tensor(
            [[0, 0, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5]],
            dtype=torch.long,
        )
    with torch.no_grad():
        actual = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    expected = oracle_logits(model, ids, attention_mask=mask, position_ids=positions)
    start = 2 if attention_mask == "left_padding" else 0
    torch.testing.assert_close(
        actual[:, start:].double(), expected[:, start:], rtol=2e-5, atol=2e-5
    )


def test_router_bias_is_selection_only_and_ties_are_stable():
    config = tiny_config(
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        moe_layers_enum="0",
        moe_num_experts=4,
        moe_top_k=2,
        swiglu_limits=[0.0],
        swiglu_limits_shared=[0.0],
        rope_theta=[10_000.0],
        partial_rotary_factors=[1.0],
    )
    router = Step3p5Router(config)
    with torch.no_grad():
        router.weight.zero_()
    hidden = torch.zeros(1, 3, config.hidden_size)
    _, weights, selected = router(hidden, torch.tensor([0.0, 10.0, 0.0, 0.0]))
    assert selected.tolist() == [[1, 0], [1, 0], [1, 0]]
    torch.testing.assert_close(weights, torch.full_like(weights, 1.5), rtol=0, atol=0)
    _, weights, selected = router(hidden, torch.zeros(4))
    assert selected.tolist() == [[0, 1], [0, 1], [0, 1]]
    torch.testing.assert_close(weights, torch.full_like(weights, 1.5), rtol=0, atol=0)


@pytest.mark.parametrize("device", _INFERENCE_DEVICES)
@pytest.mark.parametrize("use_bias", [False, True], ids=["no_bias", "bias"])
def test_softmax_router_matches_release_weighting(use_bias, device):
    config = tiny_config(moe_router_activation="softmax", use_moe_router_bias=use_bias)
    router = Step3p5Router(config).to(device)
    hidden = torch.zeros(1, 1, config.hidden_size, device=device)
    hidden[..., 0] = 1
    raw_logits = torch.tensor([2.0, 1.0, 0.0, -1.0], device=device)
    with torch.no_grad():
        router.weight.zero_()
        router.weight[:, 0] = raw_logits

    if use_bias:
        bias = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)
        expected_indices = [[3, 0]]
        chosen = raw_logits.double().sigmoid()[[3, 0]]
        expected_weights = chosen / chosen.sum()
    else:
        bias = None
        expected_indices = [[0, 1]]
        expected_weights = raw_logits.double().softmax(dim=0)[:2]

    _, weights, selected = router(hidden, bias)
    assert selected.tolist() == expected_indices
    torch.testing.assert_close(
        weights.double(), (3.0 * expected_weights).unsqueeze(0), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("limit", [7.0, 16.0])
def test_swiglu_limits_clamp_gate_max_and_up_symmetric(limit):
    config = tiny_config(
        hidden_size=4,
        intermediate_size=4,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        moe_layers_enum="",
        use_moe=False,
        swiglu_limits=[limit],
        swiglu_limits_shared=[limit],
        rope_theta=[5_000_000.0],
        partial_rotary_factors=[0.5],
    )
    mlp = Step3p5MLP(config, intermediate_size=4, limit=limit)
    identity = torch.eye(4, dtype=torch.float64)
    with torch.no_grad():
        mlp.gate.weight.copy_(identity)
        mlp.up.weight.copy_(identity)
        mlp.down.weight.copy_(identity)
    x = torch.tensor([[[-20.0, -8.0, 8.0, 20.0]]])
    actual = mlp(x)
    expected = _oracle_mlp(
        x, {"gate.weight": identity, "up.weight": identity, "down.weight": identity}, "", limit
    )
    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=1e-6)
    clamped_gate = min(F.silu(torch.tensor(8.0)).item(), limit)
    assert actual[0, 0, 2].item() == pytest.approx(clamped_gate * min(8.0, limit))
    assert actual[0, 0, 3].item() == pytest.approx(limit * limit)


def test_moe_expert_order_shared_sum_and_empty_experts():
    config = tiny_config(
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        moe_layers_enum="0",
        swiglu_limits=[7.0],
        swiglu_limits_shared=[16.0],
        rope_theta=[10_000.0],
        partial_rotary_factors=[1.0],
    )
    torch.manual_seed(41)
    block = Step3p5MoE(config, routed_limit=7.0, shared_limit=16.0).eval()
    with torch.no_grad():
        block.router.weight.zero_()
        block.router_bias.copy_(torch.tensor([10.0, -10.0, -10.0, 10.0]))
        for parameter in (*block.experts.parameters(), *block.shared_experts.parameters()):
            parameter.normal_(std=0.2)
    hidden = torch.randn(2, 3, config.hidden_size)
    actual = block(hidden)
    state = _double_state(block)
    expected = _oracle_moe(hidden, state, "", config, 0)
    torch.testing.assert_close(actual.double(), expected, rtol=2e-5, atol=2e-5)

    _, weights, selected = block.router(hidden.reshape(-1, config.hidden_size), block.router_bias)
    assert selected.tolist() == [[0, 3], [0, 3], [0, 3], [0, 3], [0, 3], [0, 3]]
    torch.testing.assert_close(
        weights,
        torch.full_like(weights, config.moe_router_scaling_factor / 2.0),
        rtol=0,
        atol=1e-6,
    )


def test_layer_specific_swiglu_limits_are_wired():
    config = tiny_config(
        num_hidden_layers=5,
        layer_types=[
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        moe_layers_enum="3,4",
        rope_theta=[5_000_000.0, 10_000.0, 10_000.0, 10_000.0, 5_000_000.0],
        partial_rotary_factors=[0.5, 1.0, 1.0, 1.0, 0.5],
        swiglu_limits=[0.0, 0.0, 0.0, 7.0, 7.0],
        swiglu_limits_shared=[0.0, 0.0, 0.0, 0.0, 16.0],
    )
    model = Step3p5ForCausalLM(config)
    assert model.model.layers[0].mlp.limit is None
    assert model.model.layers[3].mlp.experts.limit == 7.0
    assert model.model.layers[3].mlp.shared_experts.limit is None
    assert model.model.layers[4].mlp.experts.limit == 7.0
    assert model.model.layers[4].mlp.shared_experts.limit == 16.0


@pytest.mark.parametrize("padded", [False, True], ids=["dense", "left_padded"])
def test_calibration_capture_replay_matches_native_hybrid_layers(padded):
    layer_types = [
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
    ]
    config = tiny_config(
        num_hidden_layers=4,
        num_nextn_predict_layers=2,
        layer_types=layer_types,
        rope_theta=[5_000_000.0, 10_000.0, 10_000.0, 5_000_000.0, 10_000.0, 10_000.0],
        partial_rotary_factors=[0.5, 1.0, 1.0, 0.5, 1.0, 1.0],
    )
    torch.manual_seed(314)
    model = Step3p5ForCausalLM(config).eval()
    wrapper = Step3p5QModel(model=model, quantized=False, quantize_config=None)
    if padded:
        input_ids = torch.tensor([[0, 0, 1, 2, 3, 4], [1, 2, 3, 4, 5, 6]])
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    else:
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        attention_mask = torch.ones_like(input_ids)
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    captured = {}
    native_outputs = []

    def capture_first(module, args, kwargs):
        replay_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in ("hidden_states", "attention_mask", "position_ids")
        }
        replay_kwargs = wrapper.capture_first_layer_input_kwargs(
            args=args,
            kwargs=kwargs,
            batch_device=torch.device("cpu"),
            layer_input_kwargs=replay_kwargs,
        )
        replay_kwargs = wrapper.capture_layer_type_replay_kwargs(
            args=args,
            kwargs=kwargs,
            batch_device=torch.device("cpu"),
            layer_input_kwargs=replay_kwargs,
        )
        captured["hidden_states"] = args[0].detach().clone()
        captured["attention_mask"] = kwargs.get("attention_mask")
        captured["kwargs"] = replay_kwargs

    handles = [
        model.model.layers[0].register_forward_pre_hook(capture_first, with_kwargs=True)
    ]
    handles.extend(
        layer.register_forward_hook(
            lambda module, args, output: native_outputs.append(output)
        )
        for layer in model.model.layers
    )
    wrapper.begin_input_capture_example(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
        torch.device("cpu"),
    )
    try:
        with torch.inference_mode():
            model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
    finally:
        for handle in handles:
            handle.remove()
        wrapper.end_input_capture_example()

    layer_type_replay = captured["kwargs"][_LAYER_TYPE_REPLAY_KWARGS_KEY]
    assert layer_type_replay["base_type"] == "full_attention"
    assert set(layer_type_replay["by_type"]) == {
        "full_attention",
        "sliding_attention",
    }
    full_mask = layer_type_replay["by_type"]["full_attention"]["attention_mask"]
    sliding_mask = layer_type_replay["by_type"]["sliding_attention"]["attention_mask"]
    assert full_mask is not None and sliding_mask is not None
    assert not torch.equal(full_mask, sliding_mask)

    hidden_states = captured["hidden_states"]
    for layer, expected in zip(model.model.layers, native_outputs):
        additional_inputs = {
            key: value
            for key, value in captured["kwargs"].items()
            if key not in ("past_key_values", "past_key_value")
        }
        additional_inputs["attention_mask"] = captured["attention_mask"]
        additional_inputs.setdefault(
            "position_ids",
            position_ids,
        )
        additional_inputs["use_cache"] = False
        additional_inputs = wrapper.prepare_layer_replay_kwargs(
            layer=layer,
            layer_input=[hidden_states],
            additional_inputs=additional_inputs,
            target_device=torch.device("cpu"),
        )
        assert not any(key.startswith("_gptqmodel") for key in additional_inputs)
        with torch.inference_mode():
            output = layer(hidden_states, **additional_inputs)
        hidden_states = output[0] if isinstance(output, tuple) else output
        torch.testing.assert_close(hidden_states, expected, rtol=0, atol=0)


def test_prefill_chunked_and_decode_cache_match_full():
    model = tiny_model()
    ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]],
        dtype=torch.long,
    )
    with torch.no_grad():
        full = model(ids, use_cache=False).logits
        first = model(ids[:, :3], use_cache=True)
        first_length = first.cache.get_seq_length()
        second = model(ids[:, 3:6], cache=first.cache, use_cache=True)
        second_length = second.cache.get_seq_length()
        third = model(ids[:, 6:], cache=second.cache, use_cache=True)
        assert first_length == 3
        assert second_length == 6
        assert third.cache.get_seq_length() == 8
        chunked = torch.cat((first.logits, second.logits, third.logits), dim=1)
        torch.testing.assert_close(chunked, full, rtol=2e-5, atol=2e-5)

        cache = None
        pieces = []
        for index in range(ids.shape[1]):
            output = model(ids[:, index : index + 1], cache=cache, use_cache=True)
            cache = output.cache
            pieces.append(output.logits)
        assert cache.get_seq_length() == ids.shape[1]
        decoded = torch.cat(pieces, dim=1)
        torch.testing.assert_close(decoded, full, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("device", _INFERENCE_DEVICES)
@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_static_cache_generation_matches_dynamic(attn_implementation, device):
    model = tiny_model().to(device)
    model.set_attn_implementation(attn_implementation)
    ids = torch.tensor([[0, 0, 4, 5, 6, 7, 8], [11, 12, 13, 14, 15, 16, 17]], device=device)
    options = {
        "attention_mask": ids.ne(0).long(),
        "max_new_tokens": 3,
        "eos_token_id": None,
        "use_cache": True,
        "disable_compile": True,
        "return_dict_in_generate": True,
        "output_scores": True,
    }

    dynamic = model.generate(ids, **options)
    static = model.generate(ids, cache_implementation="static", **options)

    assert torch.equal(static.sequences, dynamic.sequences)
    assert len(static.scores) == len(dynamic.scores) == 3
    torch.testing.assert_close(static.scores, dynamic.scores, rtol=2e-5, atol=2e-5)


def test_left_padding_chunked_prefill_matches_full():
    model = tiny_model()
    ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]],
        dtype=torch.long,
    )
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    positions = torch.tensor([[0, 0, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5]], dtype=torch.long)
    with torch.no_grad():
        full = model(
            ids, attention_mask=mask, position_ids=positions, use_cache=False
        ).logits
        first = model(
            ids[:, :3],
            attention_mask=mask[:, :3],
            position_ids=positions[:, :3],
            use_cache=True,
        )
        second = model(
            ids[:, 3:],
            attention_mask=mask,
            position_ids=positions[:, 3:],
            cache=first.cache,
            use_cache=True,
        )
    torch.testing.assert_close(second.logits, full[:, 3:], rtol=2e-5, atol=2e-5)


def test_sliding_window_511_512_513_boundary():
    config = tiny_config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=8,
        num_attention_heads=2,
        num_attention_groups=1,
        head_dim=8,
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        sliding_window=512,
        max_seq_len=600,
        max_position_embeddings=600,
        moe_layers_enum="",
        use_moe=False,
        rope_theta=[10_000.0],
        partial_rotary_factors=[1.0],
        rope_scaling=None,
        yarn_only_types=None,
        attention_other_setting=None,
        swiglu_limits=[0.0],
        swiglu_limits_shared=[0.0],
    )
    torch.manual_seed(53)
    model = Step3p5ForCausalLM(config).eval()
    model.set_attn_implementation("eager")
    for length in (511, 512, 513):
        ids = (torch.arange(length) % 30 + 1).unsqueeze(0)
        perturbed = ids.clone()
        perturbed[0, 0] = 30
        with torch.no_grad():
            base = model(ids, use_cache=False).logits
            changed = model(perturbed, use_cache=False).logits
        last_delta = (base[0, -1] - changed[0, -1]).abs().max()
        if length == 513:
            assert last_delta.item() < 1e-6
            boundary_delta = (base[0, 511] - changed[0, 511]).abs().max()
            assert boundary_delta.item() > 1e-4
        else:
            assert last_delta.item() > 1e-4


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [(torch.float32, 2e-5), (torch.bfloat16, 0.02)],
)
def test_defused_experts_match_packed_forward(dtype, atol):
    model = tiny_model(
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
        moe_layers_enum="0",
        swiglu_limits=[7.0],
        swiglu_limits_shared=[16.0],
        rope_theta=[10_000.0],
        partial_rotary_factors=[1.0],
        num_attention_heads=2,
        num_attention_groups=1,
        attention_other_setting=None,
    ).to(dtype)
    for layer in model.model.layers:
        if isinstance(layer.mlp, Step3p5MoE):
            layer.mlp.router_bias.data = layer.mlp.router_bias.data.float()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    with torch.no_grad():
        packed = model(ids, use_cache=False).logits
    assert _convert_model_with_defuser(Step3p5QModel, model, cleanup_original=False)
    expert_block = model.model.layers[0].mlp.experts
    assert len(expert_block) == 4
    assert isinstance(expert_block.get_submodule("0").gate, torch.nn.Linear)
    assert isinstance(expert_block.get_submodule("3").down, torch.nn.Linear)
    with torch.no_grad():
        defused = model(ids, use_cache=False).logits
    torch.testing.assert_close(defused, packed, rtol=0.05, atol=atol)


def _synthetic_checkpoint(path, model, *, mtp_layers=0):
    state = released_state_dict(model)
    for layer in range(model.config.layers_hidden, model.config.layers_hidden + mtp_layers):
        prefix = f"model.layers.{layer}"
        kind = model.config.layer_types[layer]
        if kind == "sliding_attention":
            heads = model.config.sliding_attention_heads
            kv_heads = model.config.sliding_attention_key_value_heads
            head_dim = model.config.sliding_attention_head_dim
        else:
            heads = model.config.attention_heads
            kv_heads = model.config.key_value_heads
            head_dim = model.config.head_dim
        state[f"{prefix}.enorm.weight"] = torch.ones(model.config.hidden_size)
        state[f"{prefix}.hnorm.weight"] = torch.ones(model.config.hidden_size)
        state[f"{prefix}.eh_proj.weight"] = torch.ones(
            2 * model.config.hidden_size, model.config.hidden_size
        )
        state[f"{prefix}.input_layernorm.weight"] = torch.ones(model.config.hidden_size)
        state[f"{prefix}.self_attn.q_proj.weight"] = torch.ones(
            heads * head_dim, model.config.hidden_size
        )
        state[f"{prefix}.self_attn.k_proj.weight"] = torch.ones(
            kv_heads * head_dim, model.config.hidden_size
        )
        state[f"{prefix}.self_attn.v_proj.weight"] = torch.ones(
            kv_heads * head_dim, model.config.hidden_size
        )
        state[f"{prefix}.self_attn.o_proj.weight"] = torch.ones(
            model.config.hidden_size, heads * head_dim
        )
        state[f"{prefix}.self_attn.g_proj.weight"] = torch.ones(
            heads, model.config.hidden_size
        )
        state[f"{prefix}.self_attn.q_norm.weight"] = torch.ones(head_dim)
        state[f"{prefix}.self_attn.k_norm.weight"] = torch.ones(head_dim)
        state[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(
            model.config.hidden_size
        )
        state[f"{prefix}.mlp.gate_proj.weight"] = torch.ones(
            model.config.intermediate_size, model.config.hidden_size
        )
        state[f"{prefix}.mlp.up_proj.weight"] = torch.ones(
            model.config.intermediate_size, model.config.hidden_size
        )
        state[f"{prefix}.mlp.down_proj.weight"] = torch.ones(
            model.config.hidden_size, model.config.intermediate_size
        )
        state[f"{prefix}.transformer.shared_head.norm.weight"] = torch.ones(
            model.config.hidden_size
        )
        state[f"{prefix}.transformer.shared_head.output.weight"] = torch.ones(
            model.config.vocab, model.config.hidden_size
        )
    path.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(path)
    save_file(state, path / "model.safetensors", metadata={"format": "pt"})
    write_tokenizer(path)
    return state


def test_synthetic_checkpoint_maps_backbone_preserves_mtp_and_roundtrips(tmp_path):
    layer_types = [
        "full_attention" if index % 4 == 0 else "sliding_attention"
        for index in range(45)
    ] + ["sliding_attention", "sliding_attention"]
    full_layers = {index for index, kind in enumerate(layer_types) if kind == "full_attention"}
    model = tiny_model(
        num_hidden_layers=45,
        num_nextn_predict_layers=2,
        layer_types=layer_types,
        moe_layers_enum="3,4",
        rope_theta=[5_000_000.0 if index in full_layers else 10_000.0 for index in range(47)],
        partial_rotary_factors=[0.5 if index in full_layers else 1.0 for index in range(47)],
        swiglu_limits=[0.0] * 45,
        swiglu_limits_shared=[0.0] * 45,
    )
    with torch.no_grad():
        experts = model.model.layers[3].mlp.experts
        experts.gate[0].fill_(1.25)
        experts.up[0].fill_(-2.5)
        experts.down[0].fill_(3.75)
        experts.gate[3].fill_(-4.5)
        experts.up[3].fill_(5.5)
        experts.down[3].fill_(-6.5)
    source = tmp_path / "source"
    state = _synthetic_checkpoint(source, model, mtp_layers=2)
    mtp_keys = {
        key
        for key in state
        if key.startswith("model.layers.45.") or key.startswith("model.layers.46.")
    }
    assert len(mtp_keys) == 34
    for key in mtp_keys:
        assert Step3p5QModel.checkpoint_key_for_load(key) == key

    loaded, info = Step3p5QModel.loader.from_pretrained(
        source,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"]
    assert set(info["unexpected_keys"]) == mtp_keys
    loaded_experts = loaded.model.layers[3].mlp.experts
    torch.testing.assert_close(loaded_experts.gate[0], torch.full_like(loaded_experts.gate[0], 1.25))
    torch.testing.assert_close(loaded_experts.up[3], torch.full_like(loaded_experts.up[3], 5.5))
    torch.testing.assert_close(loaded_experts.down[3], torch.full_like(loaded_experts.down[3], -6.5))

    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    with torch.inference_mode():
        torch.testing.assert_close(
            loaded(ids, use_cache=False).logits,
            model(ids, use_cache=False).logits,
            rtol=1e-6,
            atol=1e-6,
        )

    canonical = tmp_path / "canonical"
    loaded.save_pretrained(canonical, safe_serialization=True)
    canonical_keys = set(load_file(canonical / "model.safetensors"))
    assert "model.token_embedding.weight" in canonical_keys
    assert "model.layers.0.self_attn.q.weight" in canonical_keys
    assert "model.layers.3.mlp.experts.gate" in canonical_keys
    assert "model.layers.3.mlp.router_bias" in canonical_keys
    assert "model.layers.3.mlp.shared_experts.gate.weight" in canonical_keys
    assert not any(
        marker in key
        for key in canonical_keys
        for marker in (".q_proj.", ".moe.", "embed_tokens", "share_expert.")
    )

    reloaded, info = Step3p5QModel.loader.from_pretrained(
        canonical,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded(ids, use_cache=False).logits,
            loaded(ids, use_cache=False).logits,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_checkpoint_auto_map_is_ignored(tmp_path, trust_remote_code):
    model = tiny_model()
    source = tmp_path / "hostile"
    _synthetic_checkpoint(source, model)
    payload = json.loads((source / "config.json").read_text())
    payload["auto_map"] = {
        "AutoConfig": "evil_config.EvilConfig",
        "AutoModelForCausalLM": "evil_model.EvilModel",
    }
    (source / "config.json").write_text(json.dumps(payload))
    for name in ("evil_config", "evil_model"):
        (source / f"{name}.py").write_text(
            "raise AssertionError('checkpoint Python executed')\n"
        )

    assert resolve_trust_remote_code(str(source), trust_remote_code=trust_remote_code) is False
    assert type(load_model_config(str(source), trust_remote_code=trust_remote_code)) is Step3p5Config
    loaded = GPTQModel.load(
        str(source),
        device="cpu",
        dtype=torch.float32,
        trust_remote_code=trust_remote_code,
        backend=BACKEND.TORCH,
    )
    assert type(loaded.model) is Step3p5ForCausalLM
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.inference_mode():
        torch.testing.assert_close(
            loaded.model(ids, use_cache=False).logits,
            model(ids, use_cache=False).logits,
            rtol=1e-6,
            atol=1e-6,
        )


def test_missing_checkpoint_key_is_reported(tmp_path):
    model = tiny_model()
    source = tmp_path / "missing"
    state = _synthetic_checkpoint(source, model)
    missing_released = "model.layers.0.self_attn.q_proj.weight"
    state.pop(missing_released)
    save_file(state, source / "model.safetensors", metadata={"format": "pt"})
    loaded, info = Step3p5QModel.loader.from_pretrained(
        source, dtype=torch.float32, output_loading_info=True
    )
    assert "model.layers.0.self_attn.q.weight" in info["missing_keys"]
    assert loaded.model.layers[0].self_attn.q.weight.shape == (32, 16)


def test_duplicate_checkpoint_destination_keys_are_rejected(tmp_path):
    model = tiny_model()
    source = tmp_path / "duplicate"
    state = _synthetic_checkpoint(source, model)
    state["model.layers.0.self_attn.q.weight"] = torch.zeros_like(
        state["model.layers.0.self_attn.q_proj.weight"]
    )
    save_file(state, source / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="Conflicting checkpoint keys"):
        Step3p5QModel.loader.from_pretrained(
            source, dtype=torch.float32, output_loading_info=True
        )


def test_lazy_shell_materializes_dense_and_moe_layers_exactly(tmp_path):
    model = tiny_model()
    source = tmp_path / "lazy"
    _synthetic_checkpoint(source, model)
    wrapped = GPTQModel.load(
        str(source),
        quantize_config=QuantizeConfig(
            device="cpu",
            group_size=-1,
            offload_to_disk=True,
            offload_to_disk_path=str(tmp_path / "offload"),
        ),
        dtype=torch.float32,
    )
    assert wrapped.checkpoint_source is not None

    dense = wrapped.model.model.layers[0]
    assert dense.self_attn.q.weight.device.type == "meta"
    wrapped.shell_module_materialize(
        dense, torch.device("cpu"), module_path="model.layers.0"
    )
    torch.testing.assert_close(
        dense.self_attn.q.weight,
        model.model.layers[0].self_attn.q.weight,
        rtol=0,
        atol=0,
    )

    moe = wrapped.model.model.layers[1]
    wrapped.shell_module_materialize(
        moe, torch.device("cpu"), module_path="model.layers.1"
    )
    assert moe.mlp.router_bias.dtype == torch.float32
    source_experts = model.model.layers[1].mlp.experts
    for expert in range(4):
        target = moe.mlp.experts.get_submodule(str(expert))
        for name in ("gate", "up", "down"):
            torch.testing.assert_close(
                getattr(target, name).weight,
                getattr(source_experts, name)[expert],
                rtol=0,
                atol=0,
            )


def _quantization_fixture(tmp_path, *, mtp_layers=0):
    config = tiny_config(
        num_hidden_layers=2,
        num_nextn_predict_layers=mtp_layers,
        layer_types=["full_attention", "sliding_attention"] + ["sliding_attention"] * mtp_layers,
        moe_layers_enum="1",
        rope_theta=[5_000_000.0, 10_000.0] + [10_000.0] * mtp_layers,
        partial_rotary_factors=[0.5, 1.0] + [1.0] * mtp_layers,
        swiglu_limits=[0.0, 7.0],
        swiglu_limits_shared=[0.0, 16.0],
    )
    torch.manual_seed(67)
    source = Step3p5ForCausalLM(config).eval()
    path = tmp_path / "source"
    _synthetic_checkpoint(path, source, mtp_layers=mtp_layers)
    samples = [
        {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])},
        {"input_ids": torch.tensor([[12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]])},
    ]
    return path, source, samples


def _expected_fixture_quantized_owners():
    owners = {
        *(f"model.layers.0.self_attn.{name}" for name in ("q", "k", "v", "out")),
        *(f"model.layers.0.mlp.{name}" for name in ("gate", "up", "down")),
        *(f"model.layers.1.self_attn.{name}" for name in ("q", "k", "v", "out")),
        *(
            f"model.layers.1.mlp.shared_experts.{name}"
            for name in ("gate", "up", "down")
        ),
    }
    for expert in range(4):
        owners.update(
            f"model.layers.1.mlp.experts.{expert}.{name}"
            for name in ("gate", "up", "down")
        )
    return owners


def _quantized_modules(model):
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }


def _expected_quantized_owners(wrapper):
    plan = wrapper.module_plan()
    expected = set()
    for index, layer in enumerate(wrapper.model.model.layers):
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                spec = plan.find(name)
                assert spec is not None, name
                if spec.quantize:
                    expected.add(f"model.layers.{index}.{name}")
    return expected


def test_dense_baseline_forward_and_generate():
    config = tiny_config(
        num_hidden_layers=3,
        layer_types=["full_attention", "sliding_attention", "full_attention"],
        moe_layers_enum="",
        use_moe=False,
        rope_theta=[5_000_000.0, 10_000.0, 5_000_000.0],
        partial_rotary_factors=[0.5, 1.0, 0.5],
        swiglu_limits=[0.0, 0.0, 0.0],
        swiglu_limits_shared=[0.0, 0.0, 0.0],
    )
    torch.manual_seed(221)
    model = Step3p5ForCausalLM(config).eval()
    assert all(not isinstance(layer.mlp, Step3p5MoE) for layer in model.model.layers)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.inference_mode():
        logits = model(input_ids, use_cache=False).logits
        cached = model.generate(
            input_ids, max_new_tokens=3, do_sample=False, use_cache=True, eos_token_id=None
        )
        uncached = model.generate(
            input_ids, max_new_tokens=3, do_sample=False, use_cache=False, eos_token_id=None
        )
    assert logits.shape == (1, 6, config.vocab)
    assert torch.isfinite(logits).all()
    assert torch.equal(cached, uncached)


def test_awq_plain_fallback_quantizes_every_supported_linear(tmp_path):
    path, _, samples = _quantization_fixture(tmp_path)
    qcfg = AWQConfig(
        bits=4,
        group_size=16,
        device="cpu",
        fallback=None,
        offload_to_disk=False,
    )
    wrapper = GPTQModel.load(
        str(path),
        quantize_config=qcfg,
        backend=BACKEND.TORCH,
        dtype=torch.bfloat16,
    )
    expected = _expected_fixture_quantized_owners()
    assert _expected_quantized_owners(wrapper) == expected
    assert len(expected) == 26
    for layer in wrapper.model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        assert wrapper.awq_get_modules_for_scaling(layer, {}, {}) == []
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    actual = _quantized_modules(wrapper.model)
    assert set(actual) == expected
    assert len(actual) == 26
    assert {type(module) for module in actual.values()} == {AwqTorchLinear}
    assert "model.layers.1.mlp.router" not in actual
    assert not isinstance(wrapper.model.model.layers[0].input_layernorm, BaseQuantLinear)
    assert not isinstance(wrapper.model.model.layers[1].mlp.router, BaseQuantLinear)
    for name in (
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
        "model.layers.0.self_attn.q_norm",
        "model.layers.0.self_attn.k_norm",
        "model.layers.0.self_attn.gate",
        "model.layers.1.mlp.router",
    ):
        assert not isinstance(wrapper.model.get_submodule(name), BaseQuantLinear)
    assert (
        wrapper.model.get_parameter("model.layers.1.mlp.router_bias").dtype
        == torch.float32
    )

    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.inference_mode():
        logits = wrapper.model(ids, use_cache=False).logits
        cached = wrapper.model.generate(
            ids, max_new_tokens=2, do_sample=False, use_cache=True, eos_token_id=None
        )
        uncached = wrapper.model.generate(
            ids, max_new_tokens=2, do_sample=False, use_cache=False, eos_token_id=None
        )
    assert torch.isfinite(logits).all()
    assert torch.equal(cached, uncached)

    saved = tmp_path / "awq_saved"
    wrapper.save(str(saved))
    saved_keys = set(load_file(saved / "model.safetensors"))
    for owner in expected:
        assert f"{owner}.qweight" in saved_keys
    reloaded = GPTQModel.load(
        str(saved),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=torch.bfloat16,
    )
    reloaded_modules = _quantized_modules(reloaded.model)
    assert set(reloaded_modules) == expected
    assert {type(module) for module in reloaded_modules.values()} == {AwqTorchLinear}
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded.model(ids, use_cache=False).logits,
            logits,
            rtol=1e-3,
            atol=1e-3,
        )
        assert torch.equal(
            reloaded.model.generate(
                ids, max_new_tokens=2, do_sample=False, use_cache=True, eos_token_id=None
            ),
            cached,
        )


def test_gptq_quantize_save_reload_and_canonical_export(tmp_path):
    path, _, samples = _quantization_fixture(tmp_path, mtp_layers=1)
    qcfg = GPTQConfig(
        bits=4,
        group_size=-1,
        device="cpu",
        offload_to_disk=False,
    )
    wrapper = GPTQModel.load(
        str(path),
        quantize_config=qcfg,
        backend=BACKEND.TORCH,
        dtype=torch.bfloat16,
    )
    expected = _expected_fixture_quantized_owners()
    assert _expected_quantized_owners(wrapper) == expected
    assert len(expected) == 26
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    actual = _quantized_modules(wrapper.model)
    assert set(actual) == expected
    assert len(actual) == 26
    assert {type(module) for module in actual.values()} == {TorchLinear}
    assert not any(
        name.endswith((".router", ".router_bias", ".input_layernorm", ".post_attention_layernorm"))
        for name in actual
    )

    saved = tmp_path / "saved"
    wrapper.save(str(saved))
    saved_state = load_file(saved / "model.safetensors")
    source_state = load_file(path / "model.safetensors")
    mtp_prefix = "model.layers.2."
    mtp_keys = {key for key in source_state if key.startswith(mtp_prefix)}
    assert len(mtp_keys) == 17
    assert {key for key in saved_state if key.startswith(mtp_prefix)} == mtp_keys
    for key in mtp_keys:
        torch.testing.assert_close(saved_state[key], source_state[key], rtol=0, atol=0)
    saved_keys = set(saved_state) - mtp_keys
    assert "model.token_embedding.weight" in saved_keys
    assert "model.layers.0.self_attn.q.qweight" in saved_keys
    for owner in expected:
        assert f"{owner}.qweight" in saved_keys
    for name in (
        "model.layers.0.self_attn.gate.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.1.mlp.router.weight",
        "model.layers.1.mlp.router_bias",
    ):
        assert name in saved_keys
    assert not any(
        marker in key
        for key in saved_keys
        for marker in (".q_proj.", ".moe.", "embed_tokens", "share_expert.")
    )

    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.inference_mode():
        expected_logits = wrapper.model(ids, use_cache=False).logits
        cached = wrapper.model.generate(
            ids, max_new_tokens=2, do_sample=False, use_cache=True, eos_token_id=None
        )
        uncached = wrapper.model.generate(
            ids, max_new_tokens=2, do_sample=False, use_cache=False, eos_token_id=None
        )
    assert torch.equal(cached, uncached)
    reloaded = GPTQModel.load(
        str(saved),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=torch.bfloat16,
    )
    reloaded_modules = _quantized_modules(reloaded.model)
    assert set(reloaded_modules) == expected
    assert len(reloaded_modules) == 26
    assert {type(module) for module in reloaded_modules.values()} == {TorchLinear}
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded.model(ids, use_cache=False).logits,
            expected_logits,
            rtol=1e-3,
            atol=1e-3,
        )
        assert torch.equal(
            reloaded.model.generate(
                ids, max_new_tokens=2, do_sample=False, use_cache=True, eos_token_id=None
            ),
            cached,
        )
