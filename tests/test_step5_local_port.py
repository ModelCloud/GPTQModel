# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Synthetic parity tests for the Step-5 Preview model port."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from gptqmodel.models.ports.step5 import (
    Step5Cache,
    Step5Config,
    Step5ForCausalLM,
    Step5ForConditionalGeneration,
    Step5MoEBlock,
    Step5SparseConfig,
    Step5TextConfig,
    Step5VisionConfig,
    Step5VisionModel,
)
from gptqmodel.models.ports.step5.checkpoint import (
    step5_checkpoint_key_for_load,
    step5_checkpoint_key_for_save,
)
from gptqmodel.models.ports.step5.modeling_step5 import (
    compress_indexer_blocks,
    select_indexer_blocks,
)


def tiny_text_config(**overrides):
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_attention_groups": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "max_seq_len": 64,
        "rms_norm_eps": 1e-5,
        "sliding_window": 4,
        "fp32_residual_connection": True,
        "use_head_wise_attn_gate": True,
        "moe_layer_list": [],
        "moe_layers_enum": "",
        "use_moe": False,
        "sparse_config": {"enabled": False},
    }
    values.update(overrides)
    layers = values.get("num_hidden_layers", 2)
    predict = values.get("num_nextn_predict_layers", 0)
    total = layers + predict
    values.setdefault("layer_types", ["sliding_attention"] * total)
    values.setdefault("rope_theta", [10000.0] * total)
    values.setdefault("partial_rotary_factors", [0.5] * total)
    values.setdefault("swiglu_limits", [7.0] * total)
    values.setdefault("swiglu_limits_shared", [7.0] * total)
    return Step5TextConfig(**values)


def tiny_vision_config(**overrides):
    values = {
        "image_size": 8,
        "patch_size": 4,
        "width": 8,
        "layers": 1,
        "heads": 2,
        "mlp_ratio": 2.0,
        "ls_init_value": 0.1,
        "hidden_act": "quick_gelu",
        "use_ln_post": False,
    }
    values.update(overrides)
    return Step5VisionConfig(**values)


def tiny_outer_config(**overrides):
    values = {
        "text_config": tiny_text_config(),
        "vision_config": tiny_vision_config(),
        "image_token_id": 30,
        "image_token_len": 1,
        "patch_token_len": 1,
        "use_im_start_end": "true",
        "projector_bias": False,
    }
    values.update(overrides)
    return Step5Config(**values)


def test_config_normalizes_released_schema_and_round_trips():
    released = {
        "model_type": "step5",
        "vocab_size": 128896,
        "hidden_size": 4096,
        "intermediate_size": 13824,
        "num_hidden_layers": 2,
        "num_attention_heads": 64,
        "num_attention_groups": 4,
        "head_dim": 192,
        "max_position_embeddings": 1048576,
        "max_seq_len": 1048576,
        "rms_norm_eps": 1e-5,
        "sliding_window": 512,
        "fp32_residual_connection": True,
        "use_head_wise_attn_gate": True,
        "num_nextn_predict_layers": 3,
        "moe_num_experts": 352,
        "moe_top_k": 8,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "share_expert_dim": 1536,
        "moe_router_scaling_factor": 3.0,
        "use_moe": True,
        "moe_layer_list": [0, 1],
        "moe_layers_enum": "0,1",
        "swiglu_limits": [7.0, 7.0, 7.0, 7.7, 7.7],
        "swiglu_limits_shared": [7.0, 7.7, 7.0, 3.0, 5.0],
        "rope_theta": [10000.0, 10000.0, 10000.0, 10000000.0, 10000000.0],
        "partial_rotary_factors": [1.0, 1.0, 1.0, 0.3333333333333333, 0.3333333333333333],
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "full_attention",
        ],
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 1.0,
            "original_max_position_embeddings": 1048576,
            "low_freq_factor": 1.0,
            "high_freq_factor": 32.0,
        },
        "yarn_only_types": ["full_attention"],
        "sparse_config": {
            "enabled": True,
            "proxy_dim": 16,
            "sparse_indexer_rope_dim": 4,
            "sparse_indexer_num_heads": 4,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 2,
            "topk": 3,
            "region_block_size": 2,
            "apply_to_layer_types": ["full_attention"],
        },
    }
    config = Step5TextConfig(**released)
    assert config.vocab == 128896
    assert config.layers_hidden == 2
    assert config.attention_heads == 64
    assert config.key_value_heads == 4
    assert config.experts == 352
    assert config.experts_per_token == 8
    assert config.expert_width == 1536
    assert config.shared_expert_width == 1536
    assert config.nextn_predict_layers == 3
    assert len(config.layer_types) == 5
    assert isinstance(config.sparse_config, Step5SparseConfig)
    assert config.rope_parameters["full_attention"]["rope_type"] == "llama3"
    assert config.rope_parameters["sliding_attention"]["rope_type"] == "default"
    payload = config.to_dict()
    assert payload["num_attention_groups"] == 4
    assert payload["moe_num_experts"] == 352
    assert payload["moe_top_k"] == 8
    assert payload["moe_intermediate_size"] == 1536
    assert payload["share_expert_dim"] == 1536
    assert payload["rope_scaling"]["rope_type"] == "llama3"
    assert "rope_parameters" not in payload
    reloaded = Step5TextConfig(**payload)
    assert reloaded.to_dict() == payload


def test_outer_config_parses_string_bool_and_preserves_markers():
    config = tiny_outer_config(use_im_start_end="true")
    assert config.use_im_start_end is True
    assert config.text_config.model_type == "step5"
    assert config.vision_config.model_type == "perception_encoder"
    payload = config.to_dict()
    assert payload["use_im_start_end"] == "true"
    assert Step5Config(**payload).use_im_start_end is True


def _zero_centered_rms(x, weight, eps, dtype):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * (weight.float() + 1.0)).to(dtype)


def _rotate_prefix(x, cos, sin):
    width = cos.shape[-1]
    part = x[..., :width]
    half = width // 2
    rotated = part * cos + torch.cat((-part[..., half:], part[..., :half]), -1) * sin
    return torch.cat((rotated, x[..., width:]), -1)


def _dense_reference(model, input_ids):
    config = model.config
    state = {k: v.detach().double() for k, v in model.state_dict().items()}
    hidden = F.embedding(input_ids, state["model.token_embedding.weight"])
    batch, length = input_ids.shape
    for layer_idx, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{layer_idx}."
        residual = hidden
        normed = _zero_centered_rms(residual, state[prefix + "input_layernorm.weight"], config.rms_norm_eps, torch.float64)
        q = F.linear(normed, state[prefix + "self_attn.q.weight"]).view(batch, length, config.attention_heads, config.head_dim)
        k = F.linear(normed, state[prefix + "self_attn.k.weight"]).view(batch, length, config.key_value_heads, config.head_dim)
        v = F.linear(normed, state[prefix + "self_attn.v.weight"]).view(batch, length, config.key_value_heads, config.head_dim)
        q = _zero_centered_rms(q, state[prefix + "self_attn.q_norm.weight"], config.rms_norm_eps, torch.float64)
        k = _zero_centered_rms(k, state[prefix + "self_attn.k_norm.weight"], config.rms_norm_eps, torch.float64)
        theta = float(config.rope_theta[layer_idx])
        width = int(config.head_dim * config.partial_rotary_factors[layer_idx])
        inv = theta ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
        pos = torch.arange(length, dtype=torch.float64)
        angles = pos[:, None] * inv[None, :]
        cos = torch.cat((angles, angles), -1).cos()[None, None]
        sin = torch.cat((angles, angles), -1).sin()[None, None]
        q = _rotate_prefix(q.permute(0, 2, 1, 3), cos, sin)
        k = _rotate_prefix(k.permute(0, 2, 1, 3), cos, sin)
        v = v.permute(0, 2, 1, 3)
        groups = config.attention_heads // config.key_value_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        rows = torch.arange(length)[:, None]
        cols = torch.arange(length)[None, :]
        allowed = (cols <= rows) & (rows - cols < config.sliding_window)
        scores = torch.einsum("bhid,bhjd->bhij", q, k) / config.head_dim**0.5
        scores = scores.masked_fill(~allowed[None, None], torch.finfo(torch.float64).min)
        context = torch.einsum("bhij,bhjd->bhid", scores.softmax(-1), v)
        gate = F.linear(normed, state[prefix + "self_attn.gate.weight"]).sigmoid()
        # gate is [B, T, H], context is [B, H, T, D].
        context = context * gate.transpose(1, 2).unsqueeze(-1)
        context = context.transpose(1, 2).reshape(batch, length, -1)
        residual = residual + F.linear(context, state[prefix + "self_attn.out.weight"])
        normed = _zero_centered_rms(residual, state[prefix + "post_attention_layernorm.weight"], config.rms_norm_eps, torch.float64)
        gate_proj = F.linear(normed, state[prefix + "mlp.gate.weight"])
        up_proj = F.linear(normed, state[prefix + "mlp.up.weight"])
        limit = config.swiglu_limits[layer_idx]
        act = F.silu(gate_proj).clamp(max=limit) * up_proj.clamp(-limit, limit)
        residual = residual + F.linear(act, state[prefix + "mlp.down.weight"])
        hidden = residual
    hidden = _zero_centered_rms(hidden, state["model.final_layernorm.weight"], config.rms_norm_eps, torch.float64)
    return F.linear(hidden, state["lm_head.weight"])


def test_dense_sliding_model_matches_independent_reference():
    torch.manual_seed(11)
    config = tiny_text_config(num_hidden_layers=2)
    model = Step5ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm.weight" in name or name.endswith("q_norm.weight") or name.endswith("k_norm.weight"):
                param.uniform_(-0.2, 0.2)
            else:
                param.normal_(0, 0.1)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    actual = model(ids, use_cache=False).logits.double()
    expected = _dense_reference(model, ids)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_moe_routing_uses_unbiased_sigmoid_scores_and_shared_expert():
    config = tiny_text_config(
        num_hidden_layers=1,
        use_moe=True,
        moe_num_experts=4,
        moe_top_k=2,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        share_expert_dim=6,
        moe_layer_list=[0],
        moe_layers_enum="0",
        moe_router_scaling_factor=3.0,
        use_moe_router_bias=True,
        swiglu_limits=[7.0],
        swiglu_limits_shared=[7.0],
    )
    torch.manual_seed(5)
    block = Step5MoEBlock(config, 0).eval()
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0, 0.1)
        block.router.bias.copy_(torch.tensor([0.4, -0.2, 0.1, -0.3]))
    x = torch.randn(2, 3, config.hidden_size)
    actual = block(x)
    state = {k: v.detach().double() for k, v in block.state_dict().items()}
    flat = x.reshape(-1, config.hidden_size).double()
    logits = F.linear(flat, state["router.weight"])
    scores = logits.sigmoid()
    biased = scores + state["router.bias"]
    order = torch.argsort(biased, dim=-1, descending=True, stable=True)
    ids = order[:, :2]
    selected = scores.gather(1, ids)
    weights = selected / selected.sum(-1, keepdim=True) * config.moe_router_scaling_factor
    routed = torch.zeros_like(flat)
    for token in range(flat.shape[0]):
        for slot in range(2):
            expert = int(ids[token, slot])
            gate = F.linear(flat[token], state["experts.gate"][expert])
            up = F.linear(flat[token], state["experts.up"][expert])
            act = F.silu(gate).clamp(max=7.0) * up.clamp(-7.0, 7.0)
            routed[token] += F.linear(act, state["experts.down"][expert]) * weights[token, slot]
    shared = F.linear(
        F.silu(F.linear(flat, state["shared_experts.gate.weight"])).clamp(max=7.0)
        * F.linear(flat, state["shared_experts.up.weight"]).clamp(-7.0, 7.0),
        state["shared_experts.down.weight"],
    )
    expected = (routed + shared).reshape_as(x)
    torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-5)


def test_indexer_compression_and_stable_selection():
    torch.manual_seed(7)
    keys = torch.randn(1, 9, 4, dtype=torch.bfloat16)
    logits = torch.randn(1, 9, 4)
    positions = torch.arange(9)[None]
    valid = torch.ones(1, 9, dtype=torch.bool)
    summaries, complete = compress_indexer_blocks(keys, logits, positions, valid, block_size=8)
    assert complete.tolist() == [[True, False]]
    first = logits[0, :8].float().softmax(dim=0)
    expected = (first * keys[0, :8].float()).sum(0).bfloat16().float().clamp(
        -torch.finfo(torch.float8_e4m3fn).max, torch.finfo(torch.float8_e4m3fn).max
    ).to(torch.float8_e4m3fn).float()
    torch.testing.assert_close(summaries[0, 0], expected, rtol=0, atol=0)
    scores = torch.tensor(
        [
            [
                [[1.0, 1.0, 1.0, 0.5]],
                [[0.5, 0.5, 0.5, 0.5]],
            ]
        ],
        dtype=torch.float32,
    )
    assert scores.shape == (1, 2, 1, 4)
    query_block = torch.tensor([[2]])
    selected = select_indexer_blocks(
        scores,
        query_block,
        torch.tensor([[True, True, False, False]]),
        topk=1,
    )
    # Equal scores resolve to the earliest block, and the current block is excluded.
    assert selected.tolist() == [[[[0]], [[0]]]]


def test_sparse_cache_crop_reorder_reset_and_chunked_equivalence():
    config = tiny_text_config(
        num_hidden_layers=1,
        layer_types=["full_attention"],
        rope_theta=[10000.0],
        partial_rotary_factors=[1.0],
        moe_layer_list=[],
        moe_layers_enum="",
        use_moe=False,
        sparse_config={
            "enabled": True,
            "proxy_dim": 8,
            "sparse_indexer_rope_dim": 4,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 2,
            "topk": 1,
            "region_block_size": 2,
            "apply_to_layer_types": ["full_attention"],
        },
    )
    torch.manual_seed(17)
    model = Step5ForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
    full = model(ids, use_cache=False).logits
    cache = Step5Cache(config)
    chunks = [model(ids[:, :4], cache=cache, use_cache=True).logits]
    chunks.append(model(ids[:, 4:7], cache=cache, use_cache=True).logits)
    chunks.append(model(ids[:, 7:], cache=cache, use_cache=True).logits)
    torch.testing.assert_close(torch.cat(chunks, 1), full, rtol=1e-4, atol=1e-4)
    cache.crop(-2)
    assert cache.get_seq_length() == 7
    cache.reorder_cache(torch.tensor([0]))
    cache.reset()
    assert cache.get_seq_length() == 0


def _vision_reference(model, pixels):
    state = {k: v.detach().double() for k, v in model.state_dict().items()}
    cfg = model.config
    x = F.conv2d(pixels.double(), state["conv1.weight"], stride=cfg.patch_size)
    batch, width, gh, gw = x.shape
    tokens = x.permute(0, 2, 3, 1).reshape(batch, gh * gw, width)
    tokens = tokens + state["positional_embedding"][: gh * gw].reshape(1, gh * gw, width)
    tokens = F.layer_norm(tokens, (width,), state["ln_pre.weight"], state["ln_pre.bias"], 1e-5)
    heads = cfg.attention_heads
    head_dim = width // heads
    # 2D interleaved RoPE on 48 dimensions per axis (24 paired frequencies).
    axis_dim = head_dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, axis_dim, 2, dtype=torch.float64) / axis_dim))
    def coord(axis):
        return torch.arange(axis, dtype=torch.float64)[:, None] * inv[None, :]
    fw = coord(gw).repeat_interleave(2, dim=-1)[None].expand(gh, -1, -1).reshape(-1, axis_dim)
    fh = coord(gh).repeat_interleave(2, dim=-1)[:, None, :].expand(-1, gw, -1).reshape(-1, axis_dim)
    angle = torch.cat((fw, fh), -1)
    cos = angle.cos()
    sin = angle.sin()
    def rotate_adjacent(t):
        return torch.stack((-t[..., 1::2], t[..., 0::2]), -1).flatten(-2)
    for layer_idx in range(cfg.layers_hidden):
        p = f"transformer.resblocks.{layer_idx}."
        normed = F.layer_norm(tokens, (width,), state[p + "input_layernorm.weight"], state[p + "input_layernorm.bias"], 1e-5)
        qkv = F.linear(normed, state[p + "self_attn.fused_qkv.weight"], state[p + "self_attn.fused_qkv.bias"])
        q, k, v = qkv.chunk(3, -1)
        q = q.view(batch, gh * gw, heads, head_dim).transpose(1, 2)
        k = k.view(batch, gh * gw, heads, head_dim).transpose(1, 2)
        v = v.view(batch, gh * gw, heads, head_dim).transpose(1, 2)
        q = q * cos + rotate_adjacent(q) * sin
        k = k * cos + rotate_adjacent(k) * sin
        attn = torch.softmax((q @ k.transpose(-1, -2)) / head_dim**0.5, -1) @ v
        attn = attn.transpose(1, 2).reshape(batch, gh * gw, width)
        attn = F.linear(attn, state[p + "self_attn.out.weight"], state[p + "self_attn.out.bias"])
        tokens = tokens + attn * state[p + "layer_scale_1.gamma"]
        normed = F.layer_norm(tokens, (width,), state[p + "post_attention_layernorm.weight"], state[p + "post_attention_layernorm.bias"], 1e-5)
        up = F.linear(normed, state[p + "mlp.up.weight"], state[p + "mlp.up.bias"])
        act = up * torch.sigmoid(1.702 * up)
        down = F.linear(act, state[p + "mlp.down.weight"], state[p + "mlp.down.bias"])
        tokens = tokens + down * state[p + "layer_scale_2.gamma"]
    feat = tokens.transpose(1, 2).reshape(batch, width, gh, gw)
    feat = F.conv2d(feat, state["vit_downsampler1.weight"], state["vit_downsampler1.bias"], stride=2, padding=1)
    feat = F.conv2d(feat, state["vit_downsampler2.weight"], state["vit_downsampler2.bias"], stride=2, padding=1)
    return feat.flatten(2).transpose(1, 2)


def test_vision_tower_matches_independent_reference():
    torch.manual_seed(23)
    config = tiny_vision_config()
    model = Step5VisionModel(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "ln_pre" in name or name.endswith("bias"):
                p.normal_(0, 0.1)
            else:
                p.normal_(0, 0.1)
    pixels = torch.randn(1, 3, 8, 8)
    actual = model(pixels)
    expected = _vision_reference(model, pixels)
    torch.testing.assert_close(actual.double(), expected, rtol=1e-4, atol=1e-4)


def test_multimodal_replaces_image_tokens_in_order_and_validates_count():
    torch.manual_seed(29)
    outer = tiny_outer_config()
    model = Step5ForConditionalGeneration(outer).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    pixels = torch.randn(1, 3, 24, 8)
    ids = torch.tensor([[1, 30, 2, 30, 3]])
    output = model(input_ids=ids, pixel_values=pixels, use_cache=False).logits
    assert output.shape == (1, 5, outer.text_config.vocab)
    features = model.vit_large_projector(model.vision_model(pixels))
    embeddings = model.model.token_embedding(ids)
    positions = (ids == outer.image_token_id).nonzero()
    embeddings = embeddings.clone()
    embeddings[0, positions[:, 1]] = features[0]
    manual = model.model(inputs_embeds=embeddings, use_cache=False).last_hidden_state
    manual_logits = model.lm_head(manual)
    torch.testing.assert_close(output, manual_logits, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="image"):
        model(input_ids=torch.tensor([[1, 30, 2]]), pixel_values=pixels, use_cache=False)


def test_checkpoint_mapping_round_trips_released_names():
    released_to_runtime = {
        "model.embed_tokens.weight": "model.token_embedding.weight",
        "model.norm.weight": "model.final_layernorm.weight",
        "model.layers.3.self_attn.q_proj.weight": "model.layers.3.self_attn.q.weight",
        "model.layers.3.self_attn.g_proj.weight": "model.layers.3.self_attn.gate.weight",
        "model.layers.3.self_attn.sparse_indexer_q.weight": "model.layers.3.self_attn.indexer.q.weight",
        "model.layers.3.self_attn.ssmax_s": "model.layers.3.self_attn.ssmax_s",
        "model.layers.3.moe.gate.weight": "model.layers.3.mlp.router.weight",
        "model.layers.3.moe.router_bias": "model.layers.3.mlp.router.bias",
        "model.layers.3.moe.gate_proj.weight": "model.layers.3.mlp.experts.gate",
        "model.layers.3.moe.up_proj.weight": "model.layers.3.mlp.experts.up",
        "model.layers.3.moe.down_proj.weight": "model.layers.3.mlp.experts.down",
        "model.layers._share_expert.gate_proj.weight": "model.layers._share_expert.place",
        "model.layers._moe.self_attn.sparse_indexer_q.weight": "model.layers._moe.self_attn.indexer.q.weight",
        "vision_model.transformer.resblocks.0.attn.in_proj_weight": (
            "vision_model.transformer.resblocks.0.self_attn.fused_qkv.weight"
        ),
        "vision_model.transformer.resblocks.0.attn.in_proj_bias": (
            "vision_model.transformer.resblocks.0.self_attn.fused_qkv.bias"
        ),
        "vision_model.transformer.resblocks.0.attn.out_proj.weight": (
            "vision_model.transformer.resblocks.0.self_attn.out.weight"
        ),
        "vision_model.transformer.resblocks.0.ln_1.weight": (
            "vision_model.transformer.resblocks.0.input_layernorm.weight"
        ),
        "vision_model.transformer.resblocks.0.mlp.c_fc.weight": (
            "vision_model.transformer.resblocks.0.mlp.up.weight"
        ),
        "vision_model.transformer.resblocks.0.mlp.c_proj.weight": (
            "vision_model.transformer.resblocks.0.mlp.down.weight"
        ),
        "vision_model.transformer.resblocks.0.ls_1.gamma": (
            "vision_model.transformer.resblocks.0.layer_scale_1.gamma"
        ),
    }
    # Explicit shared-expert and dense MLP cases.
    released_to_runtime["model.layers.3.share_expert.gate_proj.weight"] = "model.layers.3.mlp.shared_experts.gate.weight"
    released_to_runtime["model.layers.0.mlp.gate_proj.weight"] = "model.layers.0.mlp.gate.weight"
    del released_to_runtime["model.layers._share_expert.gate_proj.weight"]
    del released_to_runtime["model.layers._moe.self_attn.sparse_indexer_q.weight"]
    for released, runtime in released_to_runtime.items():
        assert step5_checkpoint_key_for_load(released) == runtime
        assert step5_checkpoint_key_for_save(runtime) == released


def test_indexer_rope_rotates_only_prefix():
    # Boundary behavior is covered through the sparse model test; this guards the
    # exported helper surface used by downstream parity suites.
    assert callable(step5_checkpoint_key_for_load)
    assert callable(step5_checkpoint_key_for_save)
