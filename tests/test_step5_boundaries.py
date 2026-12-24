# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Synthetic boundary and integration tests for the Step-5 Preview port."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import safe_open, save_file
from torch.nn import functional as F

from gptqmodel.models.definitions.step5 import (
    Step5TextQModel,
    Step5VLQModel,
)
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.step5 import (
    Step5Cache,
    Step5Config,
    Step5ForCausalLM,
    Step5ForConditionalGeneration,
    Step5SparseConfig,
    Step5TextConfig,
    Step5VisionConfig,
    Step5VisionModel,
)
from gptqmodel.models.ports.step5.checkpoint import (
    step5_checkpoint_key_for_save,
)
from gptqmodel.models.ports.step5.modeling_step5 import (
    Step5Router,
    compress_indexer_blocks,
    select_indexer_blocks,
)


def _tiny_text_config(**overrides):
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 1,
        "num_nextn_predict_layers": 0,
        "num_attention_heads": 4,
        "num_attention_groups": 2,
        "head_dim": 8,
        "max_seq_len": 64,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "sliding_window": 4,
        "use_head_wise_attn_gate": True,
        "moe_layer_list": [],
        "moe_layers_enum": "",
        "use_moe": False,
        "sparse_config": {"enabled": False},
    }
    values.update(overrides)
    total = values["num_hidden_layers"] + values["num_nextn_predict_layers"]
    values.setdefault("layer_types", ["sliding_attention"] * total)
    values.setdefault("rope_theta", [10000.0] * total)
    values.setdefault("partial_rotary_factors", [1.0] * total)
    values.setdefault("swiglu_limits", [7.0] * total)
    values.setdefault("swiglu_limits_shared", [7.0] * total)
    return Step5TextConfig(**values)


def _tiny_vision_config(**overrides):
    values = {
        "image_size": 8,
        "patch_size": 2,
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


def _small_vl_text_config(**overrides):
    values = {
        "hidden_size": 8,
        "intermediate_size": 12,
        "num_hidden_layers": 1,
        "num_nextn_predict_layers": 1,
        "num_attention_heads": 2,
        "num_attention_groups": 1,
        "head_dim": 4,
        "layer_types": ["full_attention", "sliding_attention"],
        "rope_theta": [10000.0, 10000.0],
        "partial_rotary_factors": [1.0, 1.0],
        "swiglu_limits": [7.0, 7.0],
        "swiglu_limits_shared": [7.0, 7.0],
        "use_moe": True,
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "moe_intermediate_size": 6,
        "share_expert_dim": 6,
        "moe_layer_list": [0],
        "moe_layers_enum": "0",
        "use_moe_router_bias": True,
        "moe_router_scaling_factor": 3.0,
        "sparse_config": {
            "enabled": True,
            "proxy_dim": 4,
            "sparse_indexer_rope_dim": 2,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 1,
            "topk": 2,
            "region_block_size": 2,
            "apply_to_layer_types": ["full_attention"],
        },
    }
    values.update(overrides)
    return _tiny_text_config(**values)


def _zero_centered_rms(x, weight, eps):
    xf = x.double()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * (
        weight.double() + 1.0
    )


def _rotate_prefix(x, cos, sin):
    width = cos.shape[-1]
    part = x[..., :width]
    half = width // 2
    rotated = (
        part * cos
        + torch.cat((-part[..., half:], part[..., :half]), dim=-1) * sin
    )
    return torch.cat((rotated, x[..., width:]), dim=-1)


def _dense_full_reference(model, ids, attention_mask=None):
    cfg = model.config
    state = {k: v.detach().double() for k, v in model.state_dict().items()}
    hidden = F.embedding(ids, state["model.token_embedding.weight"])
    batch, length = ids.shape
    if attention_mask is None:
        position_ids = torch.arange(length)[None].expand(batch, -1)
    else:
        mask = attention_mask.long()
        position_ids = mask.cumsum(dim=-1) - 1
        position_ids = position_ids.masked_fill(mask == 0, 1)
    for layer_idx, _ in enumerate(model.model.layers):
        prefix = f"model.layers.{layer_idx}."
        residual = hidden
        normed = _zero_centered_rms(
            residual, state[prefix + "input_layernorm.weight"], cfg.rms_norm_eps
        )
        q = F.linear(normed, state[prefix + "self_attn.q.weight"]).view(
            batch, length, cfg.attention_heads, cfg.head_dim
        )
        k = F.linear(normed, state[prefix + "self_attn.k.weight"]).view(
            batch, length, cfg.key_value_heads, cfg.head_dim
        )
        v = F.linear(normed, state[prefix + "self_attn.v.weight"]).view(
            batch, length, cfg.key_value_heads, cfg.head_dim
        )
        q = _zero_centered_rms(
            q, state[prefix + "self_attn.q_norm.weight"], cfg.rms_norm_eps
        )
        k = _zero_centered_rms(
            k, state[prefix + "self_attn.k_norm.weight"], cfg.rms_norm_eps
        )
        theta = float(cfg.rope_theta[layer_idx])
        width = int(cfg.head_dim * cfg.partial_rotary_factors[layer_idx])
        inv = theta ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
        angles = position_ids.double()[..., None] * inv
        cos = torch.cat((angles, angles), dim=-1).cos()[..., None, :, :]
        sin = torch.cat((angles, angles), dim=-1).sin()[..., None, :, :]
        q = _rotate_prefix(q.transpose(1, 2), cos, sin)
        k = _rotate_prefix(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        groups = cfg.attention_heads // cfg.key_value_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        rows = torch.arange(length)[:, None]
        cols = torch.arange(length)[None, :]
        allowed = cols <= rows
        if attention_mask is not None:
            allowed = allowed & attention_mask.bool()[:, None, :]
        scores = torch.einsum("bhid,bhjd->bhij", q, k) / cfg.head_dim**0.5
        mask = allowed[None, None] if attention_mask is None else allowed[:, None]
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        context = torch.einsum("bhij,bhjd->bhid", probs, v)
        gate = F.linear(
            normed, state[prefix + "self_attn.gate.weight"]
        ).sigmoid()
        context = context * gate.transpose(1, 2).unsqueeze(-1)
        context = context.transpose(1, 2).reshape(batch, length, -1)
        residual = residual + F.linear(
            context, state[prefix + "self_attn.out.weight"]
        )
        normed = _zero_centered_rms(
            residual,
            state[prefix + "post_attention_layernorm.weight"],
            cfg.rms_norm_eps,
        )
        gate_proj = F.linear(normed, state[prefix + "mlp.gate.weight"])
        up_proj = F.linear(normed, state[prefix + "mlp.up.weight"])
        limit = cfg.swiglu_limits_shared[layer_idx]
        act = F.silu(gate_proj).clamp(max=limit) * up_proj.clamp(
            -limit, limit
        )
        hidden = residual + F.linear(act, state[prefix + "mlp.down.weight"])
    hidden = _zero_centered_rms(
        hidden, state["model.final_layernorm.weight"], cfg.rms_norm_eps
    )
    return F.linear(hidden, state["lm_head.weight"])


def _artifact_dir():
    root = Path(__file__).resolve().parent / ".step5_test_artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run_", dir=root)), root


def _released_state_dict(model):
    state = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    return {
        step5_checkpoint_key_for_save(name): tensor
        for name, tensor in state.items()
    }, state


def test_config_validation_and_released_vision_default():
    with pytest.raises(ValueError, match="layer_types"):
        _tiny_text_config(
            num_hidden_layers=2, layer_types=["sliding_attention"]
        )
    with pytest.raises(ValueError, match="Unsupported Step5 layer type"):
        _tiny_text_config(layer_types=["unknown"])
    with pytest.raises(ValueError, match="disagree"):
        _tiny_text_config(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "sliding_attention"],
            rope_theta=[10000.0, 10000.0],
            partial_rotary_factors=[1.0, 1.0],
            swiglu_limits=[7.0, 7.0],
            swiglu_limits_shared=[7.0, 7.0],
            use_moe=True,
            moe_layer_list=[0],
            moe_layers_enum="1",
        )
    with pytest.raises(ValueError, match="divisible"):
        Step5SparseConfig(
            sparse_indexer_num_heads=3, num_provider_groups=2
        )
    with pytest.raises(ValueError, match="even"):
        Step5SparseConfig(sparse_indexer_rope_dim=3)
    with pytest.raises(ValueError, match="boolean"):
        Step5Config(
            text_config=_tiny_text_config(),
            vision_config=_tiny_vision_config(),
            use_im_start_end="maybe",
        )
    vision = Step5VisionConfig()
    assert int(vision.width * vision.mlp_ratio) == 8960


def test_config_explicit_rope_parameters_and_string_bools():
    flat = _tiny_text_config(
        layer_types=["sliding_attention"],
        rope_theta=[10000.0],
        partial_rotary_factors=[1.0],
        swiglu_limits=[7.0],
        swiglu_limits_shared=[7.0],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 12345.0,
            "partial_rotary_factor": 1.0,
        },
    )
    assert flat.rope_parameters["sliding_attention"]["rope_theta"] == 12345.0
    with pytest.raises(ValueError, match="missing layer types"):
        _tiny_text_config(
            num_hidden_layers=2,
            layer_types=["full_attention", "sliding_attention"],
            rope_theta=[10000.0, 10000.0],
            partial_rotary_factors=[1.0, 1.0],
            swiglu_limits=[7.0, 7.0],
            swiglu_limits_shared=[7.0, 7.0],
            rope_parameters={
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                }
            },
        )
    vision = Step5VisionConfig(
        use_abs_posemb="true",
        use_cls_token="false",
        use_ln_pre="true",
        use_ln_post="false",
    )
    assert vision.use_abs_posemb is True
    assert vision.use_cls_token is False
    assert vision.use_ln_pre is True
    assert vision.use_ln_post is False


@pytest.mark.parametrize(
    "attention_mask",
    [
        torch.tensor([[1, 1, 1, 1, 0, 0]]),
        torch.tensor([[0, 0, 1, 1, 1, 1]]),
    ],
)
def test_dense_full_attention_partial_rope_and_padding(attention_mask):
    torch.manual_seed(41)
    config = _tiny_text_config(
        layer_types=["full_attention"],
        rope_theta=[10000000.0],
        partial_rotary_factors=[0.5],
        swiglu_limits=[7.0],
        swiglu_limits_shared=[0.05],
    )
    model = Step5ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name or "gate.weight" in name:
                param.normal_(0, 0.1)
            else:
                param.normal_(0, 0.2)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        actual = model(
            ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits.double()
    expected = _dense_full_reference(
        model, ids, attention_mask=attention_mask
    )
    valid = attention_mask.bool()[0]
    torch.testing.assert_close(
        actual[:, valid], expected[:, valid], rtol=1e-4, atol=1e-4
    )


def test_indexer_block_boundaries_fp8_rounding_and_stable_topk():
    torch.manual_seed(7)
    for length in (7, 8, 9, 15, 16, 17):
        keys = torch.randn(1, length, 4, dtype=torch.bfloat16)
        logits = torch.randn(1, length, 4)
        positions = torch.arange(length)[None]
        valid = torch.ones(1, length, dtype=torch.bool)
        summaries, complete = compress_indexer_blocks(
            keys, logits, positions, valid, block_size=8
        )
        blocks = (length + 7) // 8
        expected_complete = [
            length >= 8 * (block + 1) for block in range(blocks)
        ]
        assert complete.tolist() == [expected_complete]
        for block, is_complete in enumerate(expected_complete):
            if not is_complete:
                assert torch.equal(
                    summaries[0, block],
                    torch.zeros_like(summaries[0, block]),
                )
                continue
            start = block * 8
            weights = logits[0, start : start + 8].float().softmax(dim=0)
            expected = (
                weights * keys[0, start : start + 8].float()
            ).sum(0)
            expected = (
                expected.bfloat16()
                .float()
                .clamp(
                    -torch.finfo(torch.float8_e4m3fn).max,
                    torch.finfo(torch.float8_e4m3fn).max,
                )
                .to(torch.float8_e4m3fn)
                .float()
            )
            torch.testing.assert_close(
                summaries[0, block], expected, rtol=0, atol=0
            )

    padded_positions = torch.tensor([[0, 1, 2, -1, -1]])
    padded_valid = torch.tensor([[True, True, True, False, False]])
    summaries, complete = compress_indexer_blocks(
        torch.randn(1, 5, 4, dtype=torch.bfloat16),
        torch.randn(1, 5, 4),
        padded_positions,
        padded_valid,
        block_size=4,
    )
    assert complete.tolist() == [[False]]
    assert torch.equal(summaries, torch.zeros_like(summaries))

    small = torch.tensor([[[[1.0, 3.0, 2.0]]]])
    selected = select_indexer_blocks(
        small,
        torch.tensor([[3]]),
        torch.tensor([[True, True, True]]),
        topk=5,
    )
    assert selected[0, 0, 0].tolist() == [0, 1, 2, -1, -1]

    blocks = 513
    equal = torch.zeros(1, 1, 1, blocks + 1)
    complete = torch.ones(1, blocks + 1, dtype=torch.bool)
    selected = select_indexer_blocks(
        equal, torch.tensor([[blocks]]), complete, topk=512
    )
    assert selected[0, 0, 0].tolist() == list(range(512))

    current_high = torch.zeros(1, 1, 1, blocks + 1)
    current_high[..., blocks] = 1e6
    selected = select_indexer_blocks(
        current_high, torch.tensor([[blocks]]), complete, topk=512
    )
    assert blocks not in selected[0, 0, 0].tolist()
    assert selected[0, 0, 0].tolist() == list(range(512))

    increasing = torch.arange(blocks + 1, dtype=torch.float32).view(
        1, 1, 1, -1
    )
    selected = select_indexer_blocks(
        increasing, torch.tensor([[blocks]]), complete, topk=512
    )
    assert selected[0, 0, 0].tolist() == list(range(1, 513))

    oldest_high = torch.zeros(1, 1, 1, blocks + 1)
    oldest_high[..., 0] = 1e6
    selected = select_indexer_blocks(
        oldest_high, torch.tensor([[blocks]]), complete, topk=512
    )
    assert selected[0, 0, 0].tolist() == list(range(512))

    incomplete = complete.clone()
    incomplete[0, 512] = False
    selected = select_indexer_blocks(
        increasing, torch.tensor([[blocks]]), incomplete, topk=512
    )
    assert 512 not in selected[0, 0, 0].tolist()


def test_sparse_forward_4105_evicts_oldest_history_block():
    torch.manual_seed(91)
    config = _tiny_text_config(
        hidden_size=8,
        intermediate_size=12,
        num_attention_heads=2,
        num_attention_groups=1,
        head_dim=4,
        max_seq_len=5000,
        max_position_embeddings=5000,
        layer_types=["full_attention"],
        rope_theta=[10000.0],
        partial_rotary_factors=[1.0],
        sparse_config={
            "enabled": True,
            "proxy_dim": 4,
            "sparse_indexer_rope_dim": 2,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 1,
            "topk": 512,
            "region_block_size": 8,
            "apply_to_layer_types": ["full_attention"],
        },
    )
    model = Step5ForCausalLM(config).eval()
    ids = torch.arange(4105).remainder(config.vocab)[None]
    with torch.no_grad():
        logits = model(ids, use_cache=False).logits
    assert logits.shape == (1, 4105, config.vocab)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("sparse,topk", [(True, 2), (False, 0)])
def test_cache_chunking_crop_reorder_and_batch_methods(sparse, topk):
    torch.manual_seed(4)
    config = _tiny_text_config(
        hidden_size=16,
        intermediate_size=24,
        num_attention_heads=2,
        num_attention_groups=1,
        head_dim=8,
        layer_types=["full_attention" if sparse else "sliding_attention"],
        sparse_config=(
            {
                "enabled": True,
                "proxy_dim": 4,
                "sparse_indexer_rope_dim": 2,
                "sparse_indexer_num_heads": 2,
                "sparse_indexer_num_k_heads": 1,
                "num_provider_groups": 1,
                "topk": topk,
                "region_block_size": 2,
                "apply_to_layer_types": ["full_attention"],
            }
            if sparse
            else {"enabled": False}
        ),
    )
    model = Step5ForCausalLM(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.1)
    ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1]]
    )
    with torch.no_grad():
        full = model(ids, use_cache=False).logits

    cache = Step5Cache(config)
    chunks = []
    for start, end in ((0, 3), (3, 5), (5, 9)):
        with torch.no_grad():
            chunks.append(
                model(ids[:, start:end], cache=cache, use_cache=True).logits
            )
    torch.testing.assert_close(
        torch.cat(chunks, dim=1), full, rtol=1e-4, atol=1e-4
    )

    cache.crop(-2)
    assert cache.get_seq_length() == 7
    with torch.no_grad():
        tail = model(ids[:, 7:9], cache=cache, use_cache=True).logits
    torch.testing.assert_close(
        tail, full[:, 7:9], rtol=1e-4, atol=1e-4
    )

    cache2 = Step5Cache(config)
    with torch.no_grad():
        model(ids, cache=cache2, use_cache=True)
    cache2.reorder_cache(torch.tensor([1, 0]))
    next_ids = torch.tensor([[2], [2]])
    with torch.no_grad():
        reordered = model(
            next_ids, cache=cache2, use_cache=True
        ).logits
        expected = model(
            torch.cat((ids.flip(0), next_ids), dim=1), use_cache=False
        ).logits[:, -1:]
    torch.testing.assert_close(reordered, expected, rtol=1e-4, atol=1e-4)

    cache3 = Step5Cache(config)
    with torch.no_grad():
        model(ids, cache=cache3, use_cache=True)
    cache3.batch_repeat_interleave(2)
    assert cache3.get_seq_length() == 9
    cache3.batch_select_indices(torch.tensor([1, 2]))
    with torch.no_grad():
        selected = model(
            next_ids, cache=cache3, use_cache=True
        ).logits
    with torch.no_grad():
        expected = model(
            torch.cat((ids, next_ids), dim=1), use_cache=False
        ).logits[:, -1:]
    torch.testing.assert_close(selected, expected, rtol=1e-4, atol=1e-4)

    cache3.reset()
    assert cache3.get_seq_length() == 0


@pytest.mark.parametrize("mask_kind", ["full", "chunk", "omitted"])
def test_padded_cache_continuation_matches_uncached(mask_kind):
    torch.manual_seed(83)
    config = _tiny_text_config(
        num_hidden_layers=2,
        layer_types=["full_attention", "sliding_attention"],
        sparse_config={
            "enabled": True,
            "proxy_dim": 4,
            "sparse_indexer_rope_dim": 2,
            "sparse_indexer_num_heads": 4,
            "num_provider_groups": 2,
            "topk": 2,
            "region_block_size": 2,
        },
    )
    model = Step5ForCausalLM(config).eval()
    ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5], [0, 6, 7, 8, 9, 10, 11]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1]])
    split = 5
    continuation_mask = {
        "full": mask,
        "chunk": mask[:, split:],
        "omitted": None,
    }[mask_kind]
    with torch.inference_mode():
        for param in model.parameters():
            param.normal_(0, 0.2)
        expected = model(ids, attention_mask=mask, use_cache=False).logits[:, split:]
        prefill = model(ids[:, :split], attention_mask=mask[:, :split], use_cache=True)
        actual = model(
            ids[:, split:],
            attention_mask=continuation_mask,
            cache=prefill.cache,
            use_cache=True,
        ).logits
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_output_attentions_reports_causal_probabilities():
    torch.manual_seed(102)
    config = _tiny_text_config(
        num_hidden_layers=2,
        layer_types=["full_attention", "sliding_attention"],
        sparse_config={
            "enabled": True,
            "proxy_dim": 4,
            "sparse_indexer_rope_dim": 2,
            "sparse_indexer_num_heads": 4,
            "num_provider_groups": 2,
            "topk": 1,
            "region_block_size": 2,
        },
    )
    model = Step5ForCausalLM(config).eval()
    ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5]])
    mask = ids.ne(0)
    with torch.inference_mode():
        output = model(ids, attention_mask=mask, use_cache=False, output_attentions=True)
        control = model(ids, attention_mask=mask, use_cache=False)
    torch.testing.assert_close(output.logits, control.logits, rtol=0, atol=0)
    assert control.attentions is None
    assert len(output.attentions) == 2
    for probabilities in output.attentions:
        assert probabilities.shape == (1, 4, 7, 7)
        assert not probabilities.triu(diagonal=1).any()
        assert not probabilities[..., :2].any()
        torch.testing.assert_close(probabilities.sum(dim=-1), mask.expand(1, 4, 7).float())
    assert not output.attentions[1][..., -1, :3].any()


def test_greedy_generation_matches_uncached():
    torch.manual_seed(13)
    config = _tiny_text_config(
        bos_token_id=0, eos_token_id=2, pad_token_id=0
    )
    model = Step5ForCausalLM(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.1)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        cached = model.generate(
            ids, max_new_tokens=4, do_sample=False, use_cache=True
        )
        uncached = model.generate(
            ids, max_new_tokens=4, do_sample=False, use_cache=False
        )
    assert torch.equal(cached, uncached)


def test_moe_router_ties_bias_and_unnormalized_weights():
    torch.manual_seed(5)
    config = _tiny_text_config(
        use_moe=True,
        moe_num_experts=4,
        moe_top_k=2,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        share_expert_dim=6,
        moe_layer_list=[0],
        moe_layers_enum="0",
        use_moe_router_bias=True,
        moe_router_scaling_factor=3.0,
    )
    router = Step5Router(config)
    with torch.no_grad():
        router.weight.zero_()
        router.bias.zero_()
    hidden = torch.zeros(2, 3, config.hidden_size)
    _, weights, order = router(hidden)
    assert order.tolist() == [
        [0, 1],
        [0, 1],
        [0, 1],
        [0, 1],
        [0, 1],
        [0, 1],
    ]
    torch.testing.assert_close(
        weights, torch.full_like(weights, 1.5), rtol=0, atol=1e-6
    )

    with torch.no_grad():
        router.bias.copy_(torch.tensor([0.1, 0.2, 0.0, 0.0]))
    _, weights, order = router(hidden)
    assert order.tolist() == [
        [1, 0],
        [1, 0],
        [1, 0],
        [1, 0],
        [1, 0],
        [1, 0],
    ]
    torch.testing.assert_close(
        weights, torch.full_like(weights, 1.5), rtol=0, atol=1e-6
    )

    with torch.no_grad():
        router.bias.zero_()
        router.weight.zero_()
        router.weight[0, 0] = 1.0
        hidden.zero_()
        hidden[..., 0] = 1.0
        router.renormalize = False
    _, unnormalized, _ = router(hidden)
    scores = torch.tensor(
        [torch.sigmoid(torch.tensor(1.0)).item(), 0.5]
    )
    expected = torch.tensor([scores[0] * 3.0, scores[1] * 3.0])
    torch.testing.assert_close(
        unnormalized[0], expected, rtol=1e-6, atol=1e-6
    )


def test_defused_moe_forward_matches_fused():
    torch.manual_seed(17)
    config = _tiny_text_config(
        use_moe=True,
        moe_num_experts=4,
        moe_top_k=2,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        share_expert_dim=6,
        moe_layer_list=[0],
        moe_layers_enum="0",
        use_moe_router_bias=True,
        moe_router_scaling_factor=3.0,
    )
    model = Step5ForCausalLM(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.1)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        fused = model(ids, use_cache=False).logits
        assert config._experts_implementation == "eager"
        assert _convert_model_with_defuser(
            Step5TextQModel, model, cleanup_original=False
        )
        defused = model(ids, use_cache=False).logits
    torch.testing.assert_close(defused, fused, rtol=0, atol=0)


def _vision_reference(model, pixels):
    state = {k: v.detach().double() for k, v in model.state_dict().items()}
    cfg = model.config
    x = F.conv2d(pixels.double(), state["patch_embedding.weight"], stride=cfg.patch_size)
    batch, width, gh, gw = x.shape
    tokens = x.permute(0, 2, 3, 1).reshape(batch, gh * gw, width)
    use_cls = cfg.use_cls_token
    if use_cls:
        cls_token = state["class_embedding"].view(1, 1, width).expand(
            batch, -1, -1
        )
        tokens = torch.cat((cls_token, tokens), dim=1)
    grid = cfg.image_size // cfg.patch_size
    positions = state["position_embedding"]
    cls_position = positions[:1] if use_cls else None
    if use_cls:
        positions = positions[1:]
    if gh == grid and gw == grid:
        positions = positions.reshape(1, gh * gw, width)
    else:
        positions = positions.reshape(1, grid, grid, width).permute(
            0, 3, 1, 2
        )
        positions = F.interpolate(
            positions, size=(gh, gw), mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1).reshape(1, gh * gw, width)
    if use_cls:
        positions = torch.cat(
            (cls_position.reshape(1, 1, width), positions), dim=1
        )
    tokens = tokens + positions
    tokens = F.layer_norm(
        tokens, (width,), state["patch_layernorm.weight"], state["patch_layernorm.bias"], 1e-5
    )
    heads = cfg.attention_heads
    head_dim = width // heads
    axis_dim = head_dim // 2
    inv = 1.0 / (
        10000.0
        ** (
            torch.arange(0, axis_dim, 2, dtype=torch.float64)
            / axis_dim
        )
    )

    def coord(axis):
        values = torch.arange(axis, dtype=torch.float64)
        if use_cls:
            values = values + 1.0
        return values[:, None] * inv[None, :]

    width_phase = coord(gw).repeat_interleave(2, dim=-1)[None].expand(
        gh, -1, -1
    )
    height_phase = coord(gh).repeat_interleave(2, dim=-1)[:, None, :].expand(
        -1, gw, -1
    )
    angles = torch.cat(
        (
            width_phase.reshape(-1, axis_dim),
            height_phase.reshape(-1, axis_dim),
        ),
        dim=-1,
    )
    if use_cls:
        angles = torch.cat(
            (
                torch.zeros(1, angles.shape[-1], dtype=angles.dtype),
                angles,
            ),
            dim=0,
        )
    cos = angles.cos()
    sin = angles.sin()

    def rotate_adjacent(t):
        return torch.stack((-t[..., 1::2], t[..., 0::2]), dim=-1).flatten(-2)

    for layer_idx in range(cfg.layers_hidden):
        prefix = f"layers.{layer_idx}."
        normed = F.layer_norm(
            tokens,
            (width,),
            state[prefix + "input_layernorm.weight"],
            state[prefix + "input_layernorm.bias"],
            1e-5,
        )
        qkv = F.linear(
            normed,
            state[prefix + "self_attn.fused_qkv.weight"],
            state[prefix + "self_attn.fused_qkv.bias"],
        )
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, -1, heads, head_dim).transpose(1, 2)
        k = k.view(batch, -1, heads, head_dim).transpose(1, 2)
        v = v.view(batch, -1, heads, head_dim).transpose(1, 2)
        q = q * cos + rotate_adjacent(q) * sin
        k = k * cos + rotate_adjacent(k) * sin
        attn = (
            torch.softmax((q @ k.transpose(-1, -2)) / head_dim**0.5, dim=-1)
            @ v
        )
        attn = attn.transpose(1, 2).reshape(batch, -1, width)
        attn = F.linear(
            attn,
            state[prefix + "self_attn.out.weight"],
            state[prefix + "self_attn.out.bias"],
        )
        tokens = tokens + attn * state[prefix + "layer_scale_1.gamma"]
        normed = F.layer_norm(
            tokens,
            (width,),
            state[prefix + "post_attention_layernorm.weight"],
            state[prefix + "post_attention_layernorm.bias"],
            1e-5,
        )
        up = F.linear(
            normed,
            state[prefix + "mlp.up.weight"],
            state[prefix + "mlp.up.bias"],
        )
        act = up * torch.sigmoid(1.702 * up)
        down = F.linear(
            act,
            state[prefix + "mlp.down.weight"],
            state[prefix + "mlp.down.bias"],
        )
        tokens = tokens + down * state[prefix + "layer_scale_2.gamma"]
    if use_cls:
        tokens = tokens[:, 1:, :]
    feat = tokens.transpose(1, 2).reshape(batch, width, gh, gw)
    feat = F.conv2d(
        feat,
        state["downsample.0.weight"],
        state["downsample.0.bias"],
        stride=2,
        padding=1,
    )
    feat = F.conv2d(
        feat,
        state["downsample.1.weight"],
        state["downsample.1.bias"],
        stride=2,
        padding=1,
    )
    return feat.flatten(2).transpose(1, 2)


@pytest.mark.parametrize("use_cls_token", [False, True])
def test_vision_rectangular_grid_interpolation_and_2d_rope(use_cls_token):
    torch.manual_seed(23)
    config = _tiny_vision_config(use_cls_token=use_cls_token)
    model = Step5VisionModel(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.1)
    pixels = torch.randn(1, 3, 4, 8)
    with torch.no_grad():
        actual = model(pixels)
    expected = _vision_reference(model, pixels)
    torch.testing.assert_close(actual.double(), expected, rtol=1e-4, atol=1e-4)


def test_multimodal_multiple_images_and_cache_pixel_cleanup():
    torch.manual_seed(29)
    outer = Step5Config(
        text_config=_tiny_text_config(),
        vision_config=_tiny_vision_config(),
        image_token_id=30,
        image_token_len=1,
        patch_token_len=1,
        use_im_start_end="true",
        projector_bias=False,
    )
    model = Step5ForConditionalGeneration(outer).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.1)
    pixels = torch.randn(2, 3, 8, 8)
    ids = torch.tensor([[1, 30, 2, 30, 3]])
    with torch.no_grad():
        output = model(
            input_ids=ids, pixel_values=pixels, use_cache=False
        ).logits
    features = model.modality_projector(model.vision_model(pixels))
    embeds = model.model.token_embedding(ids).clone()
    embeds[0, 1] = features[0]
    embeds[0, 3] = features[1]
    expected = model.lm_head(
        model.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
    )
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="image"):
        model(
            input_ids=torch.tensor([[1, 30, 2]]),
            pixel_values=pixels,
            use_cache=False,
        )
    cache = Step5Cache(outer)
    with torch.no_grad():
        model(ids, pixel_values=pixels, cache=cache, use_cache=True)
    prepared = model.prepare_inputs_for_generation(
        ids,
        cache=cache,
        pixel_values=pixels,
        attention_mask=torch.ones_like(ids),
        is_first_iteration=True,
    )
    assert "pixel_values" not in prepared


@pytest.mark.parametrize("use_embeds", [False, True])
@torch.no_grad()
def test_multimodal_beams_preserve_image_groups(use_embeds):
    torch.manual_seed(32)
    model = Step5ForConditionalGeneration(Step5Config(
        text_config=_tiny_text_config(),
        vision_config=_tiny_vision_config(),
        image_token_id=30,
        image_token_len=1,
        patch_token_len=1,
    )).eval()
    ids = torch.tensor([[1, 30, 2, 30, 3], [1, 2, 30, 4, 5]])
    pixels = torch.randn(3, 3, 8, 8)
    expected = model(ids, pixel_values=pixels).logits[:, -1]
    inputs = {"inputs_embeds": model.get_input_embeddings()(ids)} if use_embeds else {"input_ids": ids}
    result = model.generate(
        **inputs, pixel_values=pixels, num_beams=2, max_new_tokens=1,
        do_sample=False, output_logits=True, return_dict_in_generate=True,
    )
    torch.testing.assert_close(result.logits[0], expected.repeat_interleave(2, dim=0))


def test_text_checkpoint_strict_load_save_and_mtp_ignore():
    torch.manual_seed(101)
    config = _tiny_text_config(
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        num_attention_heads=2,
        num_attention_groups=1,
        head_dim=4,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
        ],
        rope_theta=[10000.0, 10000000.0, 10000.0],
        partial_rotary_factors=[1.0, 0.5, 1.0],
        swiglu_limits=[7.0, 7.0, 7.0],
        swiglu_limits_shared=[7.0, 7.0, 7.7],
        use_moe=True,
        moe_num_experts=4,
        moe_top_k=2,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
        share_expert_dim=6,
        moe_layer_list=[1],
        moe_layers_enum="1",
        use_moe_router_bias=True,
        moe_router_scaling_factor=3.0,
        sparse_config={
            "enabled": True,
            "proxy_dim": 4,
            "sparse_indexer_rope_dim": 2,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 1,
            "topk": 2,
            "region_block_size": 2,
            "apply_to_layer_types": ["full_attention"],
        },
    )
    model = Step5ForCausalLM(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 1)
    released, state = _released_state_dict(model)
    mtp_keys = {
        "model.layers.2.eh_proj.weight": torch.randn(8, 16),
        "model.layers.2.enorm.weight": torch.ones(8),
        "model.layers.2.transformer.shared_head.norm.weight": torch.ones(8),
    }
    released.update(mtp_keys)
    artifact, root = _artifact_dir()
    try:
        source = artifact / "source"
        source.mkdir()
        (source / "config.json").write_text(json.dumps(config.to_dict()))
        save_file(released, source / "model.safetensors")
        loaded = Step5ForCausalLM.from_pretrained(
            source, dtype=torch.float32, attn_implementation="eager"
        )
        loader_loaded = Step5TextQModel.loader.from_pretrained(
            source, dtype=torch.float32, attn_implementation="eager"
        )
        for key, value in state.items():
            torch.testing.assert_close(
                loader_loaded.state_dict()[key], value, rtol=0, atol=0
            )
        assert isinstance(
            Step5TextQModel.loader.load_config(source), Step5TextConfig
        )
        assert loaded.config._experts_implementation == "eager"
        assert any(
            r"layers\.2" in pattern
            for pattern in loaded._keys_to_ignore_on_load_unexpected
        )
        for key, value in state.items():
            torch.testing.assert_close(
                loaded.state_dict()[key], value, rtol=0, atol=0
            )
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.no_grad():
            torch.testing.assert_close(
                loaded(ids, use_cache=False).logits,
                model(ids, use_cache=False).logits,
                rtol=0,
                atol=0,
            )

        saved = artifact / "saved"
        loaded.save_pretrained(saved)
        with safe_open(saved / "model.safetensors", framework="pt") as handle:
            saved_keys = set(handle.keys())
        assert "model.layers.1.moe.gate_proj.weight" in saved_keys
        assert "model.layers.1.moe.gate.weight" in saved_keys
        assert "model.layers.1.moe.router_bias" in saved_keys
        assert "model.layers.1.self_attn.sparse_indexer_q.weight" in saved_keys
        assert "model.layers.1.self_attn.ssmax_s" in saved_keys
        assert "model.layers.0.mlp.gate_proj.weight" in saved_keys
        assert "model.layers.1.mlp.experts.gate.weight" not in saved_keys
        reloaded = Step5ForCausalLM.from_pretrained(
            saved, dtype=torch.float32, attn_implementation="eager"
        )
        for key, value in loaded.state_dict().items():
            torch.testing.assert_close(
                reloaded.state_dict()[key], value, rtol=0, atol=0
            )
        with torch.no_grad():
            torch.testing.assert_close(
                reloaded(ids, use_cache=False).logits,
                loaded(ids, use_cache=False).logits,
                rtol=0,
                atol=0,
            )
    finally:
        shutil.rmtree(artifact, ignore_errors=True)
        if root.exists() and not any(root.iterdir()):
            root.rmdir()

    assert (
        Step5TextQModel.checkpoint_key_for_load(
            "model.layers.1.moe.gate_proj.weight"
        )
        == "model.layers.1.mlp.experts.gate"
    )
    assert (
        Step5TextQModel.checkpoint_key_for_save(
            "model.layers.1.mlp.experts.gate"
        )
        == "model.layers.1.moe.gate_proj.weight"
    )
    wrapper = Step5TextQModel(
        model=loaded, quantized=False, quantize_config=None
    )
    assert wrapper.out_of_model_tensors == {
        "prefixes": ["model.layers.2"]
    }


def test_multimodal_checkpoint_strict_load_save_and_mtp_prefix():
    torch.manual_seed(211)
    outer = Step5Config(
        text_config=_small_vl_text_config(),
        vision_config=_tiny_vision_config(),
        image_token_id=30,
        image_token_len=1,
        patch_token_len=1,
        use_im_start_end="true",
        projector_bias=False,
    )
    model = Step5ForConditionalGeneration(outer).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 1)
    released, state = _released_state_dict(model)
    # The released and canonical paths are specified independently.
    vision_keys = {
        "vision_model.conv1.weight": "vision_model.patch_embedding.weight",
        "vision_model.ln_pre.bias": "vision_model.patch_layernorm.bias",
        "vision_model.positional_embedding": "vision_model.position_embedding",
        "vision_model.vit_downsampler1.bias": "vision_model.downsample.0.bias",
        "vision_model.vit_downsampler2.bias": "vision_model.downsample.1.bias",
        "vit_large_projector.weight": "modality_projector.weight",
    }
    for released_key, canonical_key in vision_keys.items():
        released[released_key] = state[canonical_key]
    released["model.layers.1.eh_proj.weight"] = torch.randn(8, 16)
    artifact, root = _artifact_dir()
    try:
        source = artifact / "source"
        source.mkdir()
        (source / "config.json").write_text(json.dumps(outer.to_dict()))
        save_file(released, source / "model.safetensors")
        loaded = Step5ForConditionalGeneration.from_pretrained(
            source, dtype=torch.float32, attn_implementation="eager"
        )
        loader_loaded = Step5VLQModel.loader.from_pretrained(
            source, dtype=torch.float32, attn_implementation="eager"
        )
        for key, value in state.items():
            torch.testing.assert_close(
                loader_loaded.state_dict()[key], value, rtol=0, atol=0
            )
        assert isinstance(
            Step5VLQModel.loader.load_config(source), Step5Config
        )
        assert any(
            r"layers\.1" in pattern
            for pattern in loaded.model._keys_to_ignore_on_load_unexpected
        )
        for key, value in state.items():
            torch.testing.assert_close(
                loaded.state_dict()[key], value, rtol=0, atol=0
            )
        ids = torch.tensor([[1, 30, 2, 3]])
        pixels = torch.randn(1, 3, 8, 8)
        with torch.no_grad():
            torch.testing.assert_close(
                loaded(ids, pixel_values=pixels, use_cache=False).logits,
                model(ids, pixel_values=pixels, use_cache=False).logits,
                rtol=0,
                atol=0,
            )
        saved = artifact / "saved"
        loaded.save_pretrained(saved)
        with safe_open(saved / "model.safetensors", framework="pt") as handle:
            saved_keys = set(handle.keys())
        assert (
            "vision_model.transformer.resblocks.0.attn.in_proj_weight"
            in saved_keys
        )
        assert (
            "vision_model.transformer.resblocks.0.attn.in_proj_bias"
            in saved_keys
        )
        assert (
            "vision_model.transformer.resblocks.0.mlp.c_fc.weight"
            in saved_keys
        )
        assert set(vision_keys) <= saved_keys
        assert not (set(vision_keys.values()) & saved_keys)
        assert "model.layers.0.moe.gate_proj.weight" in saved_keys
        assert "model.layers.0.moe.gate.weight" in saved_keys
        assert "model.layers.0.mlp.gate.weight" not in saved_keys
        assert "model.layers.0.self_attn.q_proj.weight" in saved_keys
        assert "model.layers.0.self_attn.sparse_indexer_q.weight" in saved_keys
        reloaded = Step5ForConditionalGeneration.from_pretrained(
            saved, dtype=torch.float32, attn_implementation="eager"
        )
        with torch.no_grad():
            torch.testing.assert_close(
                reloaded(
                    ids, pixel_values=pixels, use_cache=False
                ).logits,
                loaded(
                    ids, pixel_values=pixels, use_cache=False
                ).logits,
                rtol=0,
                atol=0,
            )
    finally:
        shutil.rmtree(artifact, ignore_errors=True)
        if root.exists() and not any(root.iterdir()):
            root.rmdir()

    assert (
        Step5VLQModel.checkpoint_key_for_load(
            "vision_model.transformer.resblocks.0.attn.in_proj_weight"
        )
        == "vision_model.layers.0.self_attn.fused_qkv.weight"
    )
    assert (
        Step5VLQModel.checkpoint_key_for_save(
            "vision_model.layers.0.self_attn.fused_qkv.weight"
        )
        == "vision_model.transformer.resblocks.0.attn.in_proj_weight"
    )
    wrapper = Step5VLQModel(
        model=loaded, quantized=False, quantize_config=None
    )
    assert wrapper.out_of_model_tensors == {
        "prefixes": ["model.layers.1"]
    }


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_load_preserves_released_fp32_parameters(dtype):
    torch.manual_seed(307)
    config = _tiny_text_config(
        hidden_size=8,
        intermediate_size=12,
        num_attention_heads=2,
        num_attention_groups=1,
        head_dim=4,
        dtype="bfloat16",
        layer_types=["full_attention"],
        use_moe=True,
        moe_num_experts=4,
        moe_top_k=2,
        moe_intermediate_size=6,
        share_expert_dim=6,
        moe_layer_list=[0],
        moe_layers_enum="0",
        use_moe_router_bias=True,
        sparse_config={
            "enabled": True,
            "proxy_dim": 4,
            "sparse_indexer_rope_dim": 2,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 1,
            "topk": 2,
            "region_block_size": 2,
            "apply_to_layer_types": ["full_attention"],
        },
    )
    model = Step5ForCausalLM(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.5)
    released, _ = _released_state_dict(model)
    expected_fp32 = {
        "model.layers.0.input_layernorm.weight": "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight": "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_norm.weight": "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight": "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.self_attn.sparse_indexer_q_norm.weight": "model.layers.0.self_attn.indexer.q_norm.weight",
        "model.layers.0.self_attn.sparse_indexer_k_norm.weight": "model.layers.0.self_attn.indexer.k_norm.weight",
        "model.layers.0.self_attn.sparse_indexer_k_norm.bias": "model.layers.0.self_attn.indexer.k_norm.bias",
        "model.layers.0.self_attn.sparse_indexer_w.weight": "model.layers.0.self_attn.indexer.w.weight",
        "model.norm.weight": "model.final_layernorm.weight",
        "model.layers.0.moe.router_bias": "model.layers.0.mlp.router.bias",
        "model.layers.0.self_attn.ssmax_s": "model.layers.0.self_attn.ssmax_s",
    }
    for released_key in expected_fp32:
        released[released_key].fill_(1 + 2**-12)
    artifact, root = _artifact_dir()
    try:
        source = artifact / "source"
        source.mkdir()
        (source / "config.json").write_text(json.dumps(config.to_dict()))
        save_file(released, source / "model.safetensors")
        loaded = Step5ForCausalLM.from_pretrained(
            source, dtype=dtype, attn_implementation="eager"
        )
        state = loaded.state_dict()
        for released_key, runtime_key in expected_fp32.items():
            assert state[runtime_key].dtype == torch.float32, runtime_key
            torch.testing.assert_close(state[runtime_key], released[released_key], rtol=0, atol=0)
        for name in (
            "model.layers.0.self_attn.q.weight",
            "model.layers.0.mlp.experts.gate",
            "lm_head.weight",
        ):
            assert state[name].dtype == dtype, name
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            logits = loaded(ids, use_cache=False).logits
        assert logits.dtype == dtype
        assert torch.isfinite(logits).all()
    finally:
        shutil.rmtree(artifact, ignore_errors=True)
        if root.exists() and not any(root.iterdir()):
            root.rmdir()
