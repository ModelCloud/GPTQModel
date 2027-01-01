# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint, cache and routed arithmetic coverage for standalone Laguna."""

import hashlib
import json

import pytest
import torch
from torch.nn import functional as F

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_falcon_h1 import compare_request_state, padding_probe
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


_HEAD_DIM = 16
_HEADS = {"per-head": (4, 8), "per-element": (4, 6)}


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_laguna_bf16_attention_is_invariant_to_cached_prefix(monkeypatch, device):
    from gptqmodel_torch import attention as attention_math
    from gptqmodel_torch import laguna_attention

    config = {"model_type": "laguna", "hidden_size": 32, "layer_types": ["full_attention"], "gating": False}
    with torch.device("meta"):
        attn = laguna_attention.LagunaAttn(config, 0, 4, 4, 8, None)
    generator = torch.Generator().manual_seed(24)
    q, k, v = [torch.randn((1, 4, 7, 8), generator=generator).to(device, torch.bfloat16) for _ in range(3)]
    full = attn.attend(q, k, v, None)
    prefix = attn.attend(q[:, :, :3], k[:, :, :3], v[:, :, :3], None)
    causal = torch.arange(7, device=device)[None, :] <= torch.arange(3, 7, device=device)[:, None]
    suffix = attn.attend(q[:, :, 3:], k, v, causal)
    assert torch.equal(full, torch.cat((prefix, suffix), dim=2))

    grouped_mask = torch.ones((1, 4, 7, 7), device=device, dtype=torch.bool).tril_()
    grouped_mask[:, :, 0] = False
    grouped_mask[:, 2:, 1:, 0] = False
    k, v = k[:, ::2], v[:, ::2]
    expected = attn.attend(q, k, v, grouped_mask)
    math_calls = []
    math_attention = torch._scaled_dot_product_attention_math

    def count_math_attn(*args, **kwargs):
        math_calls.append(args[0].shape[-2])
        return math_attention(*args, **kwargs)

    monkeypatch.setattr(attention_math, "_ATTN_SCORE_ELEMENTS", 14)
    monkeypatch.setattr(torch, "_scaled_dot_product_attention_math", count_math_attn)
    sliced = attn.attend(q, k, v, grouped_mask)
    assert torch.equal(expected, sliced)
    assert sliced[:, :, 0].count_nonzero() == 0
    # A 14-element score budget splits this 4-head, 7-query, 7-key problem into
    # several math calls. A single call means the budget was not read and the
    # tiled path was never exercised.
    assert len(math_calls) > 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_laguna_bf16_packed_projections_are_invariant_to_token_batch(laguna_packed):
    from gptqmodel_torch import load_checkpoint

    for path in laguna_packed.values():
        model = load_checkpoint(path, device="cuda", dtype=torch.bfloat16)
        ids = torch.tensor([[1, 5, 3, 11, 7, 13, 29, 17, 2, 8, 6]], device="cuda")
        expected = model(ids).logits
        head = model(ids[:, :3], use_cache=True)
        tail = model(ids[:, 3:], cache=head.cache, use_cache=True)
        assert torch.equal(expected, torch.cat((head.logits, tail.logits), dim=1))


def _release_weights(weights):
    tensors = {}
    banks = (".experts.gate_up_proj", ".experts.down_proj")
    for name, tensor in weights.items():
        if name.endswith(banks):
            prefix, _, projection = name.rpartition(".")
            for expert, bank in enumerate(tensor):
                parts = (("gate_proj", "up_proj"), bank.chunk(2)) if projection == "gate_up_proj" else (
                    ("down_proj",), (bank,),
                )
                for stem, weight in zip(*parts, strict=True):
                    tensors[f"{prefix}.{expert}.{stem}.weight"] = weight.clone()
        else:
            name = name.replace(".shared_experts.", ".shared_expert.").replace(
                ".mlp.router.e_score_correction_bias", ".mlp.experts.e_score_correction_bias",
            )
            tensors[name] = tensor
    return tensors


def _save_dense(directory, gating):
    from gptqmodel.models.ports.native.laguna.configuration_laguna import LagunaConfig
    from gptqmodel.models.ports.native.laguna.modeling_laguna import LagunaForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    config = LagunaConfig(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_attention_heads_per_layer=list(_HEADS[gating]),
        num_key_value_heads=2, head_dim=_HEAD_DIM, gating=gating,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, moe_routed_scaling_factor=2.5,
        moe_router_logit_softcapping=1.3,
        layer_types=["full_attention", "sliding_attention"], mlp_layer_types=["dense", "sparse"],
        sliding_window=4, max_position_embeddings=128,
        rope_parameters={
            "full_attention": {
                "rope_type": "yarn", "rope_theta": 500000.0, "partial_rotary_factor": 0.5,
                "original_max_position_embeddings": 16, "factor": 8.0, "attention_factor": 1.25,
                "beta_fast": 32.0, "beta_slow": 1.0,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0},
        },
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(1127)
        model = LagunaForCausalLM(config).half().eval()
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.uniform_(0.7, 1.4)
            layer.self_attn.k_norm.weight.uniform_(0.6, 1.3)
            layer.self_attn.g_proj.weight.uniform_(-0.12, 0.10)
        router = model.model.layers[1].mlp.router
        router.e_score_correction_bias.copy_(torch.tensor([0.0, -0.03, 0.07, -0.1]))
    weights = model.state_dict()
    if gating == "per-head":
        weights = _release_weights(weights)
    model.save(directory, state_dict=weights, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="30KB")), save_original_format=False)
    save_tokenizer(directory)
    config_path = directory / "config.json"
    metadata = json.loads(config_path.read_text())
    metadata["auto_map"] = {"AutoModelForCausalLM": "missing.Model"}
    if gating == "per-head":
        metadata["gating_types"] = ["per_head", "per_head"]
    config_path.write_text(json.dumps(metadata))


@pytest.fixture(scope="module")
def laguna_packed(tmp_path_factory):
    paths = {}
    for gating, fmt in (("per-head", "convert"), ("per-element", "convert_gptq_v2")):
        root = tmp_path_factory.mktemp(f"laguna-{gating}")
        _save_dense(root / "source", gating)
        paths[gating] = convert_sharded(root / "source", root / "packed", fmt)
    return paths


@pytest.mark.parametrize("gating", _HEADS)
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_laguna_packed_cache_and_dispatch(laguna_packed, tmp_path, gating, device):
    from gptqmodel_torch import load_checkpoint

    packed = laguna_packed[gating]
    check_packed_moe(packed, tmp_path, device, 26, attention="sdpa")
    model = load_checkpoint(packed, device=device)
    assert model.layer_windows == (None, 4)
    for layer, heads in zip(model.model.layers, _HEADS[gating], strict=True):
        assert layer.self_attn.q.out_features == heads * _HEAD_DIM
        assert layer.self_attn.g_proj.out_features == (heads if gating == "per-head" else heads * _HEAD_DIM)
    assert model.model.layers[1].mlp.router.e_score_correction_bias.shape == (4,)
    compare_request_state(model, device, atol=2e-3, rtol=4e-3)
    padded = padding_probe(model, device)["padded"]
    unpadded = torch.cat([
        model(torch.tensor([ids], device=device)).logits[0].float().cpu()
        for ids in ([3, 11, 5], [3, 5, 6, 7, 8])
    ])
    torch.testing.assert_close(padded, unpadded, atol=1e-3, rtol=3e-3)


@torch.inference_mode()
def test_laguna_bf16_routing_matches_release_rounding(laguna_packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(laguna_packed["per-head"], dtype=torch.bfloat16)
    mlp = model.model.layers[1].mlp
    generator = torch.Generator().manual_seed(1447)
    hidden = torch.randn((1, 13, 64), generator=generator, dtype=torch.float32).mul_(2.0).bfloat16()
    rows = hidden.flatten(0, 1)
    logits = F.linear(rows, mlp.router.weight.to(rows)).float()
    scores = ((logits / 1.3).tanh() * 1.3).sigmoid()
    chosen = (scores + mlp.router.e_score_correction_bias.float()).argsort(descending=True, stable=True)[:, :2]
    assert not torch.equal(chosen, scores.argsort(descending=True, stable=True)[:, :2])
    normalized = scores.gather(-1, chosen)
    normalized = normalized / normalized.sum(-1, keepdim=True)
    late_scale, early_scale = torch.zeros_like(rows), torch.zeros_like(rows)
    for expert_id, expert in enumerate(mlp.experts):
        row, slot = (chosen == expert_id).nonzero(as_tuple=True)
        if row.numel():
            projected = expert(rows[row])
            weight = normalized[row, slot, None]
            late_scale[row] += projected * weight.to(rows.dtype)
            early_scale[row] += projected * (weight * 2.5).to(rows.dtype)
    shared = mlp.shared_experts(hidden)
    expected = (late_scale * 2.5).view_as(hidden) + shared
    assert not torch.equal(expected, early_scale.view_as(hidden) + shared)
    torch.testing.assert_close(mlp(hidden), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_laguna_reverse_load_order_preserves_both_attention_gate_layouts(laguna_packed, device):
    from gptqmodel_torch import load_checkpoint

    def run(path):
        model = load_checkpoint(path, device=device)
        ids = torch.tensor([[1, 7, 5, 2, 4, 6, 3]], device=device)
        first = model(ids[:, :-2], use_cache=True)
        cached = model(ids[:, -2:], cache=first.cache, use_cache=True).logits
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        dispatch.submit("probe", ids[0].tolist(), max_new_tokens=2)
        events = [event for _ in range(ids.size(1) + 2) for event in dispatch.step()]
        assert len(events) == 2 and events[-1][2]
        return first.logits, cached, events

    before = {name: run(path) for name, path in laguna_packed.items()}
    for name, path in reversed(laguna_packed.items()):
        prefill, cached, events = run(path)
        expected_prefill, expected_cached, expected_events = before[name]
        assert torch.equal(prefill, expected_prefill)
        assert torch.equal(cached, expected_cached)
        assert events == expected_events


@pytest.mark.parametrize(
    "layers,width,expert,local_heads,top_k,gating,original,factor,beta,amplitude,count,packed_count,digest",
    [
        (40, 2048, 512, 64, 8, True, 4096, 64, 64, 1.4158883083359672, 30513, 30232,
         "db04f030ffc58be7b28dd9d557ae3a20ac9838d567863569f79c9fcfedd36d48"),
        (40, 2048, 512, 64, 8, "per-head", 8192, 32, 64, 1.3465735902799727, 30513, 30232,
         "db04f030ffc58be7b28dd9d557ae3a20ac9838d567863569f79c9fcfedd36d48"),
        (48, 3072, 1024, 72, 10, "per-head", 8192, 128, 32, 1.4852030263919618, 36769, 36432,
         "aa486a143f8d731df1d0f802659a5dc2f889ac9ec2b90cba5ec22624cd9892f1"),
    ],
    ids=["XS.2", "XS-2.1", "S-2.1"],
)
def test_released_laguna_checkpoint_inventories(
    layers, width, expert, local_heads, top_k, gating, original, factor, beta, amplitude, count, packed_count, digest,
):
    from gptqmodel_torch.checkpoint import CheckpointIndexView, _source_shapes
    from gptqmodel_torch.laguna import StandaloneLaguna

    config = {
        "model_type": "laguna", "vocab_size": 100352, "hidden_size": width, "intermediate_size": 4 * width,
        "num_hidden_layers": layers, "num_attention_heads": 48, "num_key_value_heads": 8, "head_dim": 128,
        "max_position_embeddings": original * factor, "gating": gating, "sliding_window": 512,
        "num_attention_heads_per_layer": [48, local_heads, local_heads, local_heads] * (layers // 4),
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention"] * (layers // 4),
        "moe_intermediate_size": expert, "shared_expert_intermediate_size": expert, "num_experts": 256,
        "num_experts_per_tok": top_k, "moe_routed_scaling_factor": 2.5,
        "rope_parameters": {
            "full_attention": {
                "rope_type": "yarn", "rope_theta": 500000.0, "factor": factor, "partial_rotary_factor": 0.5,
                "original_max_position_embeddings": original, "beta_fast": beta, "attention_factor": amplitude,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneLaguna(config)
    shapes, packed = _source_shapes(model)
    released = {
        name.replace(".post_attn_layernorm.", ".post_attention_layernorm.")
        .replace(".mlp.shared_experts.", ".mlp.shared_expert.").replace(
            ".mlp.router.e_score_correction_bias", ".mlp.experts.e_score_correction_bias",
        ): shape for name, shape in shapes.items()
    }
    assert model.normalize_checkpoint_index(CheckpointIndexView(released)).refs == shapes
    assert len(packed) == packed_count and len(released) == count
    assert hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


@pytest.mark.parametrize("factor,beta_fast,attention_factor", [
    (32, 64, 1.3465735902799727), (128, 32, 1.4852030263919618),
], ids=["XS-2.1", "S-2.1"])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_released_laguna_rotary_at_context_limit(factor, beta_fast, attention_factor, device):
    from gptqmodel.models.ports.native.laguna.configuration_laguna import LagunaConfig
    from gptqmodel.models.ports.native.laguna.modeling_laguna import LagunaRotaryEmbedding
    from gptqmodel_torch.laguna_attention import LagunaRotary

    original = 8192
    config = LagunaConfig(
        num_hidden_layers=2, head_dim=128, max_position_embeddings=original * factor,
        layer_types=["full_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {
                "rope_type": "yarn", "rope_theta": 500000.0, "factor": factor, "partial_rotary_factor": 0.5,
                "original_max_position_embeddings": original, "beta_fast": beta_fast, "beta_slow": 1.0,
                "attention_factor": attention_factor,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
    )
    expected = LagunaRotaryEmbedding(config).to(device=device)
    with torch.device("meta"):
        rotary = LagunaRotary(config.to_dict(), config.head_dim)
    rotary.initialize_runtime_buffers(device)
    rotary.bfloat16()
    assert not rotary.state_dict()
    positions = torch.tensor([[0, 511, 512, original - 1, original, config.max_position_embeddings - 1]], device=device)
    for dtype in (torch.float32, torch.bfloat16):
        for kind, actual in rotary(positions, dtype).items():
            target = expected(torch.empty((), dtype=dtype, device=device), positions, kind)
            for table, reference in zip(actual, target, strict=True):
                torch.testing.assert_close(table.squeeze(1), reference, rtol=0, atol=0)
