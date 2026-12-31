# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed routing, fused attention, and release layouts for Bailing MoE."""

import hashlib
import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_falcon_h1 import compare_request_state, padding_probe
from tests.test_standalone_llama import _PROMPTS, convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]
_ARCHITECTURES = {True: ["BailingMoeForCausalLM"], False: ["BailingMoeV2ForCausalLM"]}


@pytest.fixture(scope="module", params=[True, False], ids=["lite", "flash"])
def packed_bailing(request, tmp_path_factory):
    from gptqmodel.models.ports.bailing_moe.modeling_bailing import BailingForCausalLM
    from tests.test_bailing_moe_local_port import tiny_config
    from tests.test_llama_local_port import save_tokenizer

    legacy = request.param
    config = tiny_config(
        "legacy_gqa" if legacy else "dense",
        vocab_size=96, hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, first_k_dense_replace=0 if legacy else 1, num_experts=4, moe_intermediate_size=32,
        n_group=2, topk_group=1, max_position_embeddings=128,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(4346 if legacy else 4347)
        model = BailingForCausalLM(config).eval().half()
        if not legacy:
            for layer in model.model.layers:
                layer.self_attn.query_layernorm.weight.uniform_(0.75, 1.25)
                layer.self_attn.key_layernorm.weight.uniform_(0.65, 1.35)
            model.model.layers[1].mlp.router.expert_bias.copy_(torch.linspace(-0.03, 0.02, 4))
    root = tmp_path_factory.mktemp("bailing-moe")
    source = root / "dense"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")), save_original_format=False)
    save_tokenizer(source)
    config_path = source / "config.json"
    payload = json.loads(config_path.read_text())
    payload["auto_map"] = {"AutoModelForCausalLM": "fail.Unused"}
    config_path.write_text(json.dumps(payload))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python was executed')\n")
    return legacy, {
        mode: convert_sharded(source, root / mode, mode)
        for mode in ("convert", "convert_gptq_v2")
    }


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mode", ["convert", "convert_gptq_v2"])
@torch.inference_mode()
def test_bailing_packed_cache_and_dispatch(packed_bailing, mode, device, tmp_path):
    from gptqmodel_torch import load_checkpoint

    legacy, paths = packed_bailing
    check_packed_moe(paths[mode], tmp_path, device, 34 if legacy else 22)
    model = load_checkpoint(paths[mode], device=device)
    attn = model.model.layers[0].self_attn
    assert attn.fused_qkv_widths == (64, 32, 32)
    assert model.rotary_width == (16 if legacy else 8)
    gate = model.model.layers[-1].mlp.router
    if legacy:
        assert not hasattr(gate, "expert_bias")
    else:
        assert gate.expert_bias.dtype == torch.float32
    compare_request_state(model, device, atol=2e-3, rtol=4e-3)
    padded = padding_probe(model, device)["padded"]
    unpadded = torch.cat([
        model(torch.tensor([ids], device=device)).logits[0].float().cpu()
        for ids in ([3, 11, 5], [3, 5, 6, 7, 8])
    ])
    torch.testing.assert_close(padded, unpadded, atol=1e-3, rtol=4e-3)


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_bailing_group_mask_and_exact_ties(device):
    from gptqmodel_torch.mla import deepseek_v3_topk

    logits = torch.tensor([[0.125, -0.25, 0.5, -0.5, 0.75, -0.75]], device=device)
    original = logits.sigmoid()
    bias = torch.tensor([-1.0, -0.5, -0.6, -0.9, -0.5, -0.6], device=device) - original[0]
    weights, indices = deepseek_v3_topk(logits, bias, 3, 1, 2, True, 2.5, stable=True, inactive_score=-torch.inf)
    # Group two wins. No inactive group may win a slot when all rankings are negative.
    assert indices.tolist() == [[4, 5]]
    expected = original[:, 4:]
    torch.testing.assert_close(weights, expected / expected.sum(-1, keepdim=True) * 2.5)
    bias = torch.tensor([-1.5, -0.75, -0.75, -1.5, -0.75, -1.5], device=device)
    _, indices = deepseek_v3_topk(torch.zeros_like(logits), bias, 3, 2, 2, True, 2.5, stable=True, inactive_score=-torch.inf)
    assert indices.tolist() == [[1, 2]]


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_bailing_load_other_projection_format_then_repeat(packed_bailing, device):
    from gptqmodel_torch import load_checkpoint

    _, paths = packed_bailing
    ids = torch.tensor([_PROMPTS["first"]], device=device)

    def probe(path):
        model = load_checkpoint(path, device=device)
        partial = model(ids[:, :-2], use_cache=True)
        cached = model(ids[:, -2:], cache=partial.cache, use_cache=True).logits
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        dispatch.submit("probe", ids[0].tolist(), max_new_tokens=2)
        events = [event for _ in range(ids.size(1) + 2) for event in dispatch.step()]
        assert len(events) == 2 and events[-1][2]
        return partial.logits, cached, events

    previous = {mode: probe(path) for mode, path in paths.items()}
    for mode, path in reversed(paths.items()):
        logits, cached, events = probe(path)
        expected_logits, expected_cached, expected_events = previous[mode]
        assert torch.equal(logits, expected_logits)
        assert torch.equal(cached, expected_cached)
        assert events == expected_events


@pytest.mark.parametrize(
    "legacy,width,inner,layers,heads,kv_heads,expert_inner,shared,dense,count,digest",
    [
        pytest.param(
            True, 2048, 5632, 28, 16, 4, 1408, 2, 0, 5603,
            "d9a0bb4641d74a76fa9f8f7c938bb8a9836421cfbfbd2a891e681895061d5963", id="lite",
        ),
        pytest.param(
            True, 5376, 12288, 88, 56, 8, 3072, 1, 0, 17603,
            "eb40b4f20e7f3c8a9e7272e572256f48cc28af730c6868f86a349cf30a268521", id="plus",
        ),
        pytest.param(
            False, 2048, 5120, 20, 16, 4, 512, 1, 1, 14813,
            "e961392dd02d2f763960ca9183df4ebe4da2645746ae7236920a3c09e48505b3", id="mini-2.0",
        ),
        pytest.param(
            False, 4096, 9216, 32, 32, 4, 1024, 1, 1, 24161,
            "8a75825cd42397613c92bd04ee6a3bd3e3669fdd7ba965251dfc907c04132f59", id="flash-2.0",
        ),
        pytest.param(
            False, 8192, 18432, 80, 64, 8, 2048, 1, 4, 59243,
            "9c9ae6239c7083a7e0b15a4bbe774f7b5a856ea2c8c5db3c80527b5cc488ef95", id="1t",
        ),
    ],
)
def test_bailing_full_released_tensor_inventory(legacy, width, inner, layers, heads, kv_heads, expert_inner, shared, dense, count, digest):
    from gptqmodel_torch.bailing import StandaloneBailingMoe
    from gptqmodel_torch.checkpoint import _source_shapes

    experts = 64 if legacy else 256
    config = {
        "model_type": "bailing_moe", "architectures": _ARCHITECTURES[legacy], "head_dim": 128,
        "vocab_size": 126464 if legacy else 157184, "hidden_size": width, "intermediate_size": inner,
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "num_experts": experts, "moe_intermediate_size": expert_inner, "num_shared_experts": shared,
        "first_k_dense_replace": dense, "rotary_dim": 64 if layers == 80 else None, "norm_head": legacy,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneBailingMoe(config)
    shapes, projections = _source_shapes(model)
    expected = 2 * layers + 3 * dense + (layers - dense) * 3 * (experts + 1)
    assert len(shapes) == count and len(projections) == expected
    serialized = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(serialized).hexdigest() == digest
