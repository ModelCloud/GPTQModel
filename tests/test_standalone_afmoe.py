# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify packed AFMoE attention, expert routing and mixed-window decoding."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_falcon_h1 import compare_request_state, padding_probe
from tests.test_standalone_llama import _PROMPTS, convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module")
def packed_models(tmp_path_factory):
    from gptqmodel.models.ports.native.afmoe.modeling_afmoe import AfmoeForCausalLM
    from tests.test_afmoe_local_port import VendoredAfmoeConfig, split_expert_checkpoint, tiny_config
    from tests.test_llama_local_port import save_tokenizer

    config = tiny_config(
        vocab_size=96, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
        num_attention_heads=4, num_key_value_heads=2, num_experts=4, head_dim=16,
        eos_token_id=2, bos_token_id=1, max_position_embeddings=128,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(1723)
        model = AfmoeForCausalLM(VendoredAfmoeConfig.from_dict(config.to_dict())).eval().half()
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.uniform_(0.7, 1.4)
            layer.self_attn.k_norm.weight.uniform_(0.6, 1.3)
            layer.self_attn.gate.weight.uniform_(-0.1, 0.12)
            layer.post_attn_layernorm.weight.uniform_(0.8, 1.2)
            layer.post_mlp_layernorm.weight.uniform_(0.8, 1.2)
        model.model.layers[1].mlp.router.gate.weight.normal_(std=0.16)
        model.model.layers[1].mlp.expert_bias.copy_(torch.tensor([0.03, -0.08, 0.20, -0.05]))
    paths = {}
    for mode in ("convert", "convert_gptq_v2"):
        root = tmp_path_factory.mktemp(f"afmoe-{mode}")
        source = root / "dense"
        weights = split_expert_checkpoint(model) if mode == "convert" else model.state_dict()
        model.save(source, state_dict=weights, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")), save_original_format=False)
        save_tokenizer(source)
        config_path = source / "config.json"
        payload = json.loads(config_path.read_text())
        payload["auto_map"] = {"AutoModelForCausalLM": "malicious_model.Unused"}
        config_path.write_text(json.dumps(payload))
        (source / "malicious_model.py").write_text("raise AssertionError('checkpoint Python executed')\n")
        paths[mode] = convert_sharded(source, root / "packed", mode)
    return paths


_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]


@pytest.mark.parametrize("mode", ["convert", "convert_gptq_v2"])
@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_packed_afmoe_cache_and_dispatch(packed_models, tmp_path, mode, device):
    from gptqmodel_torch import load_checkpoint

    packed = packed_models[mode]
    check_packed_moe(packed, tmp_path, device, 28, attention="sdpa")
    model = load_checkpoint(packed, device=device)
    assert model.layer_windows == (4, None)
    assert model.model.layers[1].mlp.expert_bias.dtype == torch.float32
    compare_request_state(model, device, atol=2e-3, rtol=4e-3)
    padded = padding_probe(model, device)["padded"]
    unpadded = torch.cat([
        model(torch.tensor([ids], device=device)).logits[0].float().cpu()
        for ids in ([3, 11, 5], [3, 5, 6, 7, 8])
    ])
    torch.testing.assert_close(padded, unpadded, atol=1e-3, rtol=4e-3)


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_afmoe_router_bias_changes_ranking_and_keeps_fp32_weights(device):
    from gptqmodel_torch.afmoe import _AfmoeRouter

    config = {
        "hidden_size": 8, "experts": 4, "experts_per_token": 2,
        "route_scale": 2.826, "score_func": "sigmoid", "route_norm": True,
    }
    router = _AfmoeRouter(config).to(device=device, dtype=torch.bfloat16)
    router.gate.weight.copy_(torch.tensor([[0.25], [0.125], [-0.25], [-0.5]], device=device).expand(4, 8))
    tokens = torch.full((2, 8), 0.125, dtype=torch.bfloat16, device=device)
    scores = torch.sigmoid(F.linear(tokens, router.gate.weight).float())
    bias = torch.tensor([0.25, 1.25, 1.25, 1.25], device=device) - scores[0]
    weights, selected = router(tokens, bias)
    # Three adjusted scores share the top value. The last expert must lose the tie.
    assert torch.equal(selected, torch.tensor([[1, 2], [1, 2]], device=device))
    assert not torch.equal(scores.argsort(dim=-1, descending=True, stable=True)[:, :2], selected)
    values = scores[:, [1, 2]]
    exact = values * 2.826 / values.sum(dim=-1, keepdim=True)
    assert weights.dtype == torch.float32
    torch.testing.assert_close(weights, exact, atol=2e-7, rtol=0)


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_afmoe_reverse_load_order_keeps_activations_and_paged_tokens(packed_models, device):
    from gptqmodel_torch import load_checkpoint

    ids = torch.tensor([_PROMPTS["first"]], device=device)

    def probe(path):
        decoder = load_checkpoint(path, device=device)
        first = decoder(ids[:, :-2], use_cache=True)
        cached = decoder(ids[:, -2:], cache=first.cache, use_cache=True).logits
        dispatch = decoder.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        dispatch.submit("probe", ids[0].tolist(), max_new_tokens=2)
        events = [event for _ in range(ids.size(1) + 2) for event in dispatch.step()]
        assert len(events) == 2 and events[-1][2]
        return first.logits, cached, events

    previous = {mode: probe(path) for mode, path in packed_models.items()}
    for mode, path in reversed(packed_models.items()):
        prefill, cached, events = probe(path)
        expected_prefill, expected_cached, expected_events = previous[mode]
        assert torch.equal(prefill, expected_prefill)
        assert torch.equal(cached, expected_cached)
        assert events == expected_events


_INVENTORY = json.loads((Path(__file__).parent / "fixtures/ports/afmoe/checkpoint-schema.json").read_text())
_RELEASE_SHAPES = {
    "arcee-ai/Trinity-Nano-Preview": "6a4defe94930ed97ffbee0ca1c6846082ae8770cd6663c16ea53722ab5da8b64",
    "arcee-ai/Trinity-Mini": "fb41595a80d2572837caefa5972c479063a6871845b58cbc3ad4fcf6b75157bb",
    "arcee-ai/Trinity-Large-Preview": "cf0efb0c3ce19f7e337e45f323f44b0bc8a79f26b74c257f3566e68131922495",
}


@pytest.mark.parametrize("release", _INVENTORY["checkpoints"], ids=lambda release: release["repo"].split("/")[-1])
def test_afmoe_released_inventory(release):
    from gptqmodel_torch.afmoe import StandaloneAfmoe
    from gptqmodel_torch.checkpoint import _source_shapes

    config = {
        **release["config"], "model_type": "afmoe",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneAfmoe(config)
    actual, projections = _source_shapes(model)
    layers, dense = config["num_hidden_layers"], config["num_dense_layers"]
    # The fixture pins the released checkpoint spelling; the assembled module
    # exposes canonical runtime slots. Translate the release keys through the
    # same mapping the loader applies, then compare slots and shapes (#7833).
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    def runtime(key):
        return canonicalize_checkpoint_key(key)

    expected = {runtime(key) for key in _INVENTORY["global_keys"]}
    for layer in range(layers):
        mlp = _INVENTORY["dense_mlp_keys" if layer < dense else "moe_mlp_keys"]
        for key in (*_INVENTORY["common_layer_keys"], *mlp):
            for i in range(config["num_experts"]) if "#" in key else (0,):
                expected.add(runtime(f"model.layers.{layer}.{key.replace('#', str(i))}"))
    assert actual.keys() == expected and len(expected) == release["key_count"]
    assert len(projections) == 5 * layers + 3 * dense + (3 + 3 * config["num_experts"]) * (layers - dense)
    serialized = json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(serialized).hexdigest() == _RELEASE_SHAPES[release["repo"]]
