# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ling 2.6 packed Lightning recurrence and latent attention."""

import hashlib
import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_falcon_h1 import padding_probe
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module")
def packed_hybrid(tmp_path_factory):
    from gptqmodel.models.ports.bailing_moe.modeling_bailing import BailingForCausalLM
    from tests.test_bailing_moe_local_port import tiny_config
    from tests.test_llama_local_port import save_tokenizer

    config = tiny_config(
        "hybrid", vocab_size=96, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
        num_attention_heads=4, num_key_value_heads=4, head_dim=16, q_lora_rank=32, kv_lora_rank=32,
        qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16, max_position_embeddings=128,
        n_group=2, topk_group=1, num_experts_per_tok=2,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(5637)
        model = BailingForCausalLM(config).eval().half()
        model.model.layers[0].self_attn.g_norm.weight.uniform_(0.7, 1.3)
        model.model.layers[0].self_attn.query_layernorm.weight.uniform_(0.7, 1.3)
        model.model.layers[1].mlp.router.expert_bias.copy_(torch.linspace(-0.03, 0.02, 4))
    root = tmp_path_factory.mktemp("ling-26")
    source = root / "source"
    weights = model.state_dict()
    qkv_key = "model.layers.0.self_attn.fused_qkv.weight"
    weights[qkv_key] = weights[qkv_key].bfloat16()
    model.save(source, state_dict=weights, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")), save_original_format=False)
    save_tokenizer(source)
    config_path = source / "config.json"
    payload = json.loads(config_path.read_text())
    payload["auto_map"] = {"AutoModelForCausalLM": "fail.Unused"}
    config_path.write_text(json.dumps(payload))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python was executed')\n")
    return {mode: convert_sharded(source, root / mode, mode) for mode in ("convert", "convert_gptq_v2")}


@pytest.mark.parametrize("format_", ["convert", "convert_gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@torch.inference_mode()
def test_bailing_hybrid_packed_state_and_interleaved_decode(packed_hybrid, format_, device, tmp_path):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.dispatch import _BatchCache

    path = packed_hybrid[format_]
    check_packed_moe(path, tmp_path, device, 26)
    model = load_checkpoint(path, device=device)
    assert model.dtype == torch.float16
    assert model.model.layers[0].self_attn.fused_qkv.scales.dtype == torch.bfloat16
    assert [layer.lightning for layer in model.model.layers] == [True, False]
    prompt = [3, 11, 5, 9, 13]
    ids = torch.tensor([prompt], device=device)
    partial = model(ids[:, :2], use_cache=True)
    continued = model(ids[:, 2:], use_cache=True, cache=partial.cache)
    full = model(ids, use_cache=True)
    torch.testing.assert_close(full.logits[:, 2:], continued.logits, atol=1e-3, rtol=3e-3)
    assert continued.cache.get_recurrent_state(0).dtype == torch.float32
    assert [state.shape[-1] for state in continued.cache.layers[1]] == [32, 8]
    assert continued.cache.get_seq_length() == len(prompt)
    padded = padding_probe(model, device)["padded"]
    individual = [model(torch.tensor([row], device=device)).logits[0].float().cpu() for row in ([3, 11, 5], [3, 5, 6, 7, 8])]
    torch.testing.assert_close(padded, torch.cat(individual), atol=1e-3, rtol=3e-3)

    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=8)))
    dispatch.submit("first", prompt, max_new_tokens=3)

    def check_request(req):
        replay = model(torch.tensor([req.tokens[:req.position]], device=device), use_cache=True).cache
        paged = _BatchCache([req], 2, len(model.model.layers))
        for actual, ref in (
            (paged.get_recurrent_state(0), replay.get_recurrent_state(0)),
            (paged.layers[1].keys, replay.layers[1][0]),
            (paged.layers[1].values, replay.layers[1][1]),
        ):
            torch.testing.assert_close(actual, ref, atol=2e-3, rtol=4e-3)

    checked = set()
    for step in range(12):
        if step == 2:
            dispatch.submit("second", [7, 5, 3], max_new_tokens=2)
        dispatch.step()
        for name, req in dispatch._active.items():
            if not req.position:
                continue
            check_request(req)
            checked.add(name)
    assert checked == {"first", "second"}

    dispatch.submit("prefix-hit", [*prompt[:-1], 21], max_new_tokens=2)
    dispatch.step()
    reused = dispatch._active["prefix-hit"]
    assert reused.position == len(prompt)
    check_request(reused)


def test_bailing_hybrid_released_inventory():
    from gptqmodel_torch.bailing_hybrid import StandaloneBailingHybrid
    from gptqmodel_torch.checkpoint import _source_shapes

    config = {
        "model_type": "bailing_hybrid", "architectures": ["BailingMoeV2_5ForCausalLM"],
        "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 32,
        "vocab_size": 157184, "intermediate_size": 9216, "num_nextn_predict_layers": 1,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneBailingHybrid(config)
    actual, projections = _source_shapes(model)
    assert sum(layer.lightning for layer in model.model.layers) == 28
    assert model.auxiliary_tensor_prefixes == ("model.layers.32.",)
    assert len(actual) == 24229 and len(projections) == 24008
    # The pinned inventory predates the native MoE router rename.
    inventory = {key.replace(".mlp.router.", ".mlp.gate."): shape for key, shape in actual.items()}
    assert len(inventory) == len(actual)
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "876a04d1d9e6abd5b29de469e88bc2b924951f70ebf28bab06930cd964b33c94"
