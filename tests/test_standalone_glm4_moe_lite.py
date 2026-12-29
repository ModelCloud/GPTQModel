# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from tests.test_standalone_llama import compare_decoding, convert_sharded
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("glm4_moe_lite")
    reverse = request.param == "convert_gptq_v2"
    cfg = Glm4MoeLiteConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, q_lora_rank=32, kv_lora_rank=32, qk_rope_head_dim=8,
        qk_nope_head_dim=16, v_head_dim=16, moe_intermediate_size=32, n_routed_experts=4,
        n_shared_experts=1, n_group=2, topk_group=1, num_experts_per_tok=2, attention_bias=reverse,
        mlp_layer_types=["sparse", "dense"] if reverse else None, rope_interleave=not reverse,
        rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"},
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(7612)
    model = Glm4MoeLiteForCausalLM(cfg).half()
    idx = 0 if reverse else 1
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if name.endswith(".bias") or "norm" in name:
                weight.add_(torch.randn_like(weight) * 0.1)
        gate = model.model.layers[idx].mlp.gate.float()
        gate.e_score_correction_bias.copy_(torch.tensor([0.1, -0.17, 0.31, -0.23]))
    source = root / "source"
    model.save_pretrained(source, max_shard_size="32KB")
    file = source / "config.json"
    settings = json.loads(file.read_text())
    settings["num_nextn_predict_layers"] = 1
    if not reverse:
        settings.pop("mlp_layer_types")
    file.write_text(json.dumps(settings))
    file = source / "model.safetensors.index.json"
    index = json.loads(file.read_text())
    name = "model.layers.2.eh_proj.weight"
    save_file({name: torch.ones(64, 128)}, source / "mtp.safetensors")
    index["weight_map"][name] = "mtp.safetensors"
    file.write_text(json.dumps(index))
    write_tokenizer(source)
    return convert_sharded(source, root / "packed", request.param), idx


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_glm4_moe_lite_decode(packed, device, tmp_path):
    path, _ = packed
    compare_decoding(path, tmp_path, device)


def test_glm4_moe_lite_latent_cache_and_router(packed):
    from gptqmodel_torch import load_checkpoint

    path, idx = packed
    model = load_checkpoint(path, dtype=torch.float16)
    gate = model.model.layers[idx].mlp.router
    assert gate.weight.dtype == gate.e_score_correction_bias.dtype == torch.float32
    cache = model(torch.tensor([[1, 7, 18]]), use_cache=True).cache
    latent, position_key = cache.layers[0]
    assert latent.shape == (1, 1, 3, 32)
    assert position_key.shape == (1, 1, 3, 8)
