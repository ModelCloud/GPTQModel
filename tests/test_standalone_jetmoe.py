# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify JetMoE's released bank layouts and both token routing paths."""

import hashlib
import json

import pytest
import torch

from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"], ids=["awq", "gptq-v2"])
def packed_jetmoe(request, tmp_path_factory):
    from gptqmodel.models.ports.jetmoe import JetMoeConfig, JetMoeForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    config = {
        "model_type": "jetmoe", "architectures": ["JetMoEForCausalLM"],
        "n_embd": 64, "ffn_hidden_size": 128, "n_head": 2, "kv_channels": 16,
        "n_layer": 2, "num_layers": 2, "moe_num_experts": 4, "moe_top_k": 2,
        "n_positions": 128, "vocab_size": 96, "rope_theta": 10000.0,
        "glu": True, "bias": True, "tie_word_embeddings": True,
        "auto_map": {"AutoConfig": "unknown.Config", "AutoModelForCausalLM": "unknown.Model"},
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
    }
    root = tmp_path_factory.mktemp("jetmoe")
    source = root / "source"
    torch.manual_seed(295)
    native = JetMoeConfig.from_dict(config)
    assert native.num_hidden_layers == 2 and native.num_attention_heads == 4
    model = JetMoeForCausalLM(native).half().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.bias.copy_(torch.linspace(-0.05, 0.02, native.hidden_size))
            layer.self_attention.experts.bias.copy_(torch.linspace(0.03, -0.01, native.hidden_size))
    model.save_pretrained(source, max_shard_size="32KB")
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_tokenizer(source)

    packed = root / "packed"
    _worker(request.param, source, "cpu", packed)
    return packed


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_jetmoe_packed_prefill_cache_and_dispatch(packed_jetmoe, tmp_path, device):
    from gptqmodel_torch import load_checkpoint

    check_packed_moe(packed_jetmoe, tmp_path, device, projection_count=2 * (4 * 4 + 1), attention="sdpa")
    model = load_checkpoint(packed_jetmoe, device=device, dtype=torch.float16)
    assert model.lm_head.weight is model.token_embedding.weight
    output = model(torch.tensor([[1, 3, 7, 9]], device=device), use_cache=True)
    for key, value in output.cache.layers.values():
        assert key.shape == value.shape == (1, 2, 4, 16)
    for layer in model.model.layers:
        for router in (layer.self_attention.experts.router, layer.mlp.router):
            router.layer.weight.zero_()
            ids, scores = router(torch.ones(2, 64, device=device, dtype=torch.float16))
            assert ids.tolist() == [[0, 1], [0, 1]]
            torch.testing.assert_close(scores, torch.full_like(scores, 0.5), rtol=0, atol=0)


@pytest.mark.parametrize("chat", [False, True], ids=["base", "chat"])
def test_released_jetmoe_graph(chat):
    from gptqmodel.models.ports.jetmoe import JetMoeConfig
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "jetmoe", "architectures": ["JetMoEForCausalLM"], "vocab_size": 32000,
        "ffn_hidden_size": 5632, "num_key_value_heads": 16, "kv_channels": 128, "num_layers": 24,
        "moe_num_experts": 8, "moe_top_k": 2, "rotary_percent": 1.0, "tie_word_embeddings": True,
    }
    if chat:
        config.update(n_embd=2048, n_layer=24, n_head=16)
    else:
        config.update(hidden_size=2048, num_hidden_layers=24, num_attention_heads=32)
    assert JetMoeConfig.from_dict(config).num_hidden_layers == 24
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128}
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert len(projections) == 24 * (4 * 8 + 1)
    released = {}
    for key, shape in shapes.items():
        if key == "lm_head.weight":
            assert shape == shapes["model.embed_tokens.weight"]
            continue
        if key.endswith(".linear.weight"):
            bank, expert = key.removesuffix(".linear.weight").rsplit(".", 1)
            assert all(shapes[f"{bank}.{i}.linear.weight"] == shape for i in range(8))
            released[bank + ".weight"] = (8, *shape)
        else:
            released[key] = shape
    assert len(released) == 266
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "92311ea42cc133c640009adf207aa954f1bb6b6c100536bcf52fca9320e5dee0"
