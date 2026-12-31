# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify JetMoE's released bank layouts and both token routing paths."""

import hashlib
import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _CALIBRATION_IDS, _worker
from tests.test_standalone_mixtral import check_packed_moe
from tests.test_standalone_moe_calibration import _capture_inputs, _column_groups


@pytest.fixture(scope="module")
def jetmoe_source(tmp_path_factory):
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
            layer.self_attn.experts.bias.copy_(torch.linspace(0.03, -0.01, native.hidden_size))
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_tokenizer(source)
    return source


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"],
                ids=["awq", "gptq-v2", "calibrated-gptq-v2"])
def packed_jetmoe(request, jetmoe_source):
    packed = jetmoe_source.parent / request.param
    _worker(request.param, jetmoe_source, "cpu", packed)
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
        for router in (layer.self_attn.experts.router, layer.mlp.router):
            router.layer.weight.zero_()
            ids, scores = router(torch.ones(2, 64, device=device, dtype=torch.float16))
            assert ids.tolist() == [[0, 1], [0, 1]]
            torch.testing.assert_close(scores, torch.full_like(scores, 0.5), rtol=0, atol=0)


@torch.inference_mode()
def test_jetmoe_calibrates_routed_attention_and_mlp_rows(jetmoe_source, tmp_path):
    from safetensors.torch import save_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from gptqmodel_torch.gptq import GPTQLinear

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_bytes((jetmoe_source / "config.json").read_bytes())
    weights = dict(checkpoint_tensors(jetmoe_source))
    for name, weight in weights.items():
        if name.endswith("router.layer.weight"):
            # Expert three always ties with the first two and receives no rows.
            weight[:2].zero_()
            weight[3].zero_()
    save_file(weights, source / "model.safetensors")
    packed, rtn = tmp_path / "calibrated", tmp_path / "rtn"
    _worker("calibrate_gptq_v2", source, "cpu", packed)
    _worker("convert_gptq_v2", source, "cpu", rtn)
    model = load_checkpoint(packed, dtype=torch.float16)
    owners = {name: module for name, module in model.named_modules() if isinstance(module, GPTQLinear)}
    rows = _capture_inputs(model, owners, _CALIBRATION_IDS)
    fallback = dict(checkpoint_tensors(rtn))
    observed = set()
    for name, module in owners.items():
        if name.endswith("kv_proj"):
            assert sum(x.size(-2) for x in rows[name]) == sum(map(len, _CALIBRATION_IDS))
        if ".3.linear" in name:
            assert not rows[name]
        if rows[name]:
            assert torch.equal(module.g_idx, _column_groups(rows[name], group_size=32)), name
            if not torch.equal(module.qweight, fallback[f"{name}.qweight"]):
                observed.add(".".join(name.split(".")[3:-2]) if name.endswith(".linear") else "kv_proj")
        else:
            for field, tensor in module.state_dict().items():
                assert torch.equal(tensor, fallback[f"{name}.{field}"]), (name, field)
    assert observed == {
        "kv_proj", "self_attn.experts.input_linear", "self_attn.experts.output_linear",
        "mlp.input_linear", "mlp.output_linear",
    }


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
            assert shape == shapes["model.token_embedding.weight"]
            continue
        if key.endswith(".linear.weight"):
            bank, expert = key.removesuffix(".linear.weight").rsplit(".", 1)
            assert all(shapes[f"{bank}.{i}.linear.weight"] == shape for i in range(8))
            released[bank + ".weight"] = (8, *shape)
        else:
            released[key] = shape
    assert len(released) == 266
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "cc14e4d12c0d118029c63ed1c5cd438d095cb79485ed96e073abd8e681e58caf"


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_jetmoe_router_agrees_across_runtimes_on_equal_logits(device):
    from gptqmodel.models.ports.jetmoe import JetMoeConfig, JetMoeRouter
    from gptqmodel_torch.dimensions import model_dimensions
    from gptqmodel_torch.jetmoe import _Router

    options = {"hidden_size": 32, "num_local_experts": 4, "num_experts_per_tok": 2}
    standalone = _Router(model_dimensions(options)).to(device=device, dtype=torch.bfloat16)
    integrated = JetMoeRouter(JetMoeConfig(**options)).to(device=device, dtype=torch.bfloat16)
    standalone.layer.weight.zero_()
    integrated.layer.weight.zero_()
    tokens = torch.ones(2, options["hidden_size"], device=device, dtype=torch.bfloat16)
    logits, indices, scores = integrated(tokens)
    expected_indices, expected_scores = standalone(tokens)
    assert logits.tolist() == [[0.0] * 4] * 2
    assert indices.tolist() == expected_indices.tolist() == [[0, 1]] * 2
    torch.testing.assert_close(scores, expected_scores, rtol=0, atol=0)
