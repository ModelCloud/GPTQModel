# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"])
def packed(request, tmp_path_factory):
    from transformers import FlintConfig, FlintForCausalLM

    root = tmp_path_factory.mktemp("flint")
    config = FlintConfig(
        vocab_size=96, hidden_size=64, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=5,
        layer_types=["full_attention", "sliding_attention", "full_attention"],
        mlp_only_layers=[0], num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, eos_token_id=None,
    )
    torch.manual_seed(601)
    model = FlintForCausalLM(config).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.sinks.copy_(torch.tensor([-0.5, 0.1, 0.8, 1.1]))
    source = root / "dense"
    model.save_pretrained(source, max_shard_size="48KB", save_original_format=True)
    write_tokenizer(source)
    names = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    assert "model.layers.0.self_attn.softmax_offset" in names
    assert "model.layers.1.mlp.experts.0.gate_proj.weight" in names
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_flint_cached_and_paged_decode(packed, tmp_path, device):
    compare_decoding(packed, tmp_path, device, atol=3e-3, rtol=4e-3)

    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device=device, dtype=torch.float16)
    assert model.layer_windows == (None, 5, None)
    assert [layer.self_attn.use_rope for layer in model.model.layers] == [False, True, False]
    assert all(layer.self_attn.sinks.dtype == torch.float32 for layer in model.model.layers)
    assert model.model.layers[1].mlp.router.weight.dtype == torch.float32


def test_published_flint_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.flint import StandaloneFlint

    config = {"model_type": "flint", "quantization_config": {
        "quant_method": "awq", "bits": 4, "group_size": 128,
    }}
    with torch.device("meta"):
        model = StandaloneFlint(config)
        shapes, projections = _source_shapes(model)
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "315914b789066c78f8acbf3ee1cc7aa8d1eae8278fde765a88d1fddc86ab91f4"
    assert (len(shapes), len(projections), model.layer_windows.count(513)) == (36734, 36439, 35)


def test_standalone_flint_uses_float32_gain_norms():
    from gptqmodel_torch.flint import StandaloneFlint
    from gptqmodel_torch.llama_layers import Float32GainRMSNorm

    config = {"model_type": "flint", "quantization_config": {
        "quant_method": "awq", "bits": 4, "group_size": 128,
    }}
    with torch.device("meta"):
        model = StandaloneFlint(config)
    assert isinstance(model.model.norm, Float32GainRMSNorm)
    for layer in model.model.layers:
        assert isinstance(layer.input_layernorm, Float32GainRMSNorm)
        assert isinstance(layer.post_attn_layernorm, Float32GainRMSNorm)
        assert isinstance(layer.self_attn.q_norm, Float32GainRMSNorm)
        assert isinstance(layer.self_attn.k_norm, Float32GainRMSNorm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_standalone_flint_router_and_attention_match_reference_under_autocast():
    from transformers import FlintConfig as ReferenceConfig
    from transformers.models.flint.modeling_flint import (
        FlintAttention as ReferenceAttention,
    )
    from transformers.models.flint.modeling_flint import (
        FlintTopKRouter as ReferenceRouter,
    )

    from gptqmodel_torch.deepseek_config import flint_config
    from gptqmodel_torch.flint import _FlintAttention, _FlintMoE

    local_config = flint_config({
        "model_type": "flint",
        "vocab": 64,
        "hidden_size": 16,
        "intermediate_size": 24,
        "layers_hidden": 1,
        "attention_heads": 4,
        "key_value_heads": 2,
        "head_dim": 4,
        "experts": 4,
        "experts_per_token": 2,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 0,
        "layer_types": ["full_attention"],
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "sliding_window": 513,
    })
    reference_config = ReferenceConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=0,
        layer_types=["full_attention"],
        attention_bias=False,
        rms_norm_eps=1e-6,
        sliding_window=513,
        attn_implementation="eager",
    )
    expected_attention = ReferenceAttention(reference_config, 0).eval().cuda()
    actual_attention = _FlintAttention(local_config, 0, 4, 2, 4, None).eval().cuda()
    expected_router = ReferenceRouter(reference_config).cuda()
    actual_moe = _FlintMoE(local_config, None).cuda()

    torch.manual_seed(0)
    with torch.no_grad():
        for name, parameter in expected_attention.named_parameters():
            parts = name.split(".")
            local_name = {
                "q_proj": "q",
                "k_proj": "k",
                "v_proj": "v",
                "o_proj": "out",
            }.get(parts[0], parts[0])
            local_parameter = actual_attention.get_parameter(
                ".".join([local_name, *parts[1:]]) if len(parts) > 1 else local_name
            )
            value = torch.randn(parameter.shape, device="cuda", dtype=parameter.dtype) * 0.3
            parameter.copy_(value)
            local_parameter.copy_(value)
        router_weight = torch.randn(expected_router.weight.shape, device="cuda") * 0.5
        expected_router.weight.data.copy_(router_weight)
        actual_moe.router.weight.data.copy_(router_weight)

    inputs = torch.randn(2, 7, 16, device="cuda")
    mask = torch.zeros(7, 7, device="cuda").masked_fill(
        torch.triu(torch.ones(7, 7, device="cuda", dtype=torch.bool), 1), float("-inf")
    ).view(1, 1, 7, 7)
    tokens = torch.randn(4, 16, device="cuda") * 2
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_output, _ = expected_attention(inputs, (None, None), mask)
        actual_output = actual_attention(inputs, None, mask, None)
        expected_logits, expected_weights, expected_indices = expected_router(tokens)
        actual_logits = actual_moe.router_logits(tokens)
        actual_weights, actual_indices = actual_moe.route(actual_logits)

    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
    assert actual_logits.dtype == torch.float32
    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert torch.equal(actual_indices, expected_indices)
