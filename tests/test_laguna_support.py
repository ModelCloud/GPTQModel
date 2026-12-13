# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models import auto
from gptqmodel.models.definitions.laguna import LagunaQModel
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING


def test_laguna_model_type_selects_definition(tmp_path):
    CONFIG_MAPPING["laguna"]().save_pretrained(tmp_path)

    assert auto.check_and_get_model_definition(str(tmp_path)) is LagunaQModel


def test_laguna_module_tree_expands_dense_attention_and_sparse_moe_paths():
    layer_modules = LagunaQModel.simple_layer_modules(
        model_config=SimpleNamespace(num_experts=3),
        quantize_config=SimpleNamespace(dynamic=None),
    )
    flat_modules = {name for block in layer_modules for name in block}

    assert LagunaQModel.layer_modules_strict is False
    assert "self_attn.q_proj" in flat_modules
    assert "self_attn.k_proj" in flat_modules
    assert "self_attn.v_proj" in flat_modules
    # g_proj has a kernel-incompatible width and is excluded from
    # quantization by design (#2983).
    assert "self_attn.g_proj" not in flat_modules
    assert "self_attn.o_proj" in flat_modules
    assert "mlp.gate_proj" in flat_modules
    assert "mlp.up_proj" in flat_modules
    assert "mlp.down_proj" in flat_modules
    assert "mlp.shared_experts.gate_proj" in flat_modules
    assert "mlp.shared_experts.up_proj" in flat_modules
    assert "mlp.shared_experts.down_proj" in flat_modules
    assert "mlp.shared_expert.gate_proj" in flat_modules
    assert "mlp.shared_expert.up_proj" in flat_modules
    assert "mlp.shared_expert.down_proj" in flat_modules
    assert "mlp.experts.0.gate_proj" in flat_modules
    assert "mlp.experts.1.up_proj" in flat_modules
    assert "mlp.experts.2.down_proj" in flat_modules
    assert "mlp.gate" not in flat_modules


def test_laguna_consumes_defuser_for_fused_expert_conversion():
    modeling_laguna = pytest.importorskip("transformers.models.laguna.modeling_laguna")

    from gptqmodel_torch.defusing.model_registry import MODEL_CONFIG

    assert "laguna" in MODEL_CONFIG

    config = modeling_laguna.LagunaConfig(
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_attention_heads_per_layer=[2, 4],
        num_key_value_heads=1,
        head_dim=8,
        gating="per-head",
        vocab_size=32,
        num_experts=3,
        num_experts_per_tok=2,
        moe_intermediate_size=4,
        shared_expert_intermediate_size=4,
        mlp_layer_types=["dense", "sparse"],
        layer_types=["full_attention", "full_attention"],
    )
    model = modeling_laguna.LagunaForCausalLM(config)
    assert model.model.layers[1].self_attn.g_proj.out_features == 4
    experts = model.model.layers[1].mlp.experts
    assert hasattr(experts, "gate_up_proj")

    from gptqmodel_torch.defusing import convert_model

    assert convert_model(model, cleanup_original=False) is True
    experts = model.model.layers[1].mlp.experts
    assert not hasattr(experts, "gate_up_proj")
    assert hasattr(experts, "0")
    assert hasattr(experts[0], "gate_proj")
    assert hasattr(experts[0], "up_proj")
    assert hasattr(experts[0], "down_proj")



def test_mellum_shared_decoder_applies_its_checkpoint_norm():
    from gptqmodel.models.ports.mellum import MellumConfig, MellumModel

    config = MellumConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=4, num_experts_per_tok=2,
        layer_types=["full_attention", "sliding_attention"], mlp_layer_types=["dense", "sparse"],
    )
    model = MellumModel(config).eval()
    gain = torch.linspace(0.5, 1.5, config.hidden_size)
    last_layer = []
    hook = model.layers[-1].register_forward_hook(lambda _, args, output: last_layer.append(output))
    try:
        with torch.inference_mode():
            model.norm.weight.copy_(gain)
            actual = model(torch.tensor([[2, 4, 7, 13]]), use_cache=False).last_hidden_state
    finally:
        hook.remove()

    assert len(last_layer) == 1
    hidden = last_layer[0]
    expected = hidden * (hidden.square().mean(-1, keepdim=True) + config.rms_norm_eps).rsqrt() * gain
    torch.testing.assert_close(actual, expected)
