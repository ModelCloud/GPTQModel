# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SDAR local definition: real layer ownership, registered plan and quantization policy."""

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.sdar import SDARQModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.sdar import SDARConfig, SDARForCausalLM


LINEARS = {
    "self_attn.q",
    "self_attn.k",
    "self_attn.v",
    "self_attn.out",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
}
NORMS = {
    "input_layernorm",
    "post_attention_layernorm",
    "self_attn.q_norm",
    "self_attn.k_norm",
}
ROLES = {"q": "q", "k": "k", "v": "v", "out": "o", "gate": "gate", "up": "up", "down": "down"}


def tiny_config():
    return SDARConfig(
        vocab_size=47,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=16,
        pad_token_id=None,
    )


def test_sdar_registered_plan_and_real_layer_ownership():
    config = tiny_config()
    with torch.device("meta"):
        model = SDARForCausalLM(config)
    _convert_model_with_defuser(SDARQModel, model, cleanup_original=False)
    wrapper = SDARQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    assert isinstance(plan, ModulePlan)
    quantizable = {path for block in wrapper.simple_layer_modules(config, None) for path in block}
    assert quantizable == LINEARS

    expected_layer_keys = {path + ".weight" for path in LINEARS | NORMS}
    for layer in model.model.layers:
        assert set(layer.state_dict()) == expected_layer_keys
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert spec.quantize == (owner in LINEARS)
            if owner in NORMS:
                assert "!" in spec.flags
            if owner in LINEARS:
                role = ROLES[owner.rsplit(".", 1)[-1]]
                assert role in spec.flags
    for path in ("self_attn.q_norm.fake", "self_attn.q_extra", "fake.self_attn.k", "mlp.gate.extra"):
        assert plan.find(path) is None
    assert set(SDARQModel.get_norm_modules()) == NORMS
    assert SDARQModel.pre_lm_head_norm_module == "model.final_layernorm"
    assert SDARQModel.build_layer_modules(SDARQModel.module_tree, include_capture_only=True) == [
        ["input_layernorm:!"],
        ["self_attn.q_norm:!", "self_attn.k_norm:!", "self_attn.q", "self_attn.k", "self_attn.v"],
        ["self_attn.out"],
        ["post_attention_layernorm:!"],
        ["mlp.gate", "mlp.up"],
        ["mlp.down"],
    ]
    assert set(model.state_dict()) == {
        *(f"model.layers.{index}.{key}" for index in range(2) for key in expected_layer_keys),
        "model.token_embedding.weight",
        "model.final_layernorm.weight",
        "lm_head.weight",
    }
    assert MODEL_MAP["sdar"] is SDARQModel
    assert SDARQModel.fusable is None
    with pytest.raises(ValueError):
        require_fusable_config(SDARQModel, "sdar")
    for layer in model.model.layers:
        assert SDARQModel.awq_fold_declarations(wrapper, layer) == []


def test_sdar_calibration_visibility_is_block_lower_triangular():
    mask = torch.ones(1, 16, dtype=torch.long)
    visibility = SDARQModel._block_visibility(mask, block_size=8)
    assert visibility.shape == (1, 1, 16, 16) and visibility.dtype == torch.bool
    positions = torch.arange(16)
    expected = (positions // 8)[:, None] >= (positions // 8)[None, :]
    assert torch.equal(visibility[0, 0], expected)

    padded = torch.tensor([[1] * 8 + [0] * 8])
    visibility = SDARQModel._block_visibility(padded, block_size=8)
    assert not visibility[0, 0, :, 8:].any()
    assert visibility[0, 0, :8, :8].all()
    assert visibility[0, 0, 8:, :8].all()
    assert not visibility[0, 0, 8:, 8:].any()
