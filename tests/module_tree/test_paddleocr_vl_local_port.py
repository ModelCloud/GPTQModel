# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Module-plan and ownership checks for the PaddleOCR-VL local port."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.paddleocr_vl import PaddleOCRVLQModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.paddleocr_vl.configuration_paddleocr_vl import PaddleOCRVLConfig
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.utils.model import get_layers_with_prefixes


FIXTURES = Path(__file__).parents[1] / "fixtures" / "cleanroom" / "paddleocr_vl"
EXPECTED_BLOCKS = [
    ["input_layernorm:!"],
    ["self_attn.q", "self_attn.k", "self_attn.v"],
    ["self_attn.out"],
    ["post_attention_layernorm:!"],
    ["mlp.gate", "mlp.up"],
    ["mlp.down"],
]


def tiny_config(**overrides):
    payload = json.loads((FIXTURES / "config.json").read_text())
    payload.update(overrides)
    return PaddleOCRVLConfig(**payload)


def test_only_owned_alias_and_unqualified_fusion():
    assert {key for key, value in MODEL_MAP.items() if value is PaddleOCRVLQModel} == {"paddleocr_vl"}
    assert PaddleOCRVLQModel.fusable is None
    with pytest.raises(ValueError):
        require_fusable_config(PaddleOCRVLQModel, "paddleocr_vl")


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_real_decoder_plan_and_owner_coverage(method):
    config = tiny_config()
    with torch.device("meta"):
        model = PaddleOCRVLQModel.loader.from_config(config)
    _convert_model_with_defuser(PaddleOCRVLQModel, model, cleanup_original=False)
    quantize_config = QuantizeConfig(method=method, group_size=16)
    tree = PaddleOCRVLQModel._resolve_effective_module_tree(model, quantize_config)
    model.gptqmodel_effective_module_tree = tree
    assert PaddleOCRVLQModel._resolve_effective_module_tree(model, quantize_config) == tree

    wrapper = PaddleOCRVLQModel(model=model, quantized=False, quantize_config=quantize_config)
    plan = wrapper.module_plan()
    layers, prefixes = get_layers_with_prefixes(model, wrapper.extract_layers_node())
    assert len(layers) == 2
    assert prefixes == ["model.layers.0", "model.layers.1"]
    expected_owners = {
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    }
    for layer in layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert owners == expected_owners
        for owner in owners:
            spec = plan.find(owner)
            assert spec is not None, owner
            assert spec.quantize is ("norm" not in owner), owner
            assert layer.get_submodule(owner) is not None
        for name in (
            "self_attn.q_extra",
            "self_attn.extra_q",
            "mlp.gate_extra",
            "mlp.down_extra",
        ):
            assert plan.find(name) is None

    assert wrapper.build_layer_modules(wrapper.effective_module_tree, include_capture_only=True) == EXPECTED_BLOCKS
    assert wrapper.lm_head == "lm_head"
    assert wrapper.pre_lm_head_norm_module == "model.norm"
    assert wrapper.calibration_vision_module == "visual"
    assert set(wrapper.get_base_modules(model)) >= {
        "model.token_embedding",
        "model.norm",
        "visual",
        "modality_projector",
        "lm_head",
    }
    assert wrapper.awq_groups_from_tree_order is False
    assert wrapper.awq_fold_declarations(layers[0]) == []


def test_released_inventory_owners_on_meta():
    import hashlib

    from gptqmodel.models.ports.paddleocr_vl.checkpoint import released_checkpoint_key
    from gptqmodel.models.ports.paddleocr_vl.modeling_paddleocr_vl import PaddleOCRVLForConditionalGeneration

    with torch.device("meta"):
        model = PaddleOCRVLForConditionalGeneration(PaddleOCRVLConfig())
    state = model.state_dict()
    released = {
        released_checkpoint_key(name): list(tensor.shape)
        for name, tensor in state.items()
    }
    digest = hashlib.sha256(
        json.dumps(released, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert len(released) == 620
    assert digest == "78794bff6dc590f03a3d3044ce740449e1eccf40a783df136a23157422788953"

    wrapper = PaddleOCRVLQModel(model=model, quantized=False, quantize_config=QuantizeConfig())
    plan = wrapper.module_plan()
    for name in state:
        if name.startswith("model.layers."):
            owner = ".".join(name.split(".")[3:-1])
            assert plan.find(owner) is not None, name
        else:
            assert name.startswith(
                (
                    "model.token_embedding.",
                    "model.norm.",
                    "visual.",
                    "modality_projector.",
                    "lm_head.",
                )
            ), name
