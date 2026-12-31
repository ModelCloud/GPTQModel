# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real ownership, module-plan and AWQ policy checks for Mistral Large 4."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.mistral_large4 import MistralLarge4QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.mistral_large4 import (
    MistralLarge4Config,
    MistralLarge4ForConditionalGeneration,
)
from gptqmodel.quantization.config import METHOD, QuantizeConfig


QC = SimpleNamespace(dynamic=None, method="gptq")
FIXTURE = (
    Path(__file__).parents[1]
    / "fixtures"
    / "cleanroom"
    / "mistral_large4"
)


def _config() -> MistralLarge4Config:
    return MistralLarge4Config.from_dict(
        json.loads((FIXTURE / "config.json").read_text())
    )


def _model_and_layers():
    config = _config()
    with torch.device("meta"):
        model = MistralLarge4ForConditionalGeneration(config)
    _convert_model_with_defuser(MistralLarge4QModel, model, cleanup_original=False)
    layers = list(model.model.language_model.layers)
    return config, model, layers


def test_registry_and_registered_blocks_match_fixture():
    assert MODEL_MAP["mistral_large4"] is MistralLarge4QModel
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/registered_module_plans.json").read_text()
    )
    assert fixture["models"]["mistral_large4"] == MistralLarge4QModel.__name__
    expected = fixture["cases"]["MistralLarge4QModel/gptq"]
    with MistralLarge4QModel._module_tree_context(MistralLarge4QModel.module_tree):
        assert MistralLarge4QModel.extract_layers_node() == expected["layers"]
    assert (
        MistralLarge4QModel.build_layer_modules(
            MistralLarge4QModel.module_tree, include_capture_only=True
        )
        == expected["blocks"]
    )


def test_every_decoder_weight_has_a_declared_owner(monkeypatch):
    config, model, layers = _model_and_layers()
    vision_query = model.model.vision_tower.layers[0].self_attn.q
    assert vision_query.node_name == "q"
    assert vision_query.node_path == ".vision.layer.0.self_attn.q"
    assert layers[0].self_attn.q.node_path == ".text.layer.0.self_attn.q"
    monkeypatch.setattr(MistralLarge4QModel, "require_load_processor", False)
    wrapper = MistralLarge4QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    assert isinstance(plan, ModulePlan)
    quantized = {
        name
        for block in wrapper.simple_layer_modules(config, QC)
        for name in block
    }
    assert {
        "self_attn.q",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
        "mlp.shared_experts.gate",
        "mlp.shared_experts.up",
        "mlp.shared_experts.down",
        *{
            f"mlp.experts.{expert}.{projection}"
            for expert in range(4)
            for projection in ("gate", "up", "down")
        },
    } <= quantized
    assert not any(
        part in name
        for name in quantized
        for part in (
            "kv_a_proj_with_mqa",
            "kv_a_layernorm",
            "kv_b_proj",
            "softmax_scaling",
            "indexer.",
            "router",
            "vision_tower",
            "multi_modal_projector",
            "token_embedding",
            "lm_head",
        )
    )
    for layer in layers:
        for name, _ in layer.named_parameters():
            owner = name.rsplit(".", 1)[0] if "." in name else name
            spec = plan.find(owner)
            assert spec is not None, (name, owner)
            if spec.quantize:
                assert owner in quantized or spec.template in quantized, owner
            else:
                assert set(spec.flags) & {"!", "?"}, (owner, spec.flags)
    assert plan.find("self_attn.q") is not None
    assert plan.find("self_attn.out") is not None
    assert plan.find("self_attn.q.undeclared") is None
    assert plan.find("mlp.experts.0.gate") is not None
    assert plan.find("mlp.experts.0.undeclared") is None
    assert all(wrapper.awq_fold_declarations(layer) == [] for layer in layers)
    assert wrapper.fusable is None


def test_awq_is_rejected_and_fusion_is_unqualified():
    config = QuantizeConfig(method=METHOD.AWQ, offload=OffloadConfig(enabled=False))
    with pytest.raises(NotImplementedError):
        MistralLarge4QModel._load_source(
            src="unused",
            quantize_config=config,
        )
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/fusable_models.json").read_text()
    )
    row = fixture["models"]["mistral_large4"]
    assert row["definition"] == "MistralLarge4QModel"
    assert "fusion" in row["reason"].lower()
    with pytest.raises(ValueError):
        from gptqmodel.models.fusable import require_fusable_config

        require_fusable_config(MistralLarge4QModel, "mistral_large4")
