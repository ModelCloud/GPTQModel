# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from native_parity_naming import assert_tensor_close, canonical_state_dict
from torch import nn
from transformers.core_model_loading import Chunk, WeightConverter, apply_converters

from gptqmodel.models.ports.native.auto.checkpoint import _canonical_converter_targets
from gptqmodel.models.ports.native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
from gptqmodel.models.ports.native.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration


@pytest.mark.parametrize("target", ["layers.0.self_attn.q_proj.weight", "self_attn.q_proj.weight", "q_proj.weight"])
def test_converter_destination_is_selected_inside_its_scope(target):
    source = target.replace("q_proj", "packed")
    converter = WeightConverter(source, target, operations=[Chunk(dim=0)])
    converter.base_model_prefix = "model"
    converter.scope_prefix = "audio"
    runtime = {
        "model.audio.layers.0.self_attn.q_proj.weight",
        "model.text.layers.0.self_attn.q.weight",
    }
    key = "model.audio.layers.0.self_attn.packed.weight"
    converted = list(_canonical_converter_targets([converter], runtime))
    assert apply_converters(key, converted)[0] == "model.audio.layers.0.self_attn.q_proj.weight"

    runtime = {
        "model.audio.layers.0.self_attn.q.weight",
        "model.text.layers.0.self_attn.q_proj.weight",
    }
    converted = list(_canonical_converter_targets([converter], runtime))
    assert apply_converters(key, converted)[0] == "model.audio.layers.0.self_attn.q.weight"


def test_composite_attention_backend_switch_preserves_untargeted_configs():
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "qwen3_omni_moe.json"
    thinker = json.loads(fixture.read_text())["config"]
    config = Qwen3OmniMoeConfig(thinker_config=thinker, enable_audio_output=False)
    model = Qwen3OmniMoeForConditionalGeneration(config)
    model.set_attn_implementation("eager")

    model.set_attn_implementation({"thinker_config": {"text_config": "sdpa"}})
    assert config._attn_implementation == "eager"
    assert model.thinker.config._attn_implementation == "eager"
    assert model.thinker.model.language_model.config._attn_implementation == "sdpa"
    assert model.thinker.model.visual.config._attn_implementation == "eager"

    snapshot = model.get_attn_implementation()
    model.set_attn_implementation("eager")
    assert model.thinker.model.language_model.config._attn_implementation == "eager"
    model.set_attn_implementation(snapshot)
    assert model.thinker.model.language_model.config._attn_implementation == "sdpa"

    with pytest.raises(ValueError, match="missing-backend"):
        model.set_attn_implementation({"": "sdpa", "thinker_config": {"text_config": "missing-backend"}})
    assert model.get_attn_implementation() == snapshot


def test_canonical_state_dict_rejects_colliding_roles():
    model = nn.Module()
    model.gate = nn.Linear(2, 2, bias=False)
    model.router = nn.Linear(2, 2, bias=False)
    with pytest.raises(AssertionError, match="gate.weight"):
        canonical_state_dict(model)


def test_parity_tolerance_rejects_small_bfloat16_output_corruption():
    with pytest.raises(AssertionError):
        assert_tensor_close(torch.tensor([0.01], dtype=torch.bfloat16), torch.zeros(1, dtype=torch.bfloat16))
