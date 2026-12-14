# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inspect actual Omni checkpoint tensor ownership, not similarly shaped stubs."""

import hashlib
import json
from types import SimpleNamespace

import pytest


pytest.importorskip("torchvision")
import torch
from awq_neutrality import assert_awq_folds_neutral
from torch import nn

from gptqmodel.models.definitions.lfm3_omni import LFM3OmniQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.lfm3_omni.configuration_lfm3_omni import Lfm3OmniConfig
from gptqmodel.models.ports.lfm3_omni.configuration_liquid_codec import LiquidCodecConfig
from gptqmodel.models.ports.lfm3_omni.modeling_lfm3_omni import Lfm3OmniForConditionalGeneration
from gptqmodel.models.ports.lfm3_omni.modeling_liquid_codec import LiquidCodecModel
from tests.port_assets import DATA
from tests.test_lfm3_omni_local_port import tiny_config, tiny_model


FIXTURES = DATA / "lfm3_omni"


EXPECTED_PLAN = {
    "layers": ["model.language_model.layers"],
    "blocks": [
        ["operator_norm:!"],
        ["post_operator_norm:!"],
        ["conv.in_proj"],
        ["conv.conv:!"],
        ["conv.out_proj"],
        ["self_attn.q", "self_attn.q_norm:!", "self_attn.k", "self_attn.k_norm:!",
         "self_attn.gate:!", "self_attn.v"],
        ["self_attn.out"],
        ["ffn_norm:!"],
        ["post_ffn_norm:!"],
        ["mlp.gate", "mlp.up"],
        ["mlp.down"],
    ],
}


def test_omni_exact_registry_contract():
    tree = LFM3OmniQModel._resolve_effective_module_tree(SimpleNamespace(), SimpleNamespace(method="gptq"))
    assert LFM3OmniQModel.extract_layers_node() == EXPECTED_PLAN["layers"]
    assert LFM3OmniQModel.build_layer_modules(tree, include_capture_only=True) == EXPECTED_PLAN["blocks"]


def wrapper_for(model):
    wrapper = LFM3OmniQModel.__new__(LFM3OmniQModel)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    return wrapper


@pytest.mark.parametrize("kv_heads,bias,sandwich", [(4, False, True), (2, True, False), (1, True, True)])
def test_real_decoder_weight_owners_quantization_and_plan_tags(kv_heads, bias, sandwich):
    with torch.device("meta"):
        model = Lfm3OmniForConditionalGeneration(tiny_config(kv_heads=kv_heads, bias=bias, sandwich=sandwich))
    _convert_model_with_defuser(LFM3OmniQModel, model, cleanup_original=False)
    wrapper = wrapper_for(model)
    plan = ModulePlan.from_tree(wrapper.module_tree)
    declared = {name for block in wrapper.simple_layer_modules(model.config, SimpleNamespace(dynamic=None)) for name in block}
    assert declared == {"conv.in_proj", "conv.out_proj", "self_attn.q", "self_attn.k",
                        "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
    quantized = 0
    for layer in model.model.language_model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in declared
                assert isinstance(layer.get_submodule(owner), nn.Linear)
                quantized += key.endswith("weight")
            else:
                assert set(spec.flags) & {"!", "?"}
    assert quantized == 19
    assert not plan.find("conv.conv").quantize
    assert not plan.find("self_attn.gate").quantize
    assert plan.find("conv.conv.undeclared") is None


@pytest.mark.parametrize("kv_heads,bias,sandwich", [(4, False, True), (2, True, False)])
def test_inherited_lfm3_awq_folds_preserve_every_layer_type(kv_heads, bias, sandwich):
    # Omni inherits the LFM3 norm search: ``ffn_norm`` is neutral on every
    # layer and a conv layer also folds ``operator_norm``. An attention
    # layer's ``operator_norm`` feeds the gated q/k/v block, whose
    # compensation would rewrite the non-quantized ``gate``, so it is
    # left to plain quantization there.
    model = tiny_model(kv_heads=kv_heads, bias=bias, sandwich=sandwich)
    _convert_model_with_defuser(LFM3OmniQModel, model, cleanup_original=False)
    language = model.model.language_model
    ids = torch.tensor([[1, 4, 5, 6, 7, 8, 9, 10]])

    def forward():
        return language(input_ids=ids).last_hidden_state

    for layer, layer_type in zip(language.layers, language.config.layer_types):
        checked = assert_awq_folds_neutral(LFM3OmniQModel, model, layer, forward)
        ffn_fold = ("ffn_norm", ["mlp.gate", "mlp.up"], [])
        if layer_type == "conv":
            operator_fold = ("operator_norm", ["conv.in_proj"], [])
            assert checked == [operator_fold, ffn_fold]
        else:
            assert checked == [ffn_fold]


def _layout_sha256(model):
    layout = {key: list(value.shape) for key, value in model.state_dict().items()}
    return len(layout), hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_exact_pinned_checkpoint_shapes_and_every_decoder_owner():
    config = Lfm3OmniConfig(**json.loads((FIXTURES / "checkpoint-config.json").read_text()))
    with torch.device("meta"):
        model = Lfm3OmniForConditionalGeneration(config)
    # Canonical sorted {key: shape} of the pinned safetensors headers (665 tensors) plus the tied lm_head alias.
    # Re-derived after the canonical attention/embedding rename; the previous
    # digest maps onto this one key-for-key with identical shapes.
    # Re-derived again for canonical `gate`/`up`/`down` MLP leaves. Exactly
    # 51 audio-encoder MLP leaves were remapped from `w1/w3/w2`; every other
    # key and shape, including all 615 remaining leaves, is unchanged.
    assert _layout_sha256(model) == (666, "d8b8dad0f6bfdd573d4db86841638e7598d4f2eb542b36b055f2a190fee8d0be")
    assert model.lm_head.weight is model.model.language_model.token_embedding.weight
    plan = ModulePlan.from_tree(LFM3OmniQModel.module_tree)
    wrapper = wrapper_for(model)
    declared = {name for block in wrapper.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in block}
    count = 0
    for key in model.state_dict():
        if not key.startswith("model.language_model.layers."):
            continue
        relative = key.split(".", 4)[-1]
        owner = relative.rsplit(".", 1)[0]
        spec = plan.find(owner)
        assert spec is not None, key
        assert owner in declared if spec.quantize else set(spec.flags) & {"!", "?"}
        count += 1
    assert count > 200


def test_exact_pinned_codec_shapes():
    config = LiquidCodecConfig(**json.loads((FIXTURES / "codec-config.json").read_text()))
    with torch.device("meta"):
        model = LiquidCodecModel(config)
    # Canonical sorted {key: shape} of the pinned codec safetensors header.
    # Re-derived after the canonical attention rename; the previous digest maps
    # onto this one key-for-key with identical shapes.
    # Re-derived again for canonical `gate`/`up`/`down` MLP leaves; the
    # previous digest maps onto this one with `w1/w3/w2` <-> `gate/up/down`.
    assert _layout_sha256(model) == (203, "abb008c6e86526c19da4af22c75ddea2501f8c41cbae16c007f6a4d48c8293f9")
    assert list(model.state_dict()["decoder.istft.window"].shape) == [1280]
