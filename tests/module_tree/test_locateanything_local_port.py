# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real decoder owners and the pinned 770-tensor released checkpoint inventory."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from test_locateanything_cleanroom_fixtures import tiny_config
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from gptqmodel import OffloadConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.locateanything import LocateAnythingQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.locateanything.configuration_locateanything import LocateAnythingConfig
from gptqmodel.models.ports.locateanything.modeling_locateanything import LocateAnythingForConditionalGeneration
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import get_layers_with_prefixes


FIXTURES = Path(__file__).parents[1] / "fixtures/ports/locateanything"
# Re-derived after the canonical decoder/vision rename; the previous digest
# maps onto this one key-for-key with identical shapes.
RELEASED_INVENTORY_SHA256 = "81790a3b17b57c28c9ab43f6c077ba656b78db9848f3215b7a8df35a4fd2728d"

EXPECTED_PLAN = {
    "layers": ["language_model.model.layers"],
    "blocks": [["input_layernorm:!"], ["self_attn.q", "self_attn.k", "self_attn.v"],
               ["self_attn.out"], ["post_attn_layernorm:!"], ["mlp.gate", "mlp.up"],
               ["mlp.down"]],
}


def test_no_exact_native_mapping_and_all_registry_aliases():
    assert "locateanything" not in CONFIG_MAPPING
    assert {key for key, value in MODEL_MAP.items() if value is LocateAnythingQModel} == {"locateanything"}
    assert LocateAnythingQModel.fusable is None


@pytest.mark.parametrize("architecture", ["Qwen2ForCausalLM", "Qwen3ForCausalLM"])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_real_plan_covers_every_decoder_weight_and_concrete_consumer(architecture, kv_heads, method):
    with torch.device("meta"):
        model = LocateAnythingQModel.loader.build(tiny_config(architecture=architecture, kv_heads=kv_heads))
    _convert_model_with_defuser(LocateAnythingQModel, model, cleanup_original=False)
    config = QuantizeConfig(method=method, group_size=16)
    tree = LocateAnythingQModel._resolve_effective_module_tree(model, config)
    model.gptqmodel_effective_module_tree = tree
    assert LocateAnythingQModel._resolve_effective_module_tree(model, config) == tree
    wrapper = LocateAnythingQModel(model=model, quantized=False, quantize_config=config)
    plan = wrapper.module_plan()
    layers, prefixes = get_layers_with_prefixes(model, wrapper.extract_layers_node())
    assert len(layers) == 2 and prefixes == [f"language_model.model.layers.{i}" for i in range(2)]
    expected = {"input_layernorm", "post_attn_layernorm", "self_attn.q", "self_attn.k",
                "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
    if "3" in architecture:
        expected |= {"self_attn.q_norm", "self_attn.k_norm"}
    for layer in layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert owners == expected
        for owner in owners:
            spec = plan.find(owner)
            assert spec is not None, owner
            assert spec.quantize is ("norm" not in owner), owner
            assert layer.get_submodule(owner) is not None
        for name in ("self_attn.q_extra", "self_attn.extra_q", "mlp.gate_extra"):
            assert plan.find(name) is None
    assert wrapper.lm_head == "language_model.lm_head"
    assert {"vision_model", "mlp1"} <= set(wrapper.get_base_modules(model))
    if "2" in architecture:
        assert wrapper.build_layer_modules(wrapper.effective_module_tree, include_capture_only=True) == EXPECTED_PLAN["blocks"]


def test_full_released_checkpoint_keys_shapes_and_alias_ownership_on_meta():
    config = LocateAnythingConfig(**json.loads((FIXTURES / "checkpoint_config.json").read_text()))
    with torch.device("meta"):
        model = LocateAnythingForConditionalGeneration(config)
    actual = model.state_dict()
    # sha256 of the released safetensors index ("name:shape" lines, sorted; 770 BF16 tensors).
    inventory = "\n".join(f"{name}:{','.join(map(str, actual[name].shape))}" for name in sorted(actual))
    assert len(actual) == 770
    assert hashlib.sha256(inventory.encode()).hexdigest() == RELEASED_INVENTORY_SHA256
    assert tuple(actual["language_model.model.token_embedding.weight"].shape) == (152681, 2048)
    assert model.language_model.lm_head.weight is model.language_model.model.token_embedding.weight
    wrapper = LocateAnythingQModel(model=model, quantized=False, quantize_config=QuantizeConfig())
    plan = wrapper.module_plan()
    for name in actual:
        if name.startswith("language_model.model.layers."):
            owner = '.'.join(name.split('.')[4:-1])
            assert plan.find(owner) is not None, name
        else:
            assert name.startswith(("vision_model.", "mlp1.", "language_model.model.token_embedding.",
                                    "language_model.model.norm.", "language_model.lm_head.")), name


def test_capture_stages_the_decoder_modules_executed_before_layer_zero(monkeypatch):
    """The capture forward computes RoPE before layer 0, so its buffers must be staged.

    ``run_input_capture`` calls ``language_model`` directly; that path builds
    the rotary embedding and the final norm from the live module tree before
    the first decoder layer's pre-hook can stop the forward.  A meta/disk
    checkpoint therefore has to materialize both modules for the capture
    window, not only ``embed_tokens``.
    """

    from gptqmodel.models import base as base_module
    from gptqmodel.models._const import CPU
    from gptqmodel.models.base import BaseQModel
    from gptqmodel.utils.model import get_module_name

    with torch.device("meta"):
        model = LocateAnythingQModel.loader.build(tiny_config())
    wrapper = LocateAnythingQModel(
        model=model,
        quantized=False,
        quantize_config=QuantizeConfig(placement=PlacementConfig(device=None), offload=OffloadConfig(enabled=False)),
    )
    started, released = [], []

    def materialize(self, target_submodule, device, module_path=None, **kwargs):
        started.append(get_module_name(model, target_submodule, allow_root=False))
        return target_submodule

    def move(module, device):
        released.append(get_module_name(model, module, allow_root=False))
        assert device == CPU
        return module

    monkeypatch.setattr(BaseQModel, "shell_module_materialize", materialize)
    monkeypatch.setattr(base_module, "move_to", move)

    wrapper.pre_quantize_generate_hook_start()
    wrapper.pre_quantize_generate_hook_end()

    expected = [
        "language_model.model.token_embedding",
        "language_model.model.norm",
        "language_model.model.rotary_emb",
        "vision_model",
        "mlp1",
    ]
    assert started == expected
    assert released == expected
