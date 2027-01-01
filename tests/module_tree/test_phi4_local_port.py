# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The actual legacy phi4mm tensor owners, not the similarly named native layout."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import assert_awq_folds_neutral
from torch import nn

from gptqmodel.models.definitions.phi4 import Phi4MMGPTQ
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.phi4.configuration_phi4 import Phi4MMConfig
from gptqmodel.models.ports.phi4.modeling_phi4 import Phi4MMForCausalLM
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping
from tests.test_phi4_local_port import _config, _model


PROJECTIONS = ("self_attn.fused_qkv", "self_attn.out", "mlp.gate_up_proj", "mlp.down")
NORMS = ("input_layernorm", "post_attn_layernorm")
ADAPTERS = tuple(f"{p}.lora_{ab}.{mode}" for p in PROJECTIONS for ab in ("A", "B") for mode in ("vision", "speech"))
EXPECTED_PLAN = {
    "prefix": "model.layers",
    "blocks": [
        ["input_layernorm:!"],
        ["self_attn.fused_qkv.base_layer"],
        ["self_attn.fused_qkv.lora_A.vision:!", "self_attn.fused_qkv.lora_A.speech:!"],
        ["self_attn.fused_qkv.lora_B.vision:!", "self_attn.fused_qkv.lora_B.speech:!"],
        ["self_attn.out.base_layer"],
        ["self_attn.out.lora_A.vision:!", "self_attn.out.lora_A.speech:!"],
        ["self_attn.out.lora_B.vision:!", "self_attn.out.lora_B.speech:!"],
        ["post_attn_layernorm:!"],
        ["mlp.gate_up_proj.base_layer"],
        ["mlp.gate_up_proj.lora_A.vision:!", "mlp.gate_up_proj.lora_A.speech:!"],
        ["mlp.gate_up_proj.lora_B.vision:!", "mlp.gate_up_proj.lora_B.speech:!"],
        ["mlp.down.base_layer"],
        ["mlp.down.lora_A.vision:!", "mlp.down.lora_A.speech:!"],
        ["mlp.down.lora_B.vision:!", "mlp.down.lora_B.speech:!"],
    ],
}


@pytest.mark.parametrize("kv", [1, 2, 4])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_real_legacy_decoder_plan_and_excluded_adapters(kv, device):
    config = _config(num_key_value_heads=kv)
    with torch.device(device):
        model = Phi4MMForCausalLM(config)
    _convert_model_with_defuser(Phi4MMGPTQ, model, cleanup_original=False)
    wrapper = Phi4MMGPTQ.__new__(Phi4MMGPTQ)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    plan = ModulePlan.from_tree(wrapper.module_tree)
    assert wrapper.build_layer_modules(wrapper.module_tree, include_capture_only=True) == EXPECTED_PLAN["blocks"]
    declared = {
        name for group in wrapper.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in group
    }
    assert declared == {p + ".base_layer" for p in PROJECTIONS}
    owners = {p + ".base_layer" for p in PROJECTIONS} | set(ADAPTERS) | set(NORMS)
    for layer in model.model.layers:
        assert set(layer.state_dict()) == {name + ".weight" for name in owners}
        for name in owners:
            spec = plan.find(name)
            assert spec is not None, name
            assert spec.quantize == (name in declared)
            if name not in declared:
                assert "!" in spec.flags
            assert plan.find(name + ".undeclared") is None
            if name in declared:
                assert isinstance(layer.get_submodule(name), nn.Linear)


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_awq_norm_folds_compensate_modality_loras(mode):
    # `_model` gives every lora_B a nonzero weight, so vision/speech modes
    # really add the adapter branch that reads the folded norm output.
    model = _model()
    _convert_model_with_defuser(Phi4MMGPTQ, model, cleanup_original=False)
    ids = torch.randint(3, 50, (1, 8), generator=torch.Generator().manual_seed(5))

    def forward():
        return model(input_ids=ids, input_mode=mode).logits

    for layer in model.model.layers:
        checked = assert_awq_folds_neutral(Phi4MMGPTQ, model, layer, forward)
        # Each norm folds into the base projection and both input-side adapters
        # of that projection; the previous projection's adapters are not
        # consumers. Fused qkv/gate_up outputs cannot feed out/down.
        assert checked == [
            ("input_layernorm", ["self_attn.fused_qkv.base_layer"],
             ["self_attn.fused_qkv.lora_A.vision", "self_attn.fused_qkv.lora_A.speech"]),
            ("post_attn_layernorm", ["mlp.gate_up_proj.base_layer"],
             ["mlp.gate_up_proj.lora_A.vision", "mlp.gate_up_proj.lora_A.speech"]),
        ]


# sha256 of the sorted (name, shape) inventory of all three microsoft/Phi-4-multimodal-instruct
# safetensors headers at the pinned revision. The tied lm_head alias is not serialized.
RELEASED_HEADER_SHA256 = "a614e91b7668889a00fc95ba7969b5dfc28fd8d87ee855ec8543e63d1680d4f1"


def _released_key(name):
    """Map a canonical runtime key to the released Phi-4-multimodal spelling."""
    name = name.replace("model.token_embedding.", "model.embed_tokens.")
    if name.startswith("model.layers."):
        return (
            name.replace(".self_attn.fused_qkv.", ".self_attn.qkv_proj.")
            .replace(".self_attn.out.", ".self_attn.o_proj.")
            .replace(".mlp.down.", ".mlp.down_proj.")
            .replace(".post_attn_layernorm.", ".post_attention_layernorm.")
        )
    if ".audio_embed." in name:
        for leaf in ("q", "k", "v", "out"):
            name = name.replace(f".self_attn.{leaf}.", f".self_attn.linear_{leaf}.")
        return name.replace(".relative_attn_bias_layer.", ".relative_attention_bias_layer.")
    for leaf in ("q", "k", "v", "out"):
        name = name.replace(f".self_attn.{leaf}.", f".self_attn.{leaf}_proj.")
    return (
        name.replace(".img_processor.final_layernorm.", ".img_processor.post_layernorm.")
        .replace(".head.self_attn.", ".head.attention.")
        .replace(".mlp.up.", ".mlp.fc1.")
        .replace(".mlp.down.", ".mlp.fc2.")
        .replace(".input_layernorm.", ".layer_norm1.")
        .replace(".post_attn_layernorm.", ".layer_norm2.")
    )


def test_complete_pinned_released_tensor_header_inventory():
    released = json.loads((Path(__file__).parents[1] / "fixtures/ports/phi4/released_config.json").read_text())
    config = Phi4MMConfig(**released["config"])
    # The released config serializes `_attn_implementation: flash_attention_2`;
    # the port falls back to SDPA instead of rejecting its own checkpoint.
    assert config.resolved_attn == "sdpa"
    with torch.device("meta"):
        model = Phi4MMForCausalLM(config)
    inventory = sorted(
        (_released_key(key), list(value.shape))
        for key, value in model.state_dict().items()
        if key != "lm_head.weight"
    )
    assert len(inventory) == 2047
    assert hashlib.sha256(json.dumps(inventory).encode()).hexdigest() == RELEASED_HEADER_SHA256
    runtime = model.state_dict()
    mapping = native_checkpoint_key_mapping(runtime, [key for key, _ in inventory], model.base_model_prefix)
    for name in runtime:
        if name != "lm_head.weight":
            released_name = _released_key(name)
            assert mapping.get(released_name, released_name) == name
    assert model.lm_head.weight is model.model.token_embedding.weight


def test_explicit_attention_implementation_still_wins_over_the_released_hint():
    released = json.loads((Path(__file__).parents[1] / "fixtures/ports/phi4/released_config.json").read_text())
    eager = Phi4MMConfig(**released["config"], attn_implementation="eager")
    assert eager.resolved_attn == "eager"
    requested = Phi4MMConfig(**released["config"], attn_implementation="flash_attention_2")
    assert requested.resolved_attn == "flash_attention_2"
    with pytest.raises(ValueError, match="does not support Flash Attention"):
        Phi4MMForCausalLM(requested)


def test_device_map_no_split_covers_wrapped_legacy_layers():
    # the placement planner matches no_split_modules by class name; the legacy wrappers replace native layers.
    model = Phi4MMForCausalLM(_config())
    classes = {type(module).__name__ for module in model.modules()}
    for name in ("Phi4MMDecoderLayer", "Phi4MMAudioLayer", "Phi4MultimodalVisionEncoderLayer"):
        assert name in classes and name in model.no_split_modules
    assert "Phi4MultimodalDecoderLayer" not in classes
