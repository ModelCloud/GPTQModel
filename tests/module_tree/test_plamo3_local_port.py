# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PLaMo 3 released inventory, module plan ownership, and AWQ policy."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel.models.definitions.plamo3 import Plamo3QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.plamo3.configuration_plamo3 import Plamo3Config
from gptqmodel.models.ports.plamo3.modeling_plamo3 import Plamo3ForCausalLM
from tests.test_plamo3_local_port import runtime_to_reference_name, tiny_config


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/ports/plamo3"
CHECKPOINT_SHAPES_SHA256 = "300b631394949635a040e895f0a628943f116d125022403b792da5e91197183c"


def test_released_checkpoint_keys_and_shapes_match_meta_model():
    config = Plamo3Config.from_pretrained(FIXTURES)
    with torch.device("meta"):
        model = Plamo3ForCausalLM(config)
    actual = {runtime_to_reference_name(name): list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(actual) == 163
    assert actual["lm_head.weight"] == [107520, 1536]
    assert actual["model.embed_tokens.weight"] == [107520, 1536]
    assert actual["model.norm.weight"] == [1536]
    assert actual["model.layers.layers.0.mixer.qkv_proj.weight"] == [2304, 1536]
    assert actual["model.layers.layers.0.mixer.o_proj.weight"] == [1536, 2048]
    assert actual["model.layers.layers.0.mixer.q_norm.weight"] == [128]
    assert actual["model.layers.layers.15.mlp.gate_up_proj.weight"] == [12288, 1536]
    assert actual["model.layers.layers.15.mlp.down_proj.weight"] == [1536, 6144]
    canonical = json.dumps(sorted(actual.items()), separators=(",", ":"))
    assert hashlib.sha256(canonical.encode()).hexdigest() == CHECKPOINT_SHAPES_SHA256


def test_real_weight_owners_resolve_to_exact_module_plan():
    config = tiny_config()
    assert config.layer_types == [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ]
    with torch.device("cpu"):
        model = Plamo3ForCausalLM(config)
    _convert_model_with_defuser(Plamo3QModel, model, cleanup_original=False)
    wrapper = Plamo3QModel.__new__(Plamo3QModel)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    plan = ModulePlan.from_tree(Plamo3QModel.module_tree)
    declared = {
        name for group in wrapper.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in group
    }
    assert declared == {
        "self_attn.fused_qkv", "self_attn.out", "mlp.fused_gate_up", "mlp.down",
    }
    for layer in model.model.layers:
        keys = set(layer.state_dict())
        assert keys == {
            "input_layernorm.weight", "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
            "self_attn.fused_qkv.weight", "self_attn.out.weight",
            "self_attn.q_norm.weight", "self_attn.k_norm.weight",
            "mlp.fused_gate_up.weight", "mlp.down.weight",
        }
        for key in keys:
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert spec.quantize is (owner in declared)
            assert plan.find(owner + ".undeclared") is None
    assert Plamo3QModel.fusable is None
    for layer in model.model.layers:
        assert Plamo3QModel.awq_fold_declarations(wrapper, layer) == []
