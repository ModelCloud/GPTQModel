# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real MOSS shells: every persistent checkpoint owner and neutral AWQ folds."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.moss import MossQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.moss.configuration_moss import MossConfig
from gptqmodel.models.ports.moss.modeling_moss import MossForCausalLM
from tests.test_moss_local_port import _config


RELEASED_KEYS_SHA256 = "ea72667d182dcd698ac033764e039792c850b2836c5864a299a09dbe79a576eb"
EXPECTED_PLAN = {"layers": ["transformer.h"], "blocks": [
    ["input_layernorm:!"], ["self_attn:!"], ["self_attn.fused_qkv"], ["self_attn.out"], ["mlp.up"], ["mlp.down"],
]}


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("heads,width,rotary,inner", [(4, 32, 4, 64), (8, 64, 8, None), (12, 48, 2, 80)])
def test_moss_actual_owners_and_plan(device, heads, width, rotary, inner):
    config = _config(n_head=heads, n_embd=width, rotary_dim=rotary, n_inner=inner)
    with torch.device(device):
        model = MossForCausalLM(config)
    _convert_model_with_defuser(MossQModel, model, cleanup_original=False)
    wrapper = MossQModel.__new__(MossQModel)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    plan = ModulePlan.from_tree(wrapper.module_tree)
    assert MODEL_MAP["moss"] is MossQModel
    linears = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}
    declared = {p for group in wrapper.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for p in group}
    assert declared == linears
    for layer in model.transformer.h:
        expected = {"input_layernorm.weight", "input_layernorm.bias", "self_attn.fused_qkv.weight", "self_attn.out.weight",
                    "self_attn.causal_mask", "mlp.up.weight", "mlp.up.bias", "mlp.down.weight", "mlp.down.bias"}
        assert set(layer.state_dict()) == expected
        for key in expected:
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in declared and isinstance(layer.get_submodule(owner), nn.Linear)
            else:
                assert set(spec.flags) & {"!", "?"}
        assert layer.self_attn.fused_qkv.bias is None and layer.self_attn.out.bias is None
        assert layer.mlp.up.bias is not None and layer.mlp.down.bias is not None
    for key in ["self_attn_extra", "self_attn.fused_qkv_extra", "self_attn.fused_qkv.undeclared", "mlp.upput"]:
        assert plan.find(key) is None
    assert wrapper.fusable is None


@pytest.mark.parametrize("rotary,inner", [(4, 64), (8, None)])
def test_moss_shared_norm_folds_once_into_attention_and_mlp(rotary, inner):
    from awq_neutrality import assert_awq_folds_neutral

    from tests.test_moss_local_port import _model

    model = _model(rotary_dim=rotary, n_inner=inner)
    ids = torch.randint(2, 250, (1, 8))

    def forward():
        return model(input_ids=ids).logits

    for layer in model.transformer.h:
        checked = assert_awq_folds_neutral(MossQModel, model, layer, forward)
        # `input_layernorm` feeds the packed Q/V/K projection and the GELU MLP in parallel:
        # one group, folded once. The packed Q/V/K rows are not `out`'s
        # columns and GELU blocks `up -> down`.
        assert [(source, targets) for source, targets, _consumers in checked] == [
            ("input_layernorm", ["self_attn.fused_qkv", "mlp.up"]),
        ]


def test_moss_complete_released_index_ownership():
    # fnlp/moss-moon-003-base@ea9e1340 config; sft/sft-plugin differ only in eos_token_id.
    config = MossConfig(**json.loads((Path(__file__).parents[1] / "fixtures/ports/moss/released_config.json").read_text()))
    with torch.device("meta"):
        model = MossForCausalLM(config)
    # Includes all 34 persistent causal_mask buffers, not just Parameters.
    keys = sorted(model.state_dict())
    assert len(keys) == 311
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == "cec7bcd9069255e25badb4663e7239938e9aee43f839702b9609804d6e889382"
    assert model.transformer.h[0].self_attn.fused_qkv.weight.shape == (18432, 6144)
    assert model.transformer.h[0].mlp.up.weight.shape == (24576, 6144)
    assert model.lm_head.weight.shape == (107008, 6144)
    plan = ModulePlan.from_tree(MossQModel.module_tree)
    for key in keys:
        if key.startswith("transformer.h."):
            owner = key.split(".", 3)[-1].rsplit(".", 1)[0]
            assert plan.find(owner) is not None, key
