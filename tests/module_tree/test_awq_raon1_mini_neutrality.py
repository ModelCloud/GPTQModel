# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Raon-1 mini AWQ scale folds must leave the full mHC model output unchanged."""

import pytest
import torch
from awq_neutrality import _capture, _quantized_features, _wrapper, assert_awq_folds_neutral

from gptqmodel.models.base import BaseQModel
from gptqmodel.models.definitions.raon1_mini import Raon1MiniQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from tests.test_raon1_mini_local_port import _model


IDS = torch.tensor([[1, 7, 4, 11, 3, 9, 5, 2]])

RDA_INPUTS = [f"self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "rda_w_proj", "f_a_proj")]
MLA_INPUTS = ["self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.g_proj"]
MOE_GATE_UP = [f"moe.experts.{e}.{leaf}" for e in range(3) for leaf in ("gate_proj", "up_proj")]
MOE_GATE_UP += ["moe.shared_experts.gate_proj", "moe.shared_experts.up_proj"]


def _tiny(layout, **kwargs):
    model = _model(torch.float64, layout, **kwargs)
    _convert_model_with_defuser(Raon1MiniQModel, model, cleanup_original=False)

    def forward():
        return model(input_ids=IDS, use_cache=False).logits

    return model, forward


@pytest.mark.parametrize(
    "layout,settings,expected",
    [
        # Layer 0 is dense (first_k_dense_replace=1), layer 1 is MoE.
        ("hybrid", {}, [("rda", "dense"), ("mla", "moe")]),
        ("reverse", {}, [("mla", "dense"), ("rda", "moe")]),
        ("hybrid", {"num_experts": None}, [("rda", "dense"), ("mla", "dense")]),
    ],
)
def test_raon_awq_folds_preserve_rda_mla_dense_and_moe_output(layout, settings, expected):
    model, forward = _tiny(layout, **settings)
    for layer, (mixer, mlp) in zip(model.model.layers, expected):
        assert ("rda" if layer.is_rda else "mla", "moe" if layer.is_moe else "dense") == (mixer, mlp)
        checked = assert_awq_folds_neutral(Raon1MiniQModel, model, layer, forward)
        attention = RDA_INPUTS if layer.is_rda else MLA_INPUTS
        if layer.is_moe:
            ffn = ("post_attention_layernorm", MOE_GATE_UP, ["moe.gate"])
        else:
            ffn = ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"], [])
        assert checked == [("input_layernorm", attention, []), ffn]


@pytest.mark.parametrize(
    "layer_index,target,dropped",
    [
        # SiTU-GLU bounds the value branch with tanh: not positively homogeneous.
        (0, "up_proj", r"mlp\.up_proj -> \['mlp\.down_proj'\]"),
        (1, "up_proj", r"moe\.experts\.\d\.up_proj -> \['moe\.experts\.\d\.down_proj'\]"),
    ],
)
def test_raon_dropped_generic_folds_are_not_neutral(layer_index, target, dropped):
    """Pin why the definition drops these generic groups."""

    model, forward = _tiny("hybrid")
    layer = model.model.layers[layer_index]

    def generic(wrapper, module, input_feat, module_kwargs):
        # The role-derived default folds, before Raon's declaration filter.
        declarations = BaseQModel.awq_fold_declarations(wrapper, module)
        nodes = wrapper._awq_nodes_from_declarations(module, input_feat, module_kwargs, declarations)
        up_projs = [m for name, m in module.named_modules() if name.endswith("up_proj")]
        return [node for node in nodes if any(node["prev_op"] is m for m in up_projs)]

    with pytest.raises(AssertionError, match=dropped):
        assert_awq_folds_neutral(Raon1MiniQModel, model, layer, forward, scaling_provider=generic)


def test_raon_generic_planner_gives_o_proj_no_source():
    """`o_proj` reads the gated o_norm (RDA) or attention context (MLA), never the input norm.

    The q/k/v block ends with `dt_bias:!`, which resolves to no module, so the
    generic planner used to keep `input_layernorm` as the previous op and
    folded `o_proj` into it.
    """

    model, forward = _tiny("hybrid")
    for layer in model.model.layers:
        tree = Raon1MiniQModel.module_tree
        _, features = _capture(layer, forward)
        nodes = BaseQModel._awq_generic_get_modules_for_scaling(
            _wrapper(Raon1MiniQModel, model, tree), layer, _quantized_features(layer, features, tree), {}
        )
        assert nodes
        assert not any(m is layer.self_attn.o_proj for node in nodes for m in node["layers"])
