# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Live MiMo owners, including its full-precision auxiliary MTP checkpoint."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import assert_awq_folds_neutral
from test_mimo_local_port import ASSETS, tiny_config, tiny_model

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.mimo import MimoQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.mimo.configuration_mimo import MiMoConfig
from gptqmodel.models.ports.mimo.modeling_mimo import MiMoForCausalLM


EXPECTED_PLAN = {
    "layers": ["model.layers"],
    "blocks": [["input_layernorm:!"], ["self_attn.q", "self_attn.k", "self_attn.v"],
               ["self_attn.out"], ["post_attention_layernorm:!"], ["mlp.gate", "mlp.up"],
               ["mlp.down"]],
}


def expected_shapes(config):
    """Independent checkpoint inventory from the inspected upstream equations."""
    h, i, v = config.hidden_size, config.intermediate_size, config.vocab_size
    dim = getattr(config, "head_dim", h // config.num_attention_heads)
    q, kv = config.num_attention_heads * dim, config.num_key_value_heads * dim
    block = {
        "input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
        "self_attn.q.weight": (q, h), "self_attn.q.bias": (q,),
        "self_attn.k.weight": (kv, h), "self_attn.k.bias": (kv,),
        "self_attn.v.weight": (kv, h), "self_attn.v.bias": (kv,),
        "self_attn.out.weight": (h, q), "mlp.gate.weight": (i, h),
        "mlp.up.weight": (i, h), "mlp.down.weight": (h, i),
    }
    shapes = {"model.token_embedding.weight": (v, h), "model.norm.weight": (h,), "lm_head.weight": (v, h)}
    for index in range(config.num_hidden_layers):
        shapes.update({f"model.layers.{index}.{key}": shape for key, shape in block.items()})
    auxiliary = {**block, "token_layernorm.weight": (h,), "hidden_layernorm.weight": (h,),
                 "final_layernorm.weight": (h,), "input_proj.weight": (h, 2 * h)}
    for index in range(config.num_nextn_predict_layers):
        shapes.update({f"model.mtp_layers.{index}.{key}": shape for key, shape in auxiliary.items()})
    return shapes


# sha256 of the sorted weight_map keys in XiaomiMiMo/MiMo-7B-RL model.safetensors.index.json
# (451 keys, 16 under model.mtp_layers.).
# Re-derived after the canonical decoder/embedding rename; the previous digest
# maps onto this one key-for-key with identical shapes.
CHECKPOINT_KEYS_SHA256 = "32e6e2560abde00f74bb197a01a11b727b3cead39bb5f020734a94657f839c23"


@pytest.mark.parametrize("filename", ["config.json", "base_config.json", "sft_config.json", "rl_0530_config.json"])
def test_pinned_real_checkpoint_has_exact_live_meta_owners(filename):
    config = MiMoConfig.from_dict(json.loads((ASSETS / filename).read_text()))
    with torch.device("meta"):
        model = MiMoForCausalLM(config)
    index = sorted(model.state_dict())
    assert len(index) == 451
    assert hashlib.sha256("\n".join(index).encode()).hexdigest() == CHECKPOINT_KEYS_SHA256
    assert set(index) == set(expected_shapes(config))
    assert {key: tuple(value.shape) for key, value in model.state_dict().items()} == expected_shapes(config)
    assert sum(key.startswith("model.mtp_layers.") for key in index) == 16
    assert config.rope_parameters == {"rope_theta": 640000, "rope_type": "default"}
    assert MODEL_MAP["mimo"] is MimoQModel
    del model


@pytest.mark.parametrize("kv", [1, 2, 4])
@pytest.mark.parametrize("mtp", [0, 1, 2])
def test_live_decoder_plan_roles_external_mtp_and_exact_shapes(kv, mtp):
    config = tiny_config(num_key_value_heads=kv, num_nextn_predict_layers=mtp)
    model = tiny_model(num_key_value_heads=kv, num_nextn_predict_layers=mtp)
    _convert_model_with_defuser(MimoQModel, model, cleanup_original=False)
    assert {key: tuple(value.shape) for key, value in model.state_dict().items()} == expected_shapes(config)
    tree = MimoQModel._resolve_effective_module_tree(model, SimpleNamespace(method="awq"))
    plan = ModulePlan.from_tree(tree)
    assert MimoQModel.extract_layers_node() == EXPECTED_PLAN["layers"]
    assert MimoQModel.build_layer_modules(tree, include_capture_only=True) == EXPECTED_PLAN["blocks"]
    for layer in model.model.layers:
        quantized = set()
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert spec.quantize == ("layernorm" not in owner)
            assert not spec.capture_only
            if spec.quantize:
                quantized.add(owner)
            else:
                assert "norm" in spec.flags
        assert quantized == {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
                             "mlp.gate", "mlp.up", "mlp.down"}
    for name in ["q", "k", "v", "o"]:
        runtime = "out" if name == "o" else name
        assert plan.roles(f"self_attn.{runtime}") == (name,)
    assert "in=x" in plan.find("self_attn.q").flags
    for name in ["self_attn.q.extra", "other.self_attn.q", "self_attn.q_suffix"]:
        assert plan.find(name) is None
    assert not plan.moe_roots()
    # The native causal decoder loop never calls MTP. It remains dense, just
    # like embed_tokens/norm/lm_head, and must not become a second loop branch.
    assert len(model.model.mtp_layers) == mtp
    for key in model.state_dict():
        if not key.startswith("model.layers."):
            assert key.startswith(("model.mtp_layers.", "model.token_embedding.", "model.norm.", "lm_head."))
            assert plan.find(key.rsplit(".", 1)[0]) is None
    assert MimoQModel.fusable is None


@pytest.mark.parametrize("kv", [2, 4])
def test_awq_scale_folds_preserve_real_decoder_output(kv):
    model = tiny_model(num_key_value_heads=kv)
    ids = torch.tensor([[1, 4, 7, 8, 9, 5, 3, 6, 10, 11]])

    def forward():
        return model(input_ids=ids, use_cache=False).logits

    for layer in model.model.layers:
        checked = assert_awq_folds_neutral(MimoQModel, model, layer, forward)
        groups = {source: targets for source, targets, _ in checked}
        expected = {
            "input_layernorm": ["self_attn.q", "self_attn.k", "self_attn.v"],
            "post_attention_layernorm": ["mlp.gate", "mlp.up"],
            "mlp.up": ["mlp.down"],
        }
        # GQA makes v_proj narrower than o_proj's input, so that fold only exists for MHA.
        if kv == model.config.num_attention_heads:
            expected["self_attn.v"] = ["self_attn.out"]
        assert groups == expected
