# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.ovis import OvisQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.ovis.configuration_ovis import OvisConfig
from gptqmodel.models.ports.ovis.modeling_ovis import Ovis
from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf
from tests.test_ovis_local_port import LAYOUTS, tiny_config


EXPECTED_PLAN = {
    "layers": ["llm.model.layers"],
    "blocks": [["input_layernorm:!"], ["self_attn.q", "self_attn.k", "self_attn.v"],
               ["self_attn.out"], ["post_attention_layernorm:!"], ["mlp.gate", "mlp.up"], ["mlp.down"]],
}
LINEARS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
INVENTORY = json.loads((Path(__file__).resolve().parents[1] / "fixtures/ports/ovis/release_inventory.json").read_text())

# sha256 of the same released inventories under the canonical runtime names.
# Each was re-derived from the legacy digest by reversing the canonical leaf
# and head-container renames (see _released_key); the shape map is otherwise
# identical.
CANONICAL_DIGESTS = {
    "Ovis-Clip-Llama3-8B": ("4c71cd001c58c6ce79772c7270d87a1f5b902c01f189c2cc266404970fc63f41", None),
    "Ovis-Clip-Qwen1_5-14B": ("e931b52e1c0d637ae13e98e9906935dee3054a3feaa052192fd002fde15662d2", None),
    "Ovis-Clip-Qwen1_5-7B": ("af3598ed5f9db43279cfb8f2bf9f39ef10ef978ce654f444a22fe2187dcf4098", None),
    "Ovis1.5-Gemma2-9B": (
        "c9a0d1145be4506acf0ac64e11a9ff2faaf6a7d6ad71bf8cfa5240df2573c050",
        "d9414b79eb6fc8e59a1db8656707b866941ac814c4150fc67bfe3c91385710e8",
    ),
    "Ovis1.5-Llama3-8B": (
        "c0266f1f3447aeba07a98845bab22b902c62f1414dd3a745839f68482e793782",
        "4e21edafee995d33859383069a12132e4cc5ced0413bdb054351459b19c86670",
    ),
    "Ovis1.6-Gemma2-27B": (
        "3e0dc9456fdab2d2bc2d074226335369730095cc7668ebd76862e0912a3eed6f",
        "9015b8e6be947121c10a2dd894684aabce75c239a57a0e2370d663e164cd2f2c",
    ),
    "Ovis1.6-Gemma2-9B": (
        "fc1982dd4b0b311ad5cb8ea3024b166d2e1c2463b5425122b82cf2ad5ef705e1",
        "0982a6d82e49e097ff5ba3fc81b87e75ae3aac0691994ccec62a361b781d777e",
    ),
    "Ovis1.6-Llama3.2-3B": (
        "f5dde246323166e331ce0732d50eb7a97d5e510797dfd837878aa451021a5fb8",
        "4e667967859777b2b1970463f27da9909e7fa9f711f963e1244ca37f7c773433",
    ),
}


def _released_key(name):
    """Map a canonical runtime key back to the released checkpoint spelling."""
    name = default_checkpoint_leaf(default_checkpoint_attention_key(name))
    vision_layers = "visual_tokenizer.backbone.vision_model.encoder.layers."
    if name.startswith(vision_layers):
        name = name.replace(".input_layernorm.", ".layer_norm1.")
        name = name.replace(".post_attention_layernorm.", ".layer_norm2.")
        name = name.replace(".self_attn.o_proj.", ".self_attn.out_proj.")
    if name.startswith("visual_tokenizer.backbone.vision_model.post_attention_layernorm."):
        name = name.replace("post_attention_layernorm.", "post_layernorm.")
    return name.replace(".head.self_attn.", ".head.attention.")


def test_exact_native_ovis_absent_and_alias_registry_distinct_from_ovis2():
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    assert "ovis" not in CONFIG_MAPPING_NAMES
    assert "ovis" not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    assert CONFIG_MAPPING_NAMES["ovis2"] == "Ovis2Config"
    assert [name for name, definition in MODEL_MAP.items() if definition is OvisQModel] == ["ovis"]


@pytest.mark.parametrize("release", sorted(INVENTORY))
def test_complete_pinned_release_ownership_keys_and_available_header_shapes(release):
    entry = INVENTORY[release]
    config = OvisConfig(**entry["config"])
    with torch.device("meta"):
        model = Ovis(config)
    state = model.state_dict()
    # Digests of the sorted released safetensors keys (and header shapes where pinned).
    if config.tie_word_embeddings and len(state) != entry["tensors"]:
        assert model.llm.lm_head.weight is model.llm.model.token_embedding.weight
        state.pop("llm.lm_head.weight")
    assert len(state) == entry["tensors"]
    keys_digest, shapes_digest = CANONICAL_DIGESTS[release]
    assert hashlib.sha256("\n".join(sorted(state)).encode()).hexdigest() == keys_digest
    if entry["shapes_sha256"]:
        rows = sorted([name, list(value.shape)] for name, value in state.items())
        assert hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest() == shapes_digest
    # The released inventory is the same shape map under the published
    # spellings: only the canonical leaves were renamed.
    released = sorted(_released_key(name) for name in state)
    assert hashlib.sha256("\n".join(released).encode()).hexdigest() == entry["keys_sha256"]
    _convert_model_with_defuser(OvisQModel, model, cleanup_original=False)
    tree = OvisQModel._resolve_effective_module_tree(model, SimpleNamespace(method="gptq"))
    plan = ModulePlan.from_tree(tree)
    for layer in model.llm.model.layers:
        for name in layer.state_dict():
            owner = name.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, (release, name)
            assert spec.quantize == (owner in LINEARS)
            if spec.quantize:
                assert isinstance(layer.get_submodule(owner), nn.Linear)
            else:
                assert "!" in spec.flags


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kv_heads,bias", [(1, False), (2, True), (4, False)])
def test_actual_cpu_meta_live_module_plans_exclusions_and_awq_norm_order(layout, kv_heads, bias):
    config = tiny_config(layout, kv_heads, bias)
    with torch.device("meta"):
        model = Ovis(config)
    wrapper = OvisQModel.__new__(OvisQModel)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    wrapper.effective_module_tree = OvisQModel._resolve_effective_module_tree(model, SimpleNamespace(method="gptq"))
    assert wrapper.extract_layers_node() == EXPECTED_PLAN["layers"]
    groups = wrapper.simple_layer_modules(config, SimpleNamespace(dynamic=None))
    assert {name for group in groups for name in group} == LINEARS
    blocks = list(wrapper.effective_module_tree[-1])
    if config.llm_config.model_type == "gemma2":
        # The MLP input norm precedes the MLP so AWQ folds gate/up into it,
        # never into the sandwich post-attention norm.
        assert blocks.index("post_attention_layernorm") < blocks.index("pre_feedforward_layernorm") < blocks.index("mlp")
        assert blocks[-1] == "post_feedforward_layernorm"
    else:
        assert "pre_feedforward_layernorm" not in blocks
    assert wrapper.lm_head == "llm.lm_head"
    assert wrapper.pre_lm_head_norm_module == "llm.model.norm"
    assert {"visual_tokenizer", "vte", "llm.model.token_embedding", "llm.model.norm", "llm.model.rotary_emb"} <= set(wrapper.get_base_modules(model))


def test_central_default_registered_plan_is_unchanged():
    fixture = Path(__file__).parent / "fixtures/registered_module_plans.json"
    assert json.loads(fixture.read_text())["cases"]["OvisQModel/gptq"] == EXPECTED_PLAN
