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
    "Ovis-Clip-Llama3-8B": ("8ecaf0ad94d0c99e0a865d8115b724de8ddd33b152c09e6a765358fb42ca9ac3", None),
    "Ovis-Clip-Qwen1_5-14B": ("08971b7363eaaf12a7574f67825f46e91d566907507b7141a18bd2de8c143451", None),
    "Ovis-Clip-Qwen1_5-7B": ("aa9d26005249f4c5ffe01353eb6dce092da0c0b75e3311be81f5825a6d791309", None),
    "Ovis1.5-Gemma2-9B": (
        "2c33e8720fbab8819b55a101ccb38d4700b7d8794120c3390be2559e6d7a0d67",
        "012d960671ea23859359cce0b955f7277fa51cbb43f5ae7ba81b5c985bd74086",
    ),
    "Ovis1.5-Llama3-8B": (
        "5c7d249d49b88fafd984e36af4bfd19d4c291a4243f14cd0ec5b2f839d9c2896",
        "2653134da57b25b81f8a182ee35378d5d5a29e86068714e945dc5acca8c9afbf",
    ),
    "Ovis1.6-Gemma2-27B": (
        "c754eeef39298a036f1a45a7a0fcda506c5f20dbd397bfe474ec035dcdc21d5c",
        "f951a340fcb50301d57012d213c59640ad142b91cd9e86b649cf253ca228b352",
    ),
    "Ovis1.6-Gemma2-9B": (
        "54c3ba04dcc196395f82fbbbf3a6b2a89b23d3c6839377a62f7df9cd005924c6",
        "87b77598763ac4ac26bd08b848e931c4f81bef169134db7986f2f4318f645f56",
    ),
    "Ovis1.6-Llama3.2-3B": (
        "d754319549d4c83f633715ce6459972f217b29023742493f8eae8aaffaf1fd10",
        "02389eee77850f99cc1b649484ac8c6c8c06399ff1da77effb0f68ab8cc218a9",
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
        name = name.replace(".mlp.up_proj.", ".mlp.fc1.").replace(".mlp.down_proj.", ".mlp.fc2.")
    if name.startswith("visual_tokenizer.backbone.vision_model.final_layernorm."):
        name = name.replace("final_layernorm.", "post_layernorm.")
    if name.startswith("visual_tokenizer.backbone.vision_model.head."):
        name = name.replace(".mlp.up_proj.", ".mlp.fc1.").replace(".mlp.down_proj.", ".mlp.fc2.")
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
