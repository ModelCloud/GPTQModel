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
    "Ovis-Clip-Llama3-8B": ("1962a59a130300e39f5d74e583011b1d733db16c2b966d229338cf352b8a02f2", None),
    "Ovis-Clip-Qwen1_5-14B": ("37b4eba2adabe7b22b9a6d28230dafde16bacee26cdf6f032d23b3cd9f096252", None),
    "Ovis-Clip-Qwen1_5-7B": ("95a43f00d4ccf7c9eb6b5c0227d5bdc834fe8324e2cee76bd4c20808f5384546", None),
    "Ovis1.5-Gemma2-9B": (
        "e30ac3ea343a6e6abc3eff7454269fa477d8dff51e724edad3a085340acfd582",
        "42d218cc45b194f5fdf45bb2ad5e90461967e60a0859064914c52df604046e64",
    ),
    "Ovis1.5-Llama3-8B": (
        "8ddebfdd85da9655d829ff055f424aaa0aeb8883557391e0c385c9843a44f0e6",
        "2653134da57b25b81f8a182ee35378d5d5a29e86068714e945dc5acca8c9afbf",
    ),
    "Ovis1.6-Gemma2-27B": (
        "ceb62be139175f556563090ab217c7318f4e776fc71308d791b72076ec76ab63",
        "a1aab13c9bd8d88f955e44c302d5428404e72182e4fae4786d818c864e2d02d6",
    ),
    "Ovis1.6-Gemma2-9B": (
        "719ffe541e84af3d907d95eafc979e2f5d3001015e47cd8057d86dd374bc0a38",
        "048d66247e167e70039fbefa862e5f5c6647d954e047ba571ce1e889f1b36b47",
    ),
    "Ovis1.6-Llama3.2-3B": (
        "3fd445ca949f95066fb08a2a1dbfeb6928bf14df8003c18e99316c2145226ebc",
        "a8a1d5b3c63cac8dd50ec34d8b7eae9cd16e0e2363727559f093e3c372aaac3c",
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
    if name.startswith("visual_tokenizer.backbone.vision_model.post_attention_layernorm."):
        name = name.replace("post_attention_layernorm.", "post_layernorm.")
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
