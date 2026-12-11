# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real native weight owners for the distinct multimodal and text tasks."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_qwen2_5_vl_local_port import composite_config, text_config
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.qwen2_5_vl import Qwen2_5_VLQModel, Qwen2_5_VLTextQModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.utils.model import get_layers_with_prefixes
from gptqmodel_torch.attention_keys import canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import (
    canonicalize_checkpoint_key,
    canonicalize_checkpoint_leaf,
    canonicalize_container_key,
    canonicalize_moe_router,
)
from tests.port_assets import read_port_asset, read_port_json


PROJECTIONS = {
    "self_attn.q",
    "self_attn.k",
    "self_attn.v",
    "self_attn.out",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
}
BLOCKS = [
    ["input_layernorm:!"],
    ["self_attn.q", "self_attn.k", "self_attn.v"],
    ["self_attn.out"],
    ["post_attention_layernorm:!"],
    ["mlp.gate", "mlp.up"],
    ["mlp.down"],
]


def _canonicalize_live_key(key, live):
    """Canonicalize a released key, renaming the attention container only where live owns it."""

    def owns(path):
        prefix = path + "."
        return any(name.startswith(prefix) for name in live)

    key = canonicalize_container_key(key, exists=owns)
    key = canonicalize_attention_key(key)
    key = canonicalize_moe_router(key)
    return canonicalize_checkpoint_leaf(key)


@pytest.mark.parametrize("text_only,kv_heads,device", [
    (False, 1, "cpu"), (False, 4, "meta"), (True, 2, "cpu"), (True, 4, "meta"),
])
def test_actual_native_weight_owners_and_layout_isolation(text_only, kv_heads, device):
    from gptqmodel_torch import defusing as defuser

    config = text_config(kv_heads) if text_only else composite_config()
    if not text_only:
        config.text_config.num_key_value_heads = kv_heads
    definition = Qwen2_5_VLTextQModel if text_only else Qwen2_5_VLQModel
    original_tree = copy.deepcopy(definition.module_tree)
    with torch.device(device):
        model = definition.loader.from_config(config, attn_implementation="eager")
    defuser.convert_model(model, cleanup_original=False)
    tree = definition._resolve_effective_module_tree(model, None)
    model.gptqmodel_effective_module_tree = tree
    assert definition._resolve_effective_module_tree(model, None) == tree
    wrapper = definition.__new__(definition)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    wrapper.effective_module_tree = tree
    wrapper._module_plan = ModulePlan.from_tree(tree)
    prefix = "layers" if text_only else "model.language_model.layers"
    assert wrapper.extract_layers_node()[0] == prefix
    assert wrapper.build_layer_modules(tree, include_capture_only=True) == BLOCKS
    layers, names = get_layers_with_prefixes(model, wrapper.extract_layers_node())
    assert names == [f"{prefix}.{index}" for index in range(2)]
    for layer in layers:
        assert {name for name, module in layer.named_modules() if isinstance(module, nn.Linear)} == PROJECTIONS
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = wrapper.module_plan().find(owner)
            assert spec is not None, key
            assert spec.quantize is (owner in PROJECTIONS)
            if owner in PROJECTIONS:
                assert spec.roles
            assert wrapper.module_plan().find(owner + ".undeclared") is None
    expected_bases = {"token_embedding", "norm", "rotary_emb"} if text_only else {"model.visual"}
    assert set(wrapper.get_base_modules(model)) == expected_bases
    assert [name for _, name in wrapper._resolved_pre_lm_head_norm_candidates()] == (
        ["norm"] if text_only else ["model.language_model.norm"]
    )
    assert wrapper.require_load_processor is (not text_only)
    assert definition.module_tree == original_tree
    if text_only:
        assert not any("visual" in key or "language_model" in key for key in model.state_dict())
        assert len(model.state_dict()) == 26
        assert not hasattr(model, "lm_head")
    assert MODEL_MAP[config.model_type] is definition


def test_text_fusion_is_explicitly_unqualified_and_composite_policy_unchanged():
    assert require_fusable_config(Qwen2_5_VLQModel, "qwen2_5_vl") is Qwen2_5_VLQModel.fusable
    assert Qwen2_5_VLTextQModel.fusable is Qwen2_5_VLQModel.fusable
    with pytest.raises(ValueError):
        require_fusable_config(Qwen2_5_VLTextQModel, "qwen2_5_vl_text")
    # Preserve the registered default case; the runtime text tree is independent.
    tree = Qwen2_5_VLQModel._resolve_effective_module_tree(SimpleNamespace(), None)
    with Qwen2_5_VLQModel._module_tree_context(tree):
        assert Qwen2_5_VLQModel.extract_layers_node() == ["model.language_model.layers", "language_model.layers"]


def test_pinned_released_checkpoint_all_shapes_and_text_extraction_schema():
    import gptqmodel.models.ports.qwen2_5_vl as port
    from gptqmodel.models.ports.native.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig

    fixtures = Path(port.__file__).parent / "fixtures"
    config = Qwen2_5_VLConfig.from_dict(json.loads(read_port_asset(fixtures / "qwen3b_config.json")))
    with torch.device("meta"):
        composite = Qwen2_5_VLQModel.loader.from_config(config)
        text = Qwen2_5_VLQModel.loader.from_config(config.text_config)
    released = read_port_json(fixtures / "qwen3b_shapes.json")
    assert len(released) == 824
    actual = {key: list(value.shape) for key, value in composite.state_dict().items()}
    expected = {}
    for key, shape in released.items():
        if key.startswith("visual."):
            key = "model." + key
        elif key.startswith("model."):
            key = key.replace("model.", "model.language_model.", 1)
        expected[_canonicalize_live_key(key, actual)] = shape
    # The 3B release omits its tied head, which native HF reconstructs.
    assert "lm_head.weight" not in expected and config.tie_word_embeddings
    expected["lm_head.weight"] = expected["model.language_model.token_embedding.weight"]
    assert actual == expected
    extracted = {
        key.removeprefix("model.language_model."): shape
        for key, shape in expected.items()
        if key.startswith("model.language_model.")
    }
    assert {key: list(value.shape) for key, value in text.state_dict().items()} == extracted


def test_independently_published_standalone_native_headless_schema():
    import gptqmodel.models.ports.qwen2_5_vl as port
    from gptqmodel.models.ports.native.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
    from gptqmodel.models.ports.native.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

    fixtures = Path(port.__file__).parent / "fixtures"
    config = Qwen2_5_VLTextConfig.from_dict(json.loads(read_port_asset(fixtures / "published_headless_config.json")))
    assert config.architectures == ["Qwen2_5_VLTextModel"]
    assert config.model_type == "qwen2_5_vl_text"
    with torch.device("meta"):
        model = Qwen2_5_VLQModel.loader.from_config(config)
    expected = read_port_json(fixtures / "published_headless_shapes.json")
    assert len(expected) == 26
    assert {key: list(value.shape) for key, value in model.state_dict().items()} == {
        canonicalize_checkpoint_key(key): shape for key, shape in expected.items()
    }
    assert type(model) is Qwen2_5_VLTextModel
    assert not any("lm_head" in key or key.startswith("model.") for key in expected)
    assert not model.can_generate() and not hasattr(model, "generate")
