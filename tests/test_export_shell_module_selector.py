# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The quantized load and the quantized re-save pick their slots through one selector.

``from_quantized`` calls ``_select_export_shell_modules`` with the definition class
inside the effective-tree context; ``get_model_with_quantize`` calls it with the
model instance, whose effective tree is bound to the tree planners. Both must
select the same modules, see the effective (not the class) tree in the planners,
and run ``should_quantize_module`` outside that tree context.
"""

import json

import pytest
from torch import nn

from gptqmodel.models import base as base_module
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.loader import _select_export_shell_modules
from gptqmodel.quantization.config import QuantizeConfig


_EFFECTIVE_TREE = [
    "model",
    "layers",
    "#",
    {
        "self_attn": ("q_proj:0", "o_proj:1"),
        # The class tree keeps the router dense; this effective tree quantizes it.
        "mlp": ("gate:0", "down_proj:1"),
    },
]


class _SelectorQModel(BaseQModel):
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "self_attn": ("q_proj:0", "o_proj:1"),
            "mlp": ("gate:!", "down_proj:1"),
        },
    ]
    seen_trees = []

    @classmethod
    def should_quantize_module(cls, model, module_name, module, quantize_config):
        cls.seen_trees.append(base_module._module_tree_for_class(cls))
        return module_name != "model.layers.1.self_attn.o_proj"


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(4, 4)
        self.self_attn.o_proj = nn.Linear(4, 4)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(4, 2)
        self.mlp.down_proj = nn.Linear(4, 4)
        self.mlp.undeclared = nn.Linear(4, 4)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(8, 4)
        self.model.layers = nn.ModuleList([_Layer(), _Layer()])
        self.model.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 8)
        self.side_proj = nn.Linear(4, 4)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


def _checkpoint(tmp_path, keys):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(keys, "model.safetensors")})
    )
    return str(tmp_path)


def _both_paths(model, qcfg, checkpoint_dir):
    _SelectorQModel.seen_trees.clear()
    loader_side = _select_export_shell_modules(
        _SelectorQModel, model, qcfg, None,
        checkpoint_dir=checkpoint_dir,
        module_tree_context=_SelectorQModel._module_tree_context(_EFFECTIVE_TREE),
    )
    loader_trees = list(_SelectorQModel.seen_trees)
    _SelectorQModel.seen_trees.clear()
    instance = object.__new__(_SelectorQModel)
    object.__setattr__(instance, "effective_module_tree", base_module._freeze_module_tree(_EFFECTIVE_TREE))
    writer_side = _select_export_shell_modules(instance, model, qcfg, None, checkpoint_dir=checkpoint_dir)
    writer_trees = list(_SelectorQModel.seen_trees)
    return loader_side, writer_side, loader_trees, writer_trees


@pytest.mark.parametrize("lm_head", [False, True])
@pytest.mark.parametrize("embed_quantized", [False, True])
def test_load_and_resave_shells_select_the_same_modules(tmp_path, lm_head, embed_quantized):
    model = _Model()
    keys = ["model.layers.0.self_attn.q_proj.qweight"]
    if embed_quantized:
        keys += ["model.embed_tokens.qweight", "lm_head.qweight"]
    qcfg = QuantizeConfig(
        bits=4, group_size=128, lm_head=lm_head,
        dynamic={r"-:.*\.down_proj": {}},
    )

    loader_side, writer_side, loader_trees, writer_trees = _both_paths(model, qcfg, _checkpoint(tmp_path, keys))

    expected = [
        # find_modules order; the effective tree quantizes the router gate,
        # the `-:` rule drops down_proj, the definition hook drops layer 1 o_proj.
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate",
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.mlp.gate",
    ]
    if embed_quantized:
        expected.insert(0, "model.embed_tokens")
    if embed_quantized or lm_head:
        expected.append("lm_head")
    assert list(loader_side) == expected
    assert list(writer_side) == expected
    assert all(loader_side[name] is writer_side[name] for name in expected)
    # should_quantize_module runs outside the effective-tree context on both paths.
    assert loader_trees and writer_trees
    assert all(tree is _SelectorQModel.module_tree for tree in loader_trees + writer_trees)


def test_external_inclusions_restrict_layer_modules_on_both_paths(tmp_path):
    model = _Model()
    qcfg = QuantizeConfig(bits=4, group_size=128)
    qcfg._external_module_inclusions = ("q_proj",)

    loader_side, writer_side, _, _ = _both_paths(model, qcfg, _checkpoint(tmp_path, []))

    assert list(loader_side) == list(writer_side) == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.1.self_attn.q_proj",
    ]
