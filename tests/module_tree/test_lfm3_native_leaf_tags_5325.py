# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Pin the LFM3 native leaf names from Transformers 5.23.

The native port renames the remote code's attention gate from
``self_attn.gate_proj`` to ``self_attn.g_proj`` and exposes the depthwise
convolution as ``conv.conv``. Both stay in the source dtype, so the definition
must tag them. The registry sweep reports one aggregate failure for the whole
model; this pins the exact native names and keeps the remote alias.
"""

from module_tree.test_registry_leaf_coverage import _build_meta_model, _declared, _leaf_paths

from gptqmodel.models.definitions.lfm3 import LFM3QModel
from gptqmodel.models.definitions.lfm3_vl import LFM3VLQModel
from gptqmodel.models.module_plan import ModulePlan


def _specs(tree):
    specs = set()

    def walk(node):
        if isinstance(node, str):
            specs.add(node)
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)

    walk(tree)
    return specs


def _assert_native_leaves_are_declared(model_type, definition):
    specs = _specs(definition.module_tree)
    assert "g_proj:!:nosrc" in specs
    assert "conv:!:nosrc" in specs

    built_definition, _, layers = _build_meta_model(model_type)
    plan = ModulePlan.from_tree(built_definition.module_tree)
    leaves = {path for layer in layers for path in _leaf_paths(layer)}

    assert {"self_attn.g_proj", "conv.conv"} <= leaves
    assert all(_declared(plan, path) for path in leaves)


def test_lfm3_native_gate_and_conv_leaves_are_declared():
    _assert_native_leaves_are_declared("lfm3", LFM3QModel)


def test_lfm3_vl_native_gate_and_conv_leaves_are_declared():
    _assert_native_leaves_are_declared("lfm3_vl", LFM3VLQModel)


def test_lfm3_keeps_the_remote_gate_proj_tag():
    # Remote-code checkpoints still name the gate `gate_proj`; the loader maps
    # that released spelling onto the canonical `gate` leaf, while the native
    # port keeps its `g_proj` spelling, so both runtime names stay tagged.
    assert "gate:!:nosrc" in _specs(LFM3QModel.module_tree)
