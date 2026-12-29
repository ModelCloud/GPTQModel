# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keep logical module names aligned with the registered model tree."""

import ast
from pathlib import Path

import pytest
from torch import nn

from gptqmodel_torch.model_nodes import describe_multimodal_model, describe_text_model, inherit_module_node


@pytest.mark.parametrize("multimodal", [False, True])
def test_layer_paths_preserve_registered_names(multimodal):
    model = nn.Module()
    for name in ("model", "visual"):
        tower = nn.Module()
        model.add_module(name, tower)
        block = nn.Module()
        tower.layers = nn.ModuleList([block])
        block.self_attn = nn.Module()
        block.self_attn.q = nn.Linear(2, 2)
        block.self_attn.attn = nn.Identity()
        block.cross_attn = nn.Identity()
        block.mlp = nn.Identity()

    if multimodal:
        describe_multimodal_model(model, tower_paths={"model": "text", "visual": "vision"})
    else:
        describe_text_model(model, vision_backbone="visual")

    for tower, role in ((model.model, "text"), (model.visual, "vision")):
        block = tower.layers[0]
        for suffix, module in block.named_modules():
            if suffix:
                assert module.node_name == suffix.split(".")[-1]
                assert module.node_path == f".{role}.layer.0.{suffix}"

        block.self_attn.q = inherit_module_node(block.self_attn.q, nn.Identity())
        assert block.self_attn.q.node_name == "q"
        assert block.self_attn.q.node_path == f".{role}.layer.0.self_attn.q"


def test_attention_module_vocabulary():
    root = Path(__file__).resolve().parents[1]
    models = root / "gptqmodel" / "models"
    definitions = models / "definitions"
    legacy_names = (
        "crossattention",
        "attention_norm",
        "attention_layernorm",
        "post_attention_residual",
        "post_attention_residual_scale",
        "pre_attention_layernorm",
        "post_attention_layernorm",
        "post_attention_dropout",
        "post_attention_convolution",
    )
    violations = []
    for directory in (definitions, models / "ports", root / "gptqmodel_torch"):
        for path in directory.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if not any(name in source for name in legacy_names):
                continue
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Attribute) and node.attr in legacy_names:
                    violations.append((str(path.relative_to(root)), node.lineno, node.attr))
                if directory == definitions and isinstance(node, ast.Dict):
                    for key in node.keys:
                        if isinstance(key, ast.Constant) and key.value in legacy_names:
                            violations.append((str(path.relative_to(root)), key.lineno, key.value))
    assert not violations
