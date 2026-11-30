# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TEMPORARY: materialize every module of real local checkpoints with CheckpointSource
and with the frozen LazyTurtle, and require bit-identical results.

Run with the side-by-side plugin:
    pytest -p tests._checkpoint_source_differential tests/test_checkpoint_source_differential.py
Deleted together with tests/_lazy_turtle_reference.py.
"""

import os
import sys

import pytest
import torch


MODELS = {
    "llama": ("/monster/data/model/Llama-3.2-1B-Instruct", None),
    "qwen2_tied": ("/monster/data/model/Qwen2.5-0.5B-Instruct", None),
    "qwen3_moe_fused_experts": ("/monster/data/model/Qwen3-30B-A3B", 2),
}


def _plugin():
    module = sys.modules.get("tests._checkpoint_source_differential")
    if module is None:
        pytest.skip("run with -p tests._checkpoint_source_differential")
    return module


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_module_matches_the_reference(name):
    plugin = _plugin()
    path, layer_limit = MODELS[name]
    if not os.path.isdir(path):
        pytest.skip(f"{path} not available")

    from gptqmodel import GPTQModel
    from gptqmodel.quantization.config import QuantizeConfig

    before = len(plugin.MISMATCHES)
    model = GPTQModel.load(path, quantize_config=QuantizeConfig(bits=4, group_size=128, device="cpu"))
    source = model.checkpoint_source
    assert source is not None and getattr(source, "_diff_ref", None) is not None
    shell = model.model

    layers_owner = None
    for module_name, module in shell.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 1 and module_name.endswith("layers"):
            layers_owner = module_name
            break
    assert layers_owner is not None

    # Every module off the path to the decoder stack, at every level of that path,
    # plus the first decoder layers: together they cover each checkpoint family.
    parts = layers_owner.split(".")
    on_path = {".".join(parts[:i]) for i in range(len(parts) + 1)}
    targets = []
    for depth in range(len(parts)):
        parent_path = ".".join(parts[:depth])
        parent = shell.get_submodule(parent_path) if parent_path else shell
        for child_name, child in parent.named_children():
            full = f"{parent_path}.{child_name}" if parent_path else child_name
            if full not in on_path:
                targets.append((full, child))
    layers = shell.get_submodule(layers_owner)
    count = len(layers) if layer_limit is None else min(layer_limit, len(layers))
    targets += [(f"{layers_owner}.{index}", layers[index]) for index in range(count)]

    for module_path, module in targets:
        source.materialize_submodule(
            target_model=shell, target_submodule=module, device=torch.device("cpu"), module_path=module_path,
        )
        # Return the module to meta so the next side-by-side copy stays small.
        module.to_empty(device="meta")

    mismatches = plugin.MISMATCHES[before:]
    compared = sum(v for (kind, status), v in plugin.COUNTS.items() if kind.startswith("materialize_submodule"))
    assert compared >= len(targets)
    assert mismatches == [], mismatches[:5]
