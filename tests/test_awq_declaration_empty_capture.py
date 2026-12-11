# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""A declaration-planned MoE fold keeps its full target set when the root captured nothing.

The fold-declaration planner searches a MoE gate/up group on the root capture
when it holds rows (#4760). A seeded-but-uncaptured root (an empty tensor) is
not a usable search input: the planner used to drop the whole group, so the
norm fold was never emitted and the layer lost the AWQ scale. It also lost the
fact that the group's readers share the norm: the tracker keeps such a block
and merges it into its source's group, so the processor can fall back instead
of folding the captured siblings only (#6630).

The planner now uses the first reader that captured anything, and when none
did it keeps the node with ``inp=None`` and every declared target. The
processor's fallback check then owns the group: a group with a missing or
starved member is not folded, and a group with every member captured folds
with the same neutral scale. These tests pin both halves on a real
declaration-planned MoE (Qwen2-MoE's shared expert and Qwen3-MoE's routed
experts).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pcre
import pytest
import torch
from awq_neutrality import TOLERANCE, _capture, _quantized_features, _wrapper

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.quantization.awq.quantize.scale import apply_scale
from gptqmodel.quantization.awq.utils.module import get_op_name
from gptqmodel.quantization.config import METHOD


IDS = torch.tensor([[1, 7, 4, 11, 3, 9, 5, 2]])
NUM_EXPERTS = 4
EXPERT_TARGETS = {
    f"mlp.experts.{index}.{suffix}"
    for index in range(NUM_EXPERTS)
    for suffix in ("gate_proj", "up_proj")
}
SHARED_TARGETS = {"mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"}

CONFIG = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts": NUM_EXPERTS,
    "num_experts_per_tok": 2,
    "decoder_sparse_step": 1,
    "max_position_embeddings": 64,
}

CASES = {
    "qwen2_moe": EXPERT_TARGETS | SHARED_TARGETS,
    "qwen3_moe": EXPERT_TARGETS,
}


def _tiny(model_type: str):
    definition = MODEL_MAP[model_type]
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.json").write_text(json.dumps({"model_type": model_type, **CONFIG}), encoding="utf-8")
        loaded = definition.loader.load_config(tmp)
    torch.manual_seed(0)
    model = definition.loader.from_config(loaded).eval().double()
    _convert_model_with_defuser(definition, model, cleanup_original=False)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            # Non-unit gains, so a fold that misses a reader shows in the logits.
            if parameter.ndim == 1 and "norm" in name:
                parameter.add_(torch.linspace(-0.3, 0.3, parameter.numel(), dtype=parameter.dtype))
    tree = definition._resolve_effective_module_tree(model, SimpleNamespace(method=METHOD.AWQ))
    return definition, model, tree


def _decoder_layer(model, index: int):
    for name, module in model.named_modules():
        if pcre.fullmatch(r"(.*\.)?(layers|h)\.%d" % index, name):
            return module
    raise AssertionError(f"no decoder layer {index}")


def _layer_plan(model_type: str, *, empty_root: bool, excluded=()):
    """Return ``(layer, nodes, reference logits, forward)`` for one MoE layer."""

    definition, model, tree = _tiny(model_type)
    layer = _decoder_layer(model, 0)

    def forward():
        return model(input_ids=IDS, use_cache=False).logits

    reference, features = _capture(layer, forward)
    features = _quantized_features(layer, features, tree)
    # The processor seeds a MoE-root capture task even when the root hook never
    # runs; `synthesize_features` models that as an empty tensor.
    if empty_root:
        features["mlp"] = torch.empty(0)
    for name in excluded:
        features.pop(name, None)
    wrapper = _wrapper(definition, model, tree)
    nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})
    return layer, nodes, reference, forward


def _norm_group(layer, nodes):
    groups = [node for node in nodes if node.get("prev_op") is layer.post_attention_layernorm]
    assert len(groups) <= 1, [get_op_name(layer, node["prev_op"]) for node in nodes]
    return groups[0] if groups else None


def _targets(layer, group):
    return [get_op_name(layer, module) for module in group["layers"]]


def _fold(layer, source: str, targets, consumers, width: int):
    scales = torch.linspace(0.55, 1.45, width, dtype=torch.float64)
    apply_scale(layer, [(source, targets, scales, None)], consumer_map={source: list(consumers)})


@pytest.mark.parametrize("model_type", sorted(CASES))
def test_empty_root_keeps_the_declared_moe_fold(model_type):
    """The group survives an empty root and folds every declared reader."""

    layer, nodes, reference, forward = _layer_plan(model_type, empty_root=True)
    group = _norm_group(layer, nodes)
    assert group is not None, "the empty-root MoE gate/up fold was dropped"

    targets = _targets(layer, group)
    assert set(targets) == CASES[model_type]
    # The search input is one of the captured readers, not the empty root.
    assert group["_input_feature_name"] in targets
    assert group["_input_feature_name"] != "mlp"

    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    try:
        _fold(
            layer,
            "post_attention_layernorm",
            targets,
            group.get("_scale_consumers") or (),
            layer.post_attention_layernorm.weight.numel(),
        )
        with torch.inference_mode():
            actual = forward()
        relative = float((actual - reference).norm() / reference.norm())
        assert relative < TOLERANCE, f"{model_type}: the kept fold changed the logits by {relative:.3e}"
    finally:
        layer.load_state_dict(snapshot)


@pytest.mark.parametrize("model_type", sorted(CASES))
def test_excluded_reader_stays_in_the_group_and_only_a_full_fold_is_neutral(model_type):
    """An uncaptured reader must remain in the fold; folding around it drifts."""

    excluded = {"mlp.experts.0.gate_proj", "mlp.experts.0.up_proj"}
    layer, nodes, reference, forward = _layer_plan(model_type, empty_root=True, excluded=excluded)
    group = _norm_group(layer, nodes)
    assert group is not None, "the empty-root MoE gate/up fold was dropped"
    targets = _targets(layer, group)
    assert set(targets) == CASES[model_type]
    assert excluded <= set(targets)
    consumers = group.get("_scale_consumers") or ()
    width = layer.post_attention_layernorm.weight.numel()

    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    try:
        # The pre-#6630 failure mode: fold the norm into the captured siblings
        # only, leaving the excluded reader's input divided but uncompensated.
        captured_only = [name for name in targets if name not in excluded]
        _fold(layer, "post_attention_layernorm", captured_only, consumers, width)
        with torch.inference_mode():
            partial = forward()
        partial_relative = float((partial - reference).norm() / reference.norm())
        assert partial_relative > TOLERANCE, "the fixture cannot expose a fold that misses the excluded reader"
    finally:
        layer.load_state_dict(snapshot)

    try:
        # The group's full target set is what makes this neutral: the excluded
        # reader's weights receive the same scale as the captured readers.
        _fold(layer, "post_attention_layernorm", targets, consumers, width)
        with torch.inference_mode():
            actual = forward()
        relative = float((actual - reference).norm() / reference.norm())
        assert relative < TOLERANCE, f"{model_type}: the full fold changed the logits by {relative:.3e}"
    finally:
        layer.load_state_dict(snapshot)
