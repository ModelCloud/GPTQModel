# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A module excluded by a ``dynamic`` ``-:`` rule still reads its fold source.

The AWQ processor captures no input for an excluded module, so it is absent
from ``input_feat``. The tree-order planner used to skip a block with no
captured input entirely, losing the fact that it reads a source:

* Falcon's parallel decoder with ``mlp`` excluded folded the shared
  ``input_layernorm`` into ``query_key_value`` only; the excluded
  ``dense_h_to_4h`` then read the divided norm output uncompensated.
* With ``self_attention`` (or only ``query_key_value``) excluded, the MLP's
  ``:in=`` source was never recorded, so ``dense_h_to_4h`` was folded into
  ``self_attention.dense``, an output on the other branch.
* Qwen3-Next's AWQ tree quantizes the router ``mlp.gate``; excluding it left
  the norm folded into the experts and the router uncompensated.

An uncaptured block is now planned from its modules and merged into the group
of the source it reads, so the processor sees the missing member and does not
fold the source without it, as the fold-declaration path (Cohere, Qwen3.5)
already does. Every group the planner still emits must be output-neutral when
its scale is folded into all of its members and consumers.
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
from test_awq_scaling_groups import _foldable_groups
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.quantization.awq.quantize.scale import apply_scale
from gptqmodel.quantization.awq.utils.module import get_op_name
from gptqmodel.quantization.config import METHOD


IDS = torch.tensor([[1, 7, 4, 11, 3, 9, 5, 2]])

FALCON = {
    "vocab_size": 64,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_kv_heads": 4,
    "parallel_attn": True,
    "new_decoder_architecture": False,
    "alibi": False,
}
QWEN3_NEXT = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "max_position_embeddings": 64,
}
COHERE = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
}
QWEN3_5_TEXT = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "max_position_embeddings": 64,
}


def _tiny(model_type: str, config: dict):
    definition = MODEL_MAP[model_type]
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.json").write_text(json.dumps({"model_type": model_type, **config}), encoding="utf-8")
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


def _decoder_layer(model, index):
    for name, module in model.named_modules():
        if pcre.fullmatch(r"(.*\.)?(layers|h)\.%d" % index, name):
            return module
    raise AssertionError(f"no decoder layer {index}")


def fold_excluded_layer(model_type, config, layer_index, excluded):
    """Plan one layer with the ``excluded`` modules uncaptured, then fold every
    emitted group with a non-uniform scale into all members and consumers.

    Returns ``(groups, worst relative logits change)``.
    """

    definition, model, tree = _tiny(model_type, config)
    layer = _decoder_layer(model, layer_index)

    def forward():
        return model(input_ids=IDS, use_cache=False).logits

    reference, features = _capture(layer, forward)
    features = _quantized_features(layer, features, tree)
    dropped = [name for name in features if any(pcre.fullmatch(rule, name) for rule in excluded)]
    assert dropped, f"{model_type}: {excluded} matched no captured module"
    input_feat = {name: value for name, value in features.items() if name not in dropped}
    wrapper = _wrapper(definition, model, tree)
    nodes = wrapper.awq_get_modules_for_scaling(layer, input_feat, {})
    groups = []
    worst = 0.0
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    try:
        for node in _foldable_groups(layer, nodes):
            source = get_op_name(layer, node["prev_op"])
            targets = [get_op_name(layer, module) for module in node["layers"]]
            consumers = list(node.get("_scale_consumers") or [])
            groups.append((source, targets, consumers))
            prev = node["prev_op"]
            width = prev.weight.shape[0] if isinstance(prev, nn.Linear) else prev.weight.numel()
            scales = torch.linspace(0.55, 1.45, width, dtype=torch.float64)
            apply_scale(layer, [(source, targets, scales, None)], consumer_map={source: consumers})
            with torch.inference_mode():
                actual = forward()
            worst = max(worst, float((actual - reference).norm() / reference.norm()))
            layer.load_state_dict(snapshot)
    finally:
        layer.load_state_dict(snapshot)
    return groups, dropped, worst


CASES = [
    # Tree-order planner (awq_groups_from_tree_order = True).
    pytest.param("falcon", FALCON, 0, [r"mlp\..*"], id="falcon-mlp"),
    pytest.param("falcon", FALCON, 0, [r"self_attention\..*"], id="falcon-attention"),
    pytest.param("falcon", FALCON, 0, [r"self_attention\.query_key_value"], id="falcon-qkv"),
    pytest.param("qwen3_next", QWEN3_NEXT, 0, [r"mlp\.gate"], id="qwen3_next-router"),
    # Fold-declaration planner: already keeps the excluded reader in the group.
    pytest.param("cohere", COHERE, 0, [r"mlp\..*"], id="cohere-mlp"),
    pytest.param("qwen3_5_text", QWEN3_5_TEXT, 0, [r"linear_attn\.in_proj_z"], id="qwen3_5_text-in_proj_z"),
]


@pytest.mark.parametrize("model_type,config,layer_index,excluded", CASES)
def test_excluded_reader_never_leaves_a_fold_uncompensated(model_type, config, layer_index, excluded):
    groups, dropped, worst = fold_excluded_layer(model_type, config, layer_index, excluded)
    assert worst < TOLERANCE, f"{model_type} excluding {dropped}: a planned fold changed the logits by {worst:.3e}: {groups}"


def test_falcon_excluded_mlp_keeps_the_norm_unfolded():
    groups, dropped, _ = fold_excluded_layer("falcon", FALCON, 0, [r"mlp\..*"])
    assert dropped == ["mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]
    norm = [members for source, members, _ in groups if source == "input_layernorm"]
    # The norm group still carries the excluded MLP input, so the processor
    # finds a member without features and folds nothing into the norm.
    assert norm == [["self_attention.query_key_value", "mlp.dense_h_to_4h"]]


def test_falcon_excluded_attention_does_not_reroute_the_mlp():
    groups, _, _ = fold_excluded_layer("falcon", FALCON, 0, [r"self_attention\..*"])
    assert not any(source == "self_attention.dense" for source, _, _ in groups)
