# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every model definition must declare canonical module-tree names.

The vocabulary allows released spellings only at checkpoint ingress. A
definition's ``module_tree`` describes the registered runtime modules, so it
must use ``q``/``k``/``v``/``out``, ``gate``/``up``/``down``,
``token_embedding``, and the canonical norm names. Families that still
register a released fused name (``W_pack``, ``c_attn``, ``Wqkv``) are
explicitly listed; they are the next runtime-rename targets.
"""

from __future__ import annotations

import pytest

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.module_plan import iter_variants, join_path, split_spec


ATTENTION_CONTAINERS = {
    "attn",
    "attention",
    "crossattention",
    "cross_attn",
    "encoder_attn",
    "multi_head_attention",
    "self_attention",
    "self_attn",
}
FFN_CONTAINERS = {
    "experts",
    "feed_forward",
    "ffn",
    "mlp",
    "shared_expert",
    "shared_experts",
    "shared_mlp",
}
FORBIDDEN_ATTENTION = {
    "k_proj",
    "o_proj",
    "out_proj",
    "q_proj",
    "qkv_proj",
    "query_key_value",
    "v_proj",
}
FORBIDDEN_FFN = {"down_proj", "gate_proj", "up_proj"}
FORBIDDEN_ANYWHERE = {
    "embed_tokens",
    "final_layer_norm",
    "k_layernorm",
    "ln_f",
    "norm_f",
    "q_layernorm",
    "word_embeddings",
}
# Released fused-QKV runtime names. Each entry is a follow-up runtime rename,
# not a canonical name.
RELEASED_FUSED_QKV = {"W_pack", "Wqkv", "c_attn"}


def _walk(node, path, in_attention, in_ffn):
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str):
                continue
            name, _flags = split_spec(key)
            child = join_path(path, "#" if name == "#" else name)
            attention = in_attention or name in ATTENTION_CONTAINERS
            ffn = in_ffn or name in FFN_CONTAINERS
            yield child, name, attention, ffn
            yield from _walk(value, child, attention, ffn)
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            if isinstance(item, dict):
                yield from _walk(item, path, in_attention, in_ffn)
                continue
            if not isinstance(item, str):
                continue
            name, _flags = split_spec(item)
            child = join_path(path, name)
            yield child, name, in_attention, in_ffn
            yield from _walk([], child, in_attention, in_ffn)


def _violations(model_type, definition):
    tree = getattr(definition, "module_tree", None)
    if tree is None:
        return []
    found = []
    for variant in iter_variants(tree):
        for path, name, in_attention, in_ffn in _walk(variant, "", False, False):
            if in_attention and name in FORBIDDEN_ATTENTION:
                found.append((model_type, path, "attention"))
            elif in_ffn and name in FORBIDDEN_FFN:
                found.append((model_type, path, "ffn"))
            elif name in FORBIDDEN_ANYWHERE:
                found.append((model_type, path, "global"))
    return found


@pytest.mark.parametrize("model_type", sorted(MODEL_MAP))
def test_module_tree_uses_canonical_names(model_type):
    violations = _violations(model_type, MODEL_MAP[model_type])
    assert not violations, violations


def test_released_fused_qkv_allowlist_is_explicit():
    assert RELEASED_FUSED_QKV == {"W_pack", "Wqkv", "c_attn"}
