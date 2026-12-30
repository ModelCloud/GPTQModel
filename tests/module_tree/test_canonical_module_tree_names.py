# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every model definition must declare canonical module-tree names.

The vocabulary allows released spellings only at checkpoint ingress. A
definition's ``module_tree`` describes the registered runtime modules, so it
must use ``q``/``k``/``v``/``out``, ``gate``/``up``/``down``, the
``fused_``-prefixed fused modules, ``token_embedding``, and the canonical
norm names. Every self-attention block registers its container as
``self_attn``; ``self_attention``, ``attention``, and ``attn`` are boundary
spellings only.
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
# A self-attention block's own container is always ``self_attn``. These
# spellings may appear only at the checkpoint boundary or as a nested
# family-specific wrapper inside a canonical container, never as the block's
# self-attention container.
FORBIDDEN_SELF_ATTENTION_CONTAINERS = {"attn", "attention", "self_attention"}
# BERT/Roberta-style encoder blocks own a distinct ``self``/``output``
# decomposition instead of a single self-attention container. They are the
# only definitions allowed to keep ``attention`` (including the pre-norm
# variants whose bare ``attention`` key is the attention norm). The exception
# is narrow: the model type must be listed here and its tree must declare
# both nested ``attention.self`` and ``attention.output``.
BERT_ROBERTA_ATTENTION_MODEL_TYPES = frozenset({
    "bert",
    "bert-generation",
    "big_bird",
    "camembert",
    "data2vec-text",
    "electra",
    "ernie",
    "git",
    "megatron-bert",
    "rembert",
    "roberta",
    "roberta-prelayernorm",
    "roc_bert",
    "roformer",
    "xlm-roberta",
    "xlm-roberta-xl",
    "xmod",
})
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
    "attention_out",
    "k_proj",
    "o_proj",
    "out_proj",
    "project_k",
    "project_q",
    "project_v",
    "q_proj",
    "qkv_proj",
    "query_key_value",
    "v_proj",
}
FORBIDDEN_FFN = {"fc_in", "fc_out", "down_proj", "gate_proj", "up_proj"}
# ``c_attn`` is the GPT-2 Conv1D release spelling and remains a documented
# checkpoint-boundary exception for the GPT-2 backbone (DecisionTransformer).
FORBIDDEN_FUSED = {"W_pack", "Wqkv", "gate_up", "kv", "qk", "qkv", "wqkv"}
FORBIDDEN_ANYWHERE = {
    "embed_tokens",
    "final_layer_norm",
    "k_layernorm",
    "ln_f",
    "norm_f",
    "q_layernorm",
    "word_embeddings",
}
def _walk(node, path, in_attention, in_ffn):
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str):
                continue
            name, _flags = split_spec(key)
            child = join_path(path, "#" if name == "#" else name)
            attn = in_attention or name in ATTENTION_CONTAINERS
            ffn = in_ffn or name in FFN_CONTAINERS
            yield child, name, in_attention, attn, ffn
            yield from _walk(value, child, attn, ffn)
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
            yield child, name, in_attention, in_attention, in_ffn
            yield from _walk([], child, in_attention, in_ffn)


def _declares_bert_attn_decomposition(tree):
    names = set()
    for variant in iter_variants(tree):
        for _path, name, _parent_attention, _in_attention, _in_ffn in _walk(variant, "", False, False):
            names.add(name)
    return {"attention.self", "attention.output"} <= names


def _violations(model_type, definition):
    tree = getattr(definition, "module_tree", None)
    if tree is None:
        return []
    bert_attention_exception = (
        model_type in BERT_ROBERTA_ATTENTION_MODEL_TYPES
        and _declares_bert_attn_decomposition(tree)
    )
    found = []
    for variant in iter_variants(tree):
        for path, name, parent_attention, in_attention, in_ffn in _walk(variant, "", False, False):
            if (
                name in FORBIDDEN_SELF_ATTENTION_CONTAINERS
                and not parent_attention
                and not bert_attention_exception
            ):
                found.append((model_type, path, "self_attention_container"))
            elif name in {"ffn", "feed_forward", "feedforward", "mlp_block", "ff"} and "mlp" not in path.split("."):
                found.append((model_type, path, "mlp_container"))
            elif in_attention and name in FORBIDDEN_ATTENTION:
                found.append((model_type, path, "attention"))
            elif in_ffn and name in FORBIDDEN_FFN:
                found.append((model_type, path, "ffn"))
            elif name in FORBIDDEN_FUSED:
                found.append((model_type, path, "fused"))
            elif name in FORBIDDEN_ANYWHERE:
                found.append((model_type, path, "global"))
    return found


@pytest.mark.parametrize("model_type", sorted(MODEL_MAP))
def test_module_tree_uses_canonical_names(model_type):
    violations = _violations(model_type, MODEL_MAP[model_type])
    assert not violations, violations
