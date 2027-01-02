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

from types import SimpleNamespace

import pytest

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.module_plan import iter_variants, join_path, split_spec


ATTN_CONTAINERS = {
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
FORBIDDEN_SELF_ATTN_CONTAINERS = {"attn", "attention", "self_attention"}
# BERT/Roberta-style encoder blocks own a distinct ``self``/``output``
# decomposition instead of a single self-attention container. They are the
# only definitions allowed to keep ``attention`` (including the pre-norm
# variants whose bare ``attention`` key is the attention norm). The exception
# is narrow: the model type must be listed here and its tree must declare
# both nested ``attention.self`` and ``attention.output``.
BERT_ROBERTA_ATTN_MODEL_TYPES = frozenset({
    "altclip_text_model",
    "albert",
    "mobilebert",
    "bert",
    "bert-generation",
    "big_bird",
    "camembert",
    "chinese_clip_text_model",
    "clap_text_model",
    "data2vec-text",
    "convbert",
    "distilbert",
    "electra",
    "ernie",
    "git",
    "layoutlm",
    "layoutlmv3",
    "lxmert",
    "megatron-bert",
    "rembert",
    "roberta",
    "roberta-prelayernorm",
    "roc_bert",
    "roformer",
    "visual_bert",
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
FORBIDDEN_ATTN = {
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
            attn = in_attention or name in ATTN_CONTAINERS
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


def _violations(model_type, definition):
    tree = getattr(definition, "module_tree", None)
    if tree is None:
        return []
    found = []
    for variant in iter_variants(tree):
        nodes = list(_walk(variant, "", False, False))
        # Nested dictionaries and dotted keys describe the same runtime paths.
        paths = {path for path, *_ in nodes}
        for path, name, parent_attention, in_attention, in_ffn in nodes:
            bert_attention_exception = (
                name == "attention"
                and model_type in BERT_ROBERTA_ATTN_MODEL_TYPES
                and f"{path}.self" in paths
                and f"{path}.output" in paths
            )
            if (
                name in FORBIDDEN_SELF_ATTN_CONTAINERS
                and not parent_attention
                and not bert_attention_exception
            ):
                found.append((model_type, path, "self_attention_container"))
            elif name in {"ffn", "feed_forward", "feedforward", "mlp_block", "ff"} and "mlp" not in path.split("."):
                found.append((model_type, path, "mlp_container"))
            elif in_attention and name in FORBIDDEN_ATTN:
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


def test_split_attention_exception_is_local_to_the_listed_block():
    split = {"self": ("q", "k", "v"), "output": ("out",)}
    definition = SimpleNamespace(module_tree=[{"attention": split}])
    assert not _violations("visual_bert", definition)
    assert _violations("unlisted", definition)

    definition.module_tree = [
        [{"attention": split, "attn": ("q",)}],
        [{"attention": {"self": ("q",)}, "output": ("out",)}],
    ]
    assert _violations("visual_bert", definition) == [
        ("visual_bert", "attn", "self_attention_container"),
        ("visual_bert", "attention", "self_attention_container"),
    ]
