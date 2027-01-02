# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map published T5 layer owners to native module paths."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


_ATTN = {
    "SelfAttention": "self_attn", "SelfAttn": "self_attn", "EncDecAttention": "cross_attn",
    "LocalSelfAttention": "self_attn", "TransientGlobalSelfAttention": "self_attn",
}
_ATTN_LEAVES = {
    "o": "out", "global_input_layer_norm": "global_input_layernorm",
    "relative_attention_bias": "relative_attn_bias", "global_relative_attention_bias": "global_relative_attn_bias",
}
_MLP = {"wi": "up", "wi_0": "gate", "wi_1": "up", "wo": "down"}
_EMBEDDING_FALLBACKS = ("encoder.embed_tokens.weight", "decoder.embed_tokens.weight")
LAZY_CHECKPOINT_ALIASES = tuple(
    (r"^encoder\.token_embedding(?=\.|$)", key.removesuffix(".weight")) for key in _EMBEDDING_FALLBACKS
)


def checkpoint_key(name):
    if name == "shared.weight" or name in _EMBEDDING_FALLBACKS:
        return "encoder.token_embedding.weight"
    parts = name.split(".")
    if len(parts) == 3 and parts[0] in {"encoder", "decoder"} and parts[1] == "final_layer_norm":
        return f"{parts[0]}.norm.{parts[2]}"
    if len(parts) < 7 or parts[0] not in {"encoder", "decoder"} or parts[1] != "block" or parts[3] != "layer":
        return canonicalize_checkpoint_key(name)
    stack, _, block, _, stage, module, *tail = parts
    prefix = f"{stack}.layers.{block}"
    if module in _ATTN:
        leaf, *state = tail
        return ".".join((prefix, _ATTN[module], _ATTN_LEAVES.get(leaf, leaf), *state))
    if module == "DenseReluDense" and tail[0] in _MLP:
        return ".".join((prefix, "mlp", _MLP[tail[0]], *tail[1:]))
    if module == "layer_norm":
        norm = (
            "input_layernorm" if stage == "0" else
            "cross_attn_layer_norm" if stage == "1" and stack == "decoder" else "pre_mlp_layernorm"
        )
        return ".".join((prefix, norm, *tail))
    return name


def checkpoint_key_for_lazy_load(name):
    # The shared owner can coexist with both aliases. Register only the owner in the direct index.
    return name if name in _EMBEDDING_FALLBACKS else checkpoint_key(name)


def classification_checkpoint_key(name):
    name = name.removeprefix("transformer.")
    # Native gated T5 layers own a dense gate even inside a prefixed task checkpoint.
    if name.startswith(("encoder.layers.", "decoder.layers.")) and ".mlp.gate." in name:
        return name
    return checkpoint_key(name)


def classification_lazy_key(name):
    name = name.removeprefix("transformer.")
    return name if name in _EMBEDDING_FALLBACKS else classification_checkpoint_key(name)
