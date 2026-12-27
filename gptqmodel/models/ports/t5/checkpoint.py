# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map published T5 layer owners to native module paths."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


_ATTENTION = {"SelfAttention": "self_attn", "EncDecAttention": "cross_attn"}
_MLP = {"wi": "up", "wi_0": "gate", "wi_1": "up", "wo": "down"}


def checkpoint_key(name):
    if name in {"shared.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}:
        return "encoder.token_embedding.weight"
    parts = name.split(".")
    if len(parts) == 3 and parts[0] in {"encoder", "decoder"} and parts[1] == "final_layer_norm":
        return f"{parts[0]}.norm.{parts[2]}"
    if len(parts) < 7 or parts[0] not in {"encoder", "decoder"} or parts[1] != "block" or parts[3] != "layer":
        return canonicalize_checkpoint_key(name)
    stack, _, block, _, stage, module, *tail = parts
    prefix = f"{stack}.layers.{block}"
    if module in _ATTENTION:
        leaf, *state = tail
        return ".".join((prefix, _ATTENTION[module], "out" if leaf == "o" else leaf, *state))
    if module == "DenseReluDense" and tail[0] in _MLP:
        return ".".join((prefix, "mlp", _MLP[tail[0]], *tail[1:]))
    if module == "layer_norm":
        norm = (
            "input_layernorm" if stage == "0" else
            "cross_attn_layer_norm" if stage == "1" and stack == "decoder" else "pre_mlp_layernorm"
        )
        return ".".join((prefix, norm, *tail))
    return name
