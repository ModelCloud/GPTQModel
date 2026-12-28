# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map the released speech and text-decoder weights to the native paths."""

from ..speech_to_text.checkpoint import fairseq_text_checkpoint_key
from ..wav2vec2_conformer.checkpoint import checkpoint_key as conformer_key


_EMBEDDING = "model.decoder.token_embedding"
LAZY_CHECKPOINT_ALIASES = (
    (r"^model\.decoder\.token_embedding(?=\.|$)", "text_decoder.embed_tokens"),
    (r"^model\.decoder\.token_embedding(?=\.|$)", "shared"),
)


def checkpoint_key(name):
    if name == "shared.weight":
        return _EMBEDDING + ".weight"
    if name.startswith("text_decoder."):
        tail = name.removeprefix("text_decoder.")
        tail = tail.replace(".ffn.fc", ".fc")
        tail = tail.replace(".ffn_layer_norm.", ".pre_mlp_layernorm.")
        tail = tail.replace(".cross_attention_layer_norm.", ".cross_attn_layer_norm.")
        tail = tail.replace(".cross_attention.", ".cross_attn.")
        return fairseq_text_checkpoint_key("model.decoder." + tail)
    if name.startswith("speech_encoder."):
        tail = conformer_key(name.removeprefix("speech_encoder."))
        tail = tail.replace("adapter.layers.", "subsampler.layers.")
        tail = tail.replace("intermediate_ffn.", "mlp.").replace("inner_layer_norm.", "final_layernorm.")
        tail = tail.replace(".intermediate_dense.", ".up.").replace(".output_dense.", ".down.")
        tail = tail.replace(".final_layer_norm.", ".final_layernorm.")
        tail = tail.replace(".ffn.", ".mlp.").replace(".ffn_layer_norm.", ".pre_mlp_layernorm.")
        return "model.encoder." + tail
    return name


def checkpoint_key_for_lazy_load(name):
    # Keep the shared fallback distinct when both released tied aliases exist.
    return name if name == "shared.weight" else checkpoint_key(name)
