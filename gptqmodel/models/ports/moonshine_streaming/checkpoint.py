# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize published tensor paths, including the encoder's offset norm gains."""

from ..moonshine.checkpoint import checkpoint_key as moonshine_checkpoint_key


def checkpoint_key(name):
    if name.startswith("model.encoder."):
        name = name.replace("model.encoder.final_norm.", "model.encoder.final_layernorm.", 1)
        name = name.replace("model.encoder.embedder.", "model.encoder.waveform_frontend.", 1)
        name = name.replace(".waveform_frontend.comp.", ".waveform_frontend.compression.", 1)
        name = name.replace(".waveform_frontend.linear.", ".waveform_frontend.frame_projection.", 1)
        if name.endswith(".gamma"):
            name = name.removesuffix(".gamma") + ".weight"
    elif name == "model.decoder.pos_emb.weight":
        return "model.decoder.encoder_position_embedding.weight"
    elif name == "model.decoder.proj.weight":
        return "model.decoder.encoder_projection.weight"
    return moonshine_checkpoint_key(name)
