# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map D-FINE's published paths at checkpoint ingress."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..pp_ocrv5_server_rec.checkpoint import checkpoint_key as hgnet_key


def checkpoint_key(name):
    if name.startswith("model.backbone.model."):
        tail = name.removeprefix("model.backbone.model.")
        return hgnet_key(f"model.backbone.{tail}").replace("feature_extractor.", "model.backbone.", 1)

    if name.startswith(("model.encoder.encoder.0.layers.", "model.encoder.aifi.0.layers.")):
        name = name.replace("model.encoder.encoder.0.layers.", "model.encoder.layers.", 1)
        name = name.replace("model.encoder.aifi.0.layers.", "model.encoder.layers.", 1)
    if name.startswith(("model.encoder.layers.", "model.decoder.layers.")):
        for source, target in (
            (".encoder_attn.", ".cross_attn."),
            (".cross_attn.attention_weights.", ".cross_attn.sampling_weights."),
            (".self_attn_layer_norm.", ".input_layernorm."),
            (".final_layer_norm.", ".pre_mlp_layernorm."),
            (".self_attn.o_proj.", ".self_attn.out."),
            (".mlp.layers.0.", ".mlp.up."),
            (".mlp.layers.1.", ".mlp.down."),
            (".fc1.", ".mlp.up."),
            (".fc2.", ".mlp.down."),
        ):
            name = name.replace(source, target)
    return canonicalize_checkpoint_key(name)


def feature_key(name):
    return checkpoint_key("model." + name.removeprefix("model."))
