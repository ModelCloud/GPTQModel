# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..donut.checkpoint import checkpoint_key as swin_checkpoint_key


_VISION = "model.backbone.conv_encoder.model."
_TEXT = "model.text_backbone."
_BERT_PATHS = (
    (".embeddings.word_embeddings.", ".embeddings.token_embedding."),
    (".attention.self.query.", ".attention.self.q."),
    (".attention.self.key.", ".attention.self.k."),
    (".attention.self.value.", ".attention.self.v."),
    (".attention.output.dense.", ".attention.output.out."),
    (".intermediate.dense.", ".intermediate.up."),
    (".output.dense.", ".output.down."),
)
_HEAD_PATHS = {
    "bbox_embed.0": "box_head",
    "model.input_proj_vision": "model.vision_projections",
    "model.query_position_embeddings": "model.query_embedding",
    "model.enc_output": "model.proposal_projection",
    "model.enc_output_norm": "model.proposal_layernorm",
    "model.encoder_output_bbox_embed": "model.proposal_box_head",
    "model.decoder.reference_points_head": "model.decoder.query_position_mlp",
    "model.decoder.layer_norm": "model.decoder.output_layernorm",
}
_LAYER_PATHS = {
    "encoder_attn": "cross_attn_vision",
    "encoder_attn_text": "cross_attn_text",
    "self_attn_layer_norm": "post_self_attn_layernorm",
    "encoder_attn_text_layer_norm": "post_cross_attn_text_layernorm",
    "encoder_attn_layer_norm": "post_cross_attn_vision_layernorm",
    "final_layer_norm": "post_feedforward_layernorm",
    "layer_norm_before": "post_self_attn_layernorm",
    "layer_norm_after": "post_feedforward_layernorm",
    "fc1": "mlp.up",
    "fc2": "mlp.down",
}
_FUSION_PATHS = {
    "layer_norm_text": "text_input_layernorm",
    "layer_norm_vision": "vision_input_layernorm",
    "vision_param": "vision_scale",
    "text_param": "text_scale",
    "attn.vision_proj": "cross_attn.q_vision",
    "attn.text_proj": "cross_attn.k_text",
    "attn.values_vision_proj": "cross_attn.v_vision",
    "attn.values_text_proj": "cross_attn.v_text",
    "attn.out_vision_proj": "cross_attn.out_vision",
    "attn.out_text_proj": "cross_attn.out_text",
}
_ATTN_SLOTS = {
    "query": "q", "key": "k", "value": "v", "out_proj": "out",
    "value_proj": "v", "output_proj": "out",
    "sampling_offsets": "offset_projection", "attention_weights": "weight_projection",
}


def checkpoint_key(name):
    if name.startswith(_VISION):
        tail = name.removeprefix(_VISION)
        if tail.startswith("hidden_states_norms."):
            return "model.vision_backbone.stage_norms." + tail.removeprefix("hidden_states_norms.")
        return "model.vision_backbone." + swin_checkpoint_key("encoder." + tail).removeprefix("encoder.")
    if name.startswith(_TEXT):
        for source, target in _BERT_PATHS:
            if source in name:
                return name.replace(source, target, 1)
        return name
    if name == "model.level_embed":
        return "model.level_embedding"
    for source, target in _HEAD_PATHS.items():
        if name.startswith(source + "."):
            return target + name[len(source):]
    if name.startswith(("model.encoder.layers.", "model.decoder.layers.")):
        layer, sep, tail = name.partition(".fusion_layer.")
        if sep:
            for source, target in _FUSION_PATHS.items():
                if tail == source or tail.startswith(source + "."):
                    return layer + sep + target + tail[len(source):]
            return name
        path = name.split(".")
        path = [_LAYER_PATHS.get(piece, piece) for piece in path]
        if path[-3] in ("self_attn", "cross_attn_text", "cross_attn_vision"):
            path[-2] = _ATTN_SLOTS.get(path[-2], path[-2])
        return ".".join(path)
    return name


def feature_checkpoint_key(name):
    if name.startswith("backbone.conv_encoder.model.swin.layernorm."):
        return "model.vision_backbone.final_layernorm." + name.rsplit(".", 1)[-1]
    return checkpoint_key(name if name.startswith("model.") else "model." + name)
