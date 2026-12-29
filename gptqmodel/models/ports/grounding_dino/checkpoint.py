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
_ATTENTION_SLOTS = {
    "query": "q", "key": "k", "value": "v", "out_proj": "out",
    "value_proj": "value", "output_proj": "out",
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
    if name.startswith("bbox_embed.0."):
        return "box_head." + name.removeprefix("bbox_embed.0.")
    if name.startswith(("model.encoder.layers.", "model.decoder.layers.")):
        name = name.replace(".encoder_attn.", ".cross_attn_vision.").replace(
            ".encoder_attn_text.", ".cross_attn_text.",
        ).replace(".fc1.", ".mlp.up.").replace(".fc2.", ".mlp.down.")
        path = name.split(".")
        if path[-3] in ("self_attn", "cross_attn_text", "cross_attn_vision"):
            slot = path[-2]
            # Native deformable attention already uses the name value.
            deformable = path[-3] == "cross_attn_vision" or "deformable_layer" in path
            if slot != "value" or not deformable:
                path[-2] = _ATTENTION_SLOTS.get(slot, slot)
        return ".".join(path)
    return name
