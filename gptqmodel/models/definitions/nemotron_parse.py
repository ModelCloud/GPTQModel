# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decoder quantization for NVIDIA Nemotron Parse releases."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader


def checkpoint_key_for_load(name):
    radio = "encoder.model_encoder.radio_model."
    if name.startswith(radio):
        name = "encoder." + name[len(radio):].removeprefix("model.").removeprefix("input_conditioner.")
        name = name.replace("patch_generator.cls_token.token", "embeddings.cls_register_token")
        name = name.replace("patch_generator.embedder", "embeddings.patch_projection")
        name = name.replace("patch_generator.pos_embed", "embeddings.position_embedding")
    if name.startswith("decoder.layers."):
        name = name.replace(".fc1.", ".mlp.up.").replace(".fc2.", ".mlp.down.")
    names = {
        "embed_tokens": "token_embedding", "layer_norm": "final_layernorm", "blocks": "layers",
        "self_attn_layer_norm": "input_layernorm", "encoder_attn_layer_norm": "cross_attn_layer_norm",
        "final_layer_norm": "post_attn_layernorm", "encoder_attn": "cross_attn",
        "q_proj": "q", "k_proj": "k", "v_proj": "v", "out_proj": "out",
        "attn": "self_attn", "proj": "out", "qkv": "fused_qkv", "fc1": "up", "fc2": "down",
        "norm1": "input_layernorm", "norm2": "post_attn_layernorm",
    }
    return ".".join(names.get(part, part) for part in name.split("."))


class NemotronParseQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.nemotron_parse.modeling.NemotronParseConfig",
        model_class="gptqmodel.models.ports.nemotron_parse.modeling.NemotronParseForConditionalGeneration",
        processor_class="gptqmodel.models.ports.nemotron_parse.processing.NemotronParseProcessor",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    modality = [MODALITY.IMAGE_TO_TEXT]
    require_trust_remote_code = False
    require_load_processor = True
    calibration_vision_module = "encoder"
    calibration_device_modules = ("encoder", "decoder.token_embedding", "decoder.layernorm_embedding")
    support_batch_quantize = False
    pre_lm_head_norm_module = "decoder.final_layernorm"
    module_tree = ["decoder", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm": ("cross_attn_layer_norm:!",),
        "cross_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "mlp": ("up:0", "down:1"),
    }]

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "encoder"]

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options

        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if "pixel_values" not in row or "decoder_input_ids" not in row or batch_size != 1:
                raise ValueError("Use Nemotron Parse processor batches with images and decoder prompts, batch_size=1")
            batch = dict(row)
            batch["input_ids"] = batch.pop("decoder_input_ids")
            if "decoder_attention_mask" in batch:
                batch["attention_mask"] = batch.pop("decoder_attention_mask")
            batches.append(batch)
        sort, minimum = pop_conversation_calibration_options(kwargs, label="nemotron_parse")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="nemotron_parse")
