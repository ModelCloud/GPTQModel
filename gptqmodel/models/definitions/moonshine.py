# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Moonshine's text decoder with waveform calibration."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.moonshine.checkpoint import checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options


class MoonshineQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.moonshine.configuration.MoonshineConfig",
        model_class="gptqmodel.models.ports.moonshine.modeling.MoonshineForConditionalGeneration",
        processor_class="gptqmodel.models.ports.moonshine.processing.MoonshineProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    require_load_processor = True
    calibration_device_modules = ("model.encoder", "model.decoder.token_embedding", "model.decoder.rotary_emb")
    pre_lm_head_norm_module = "model.decoder.final_layernorm"
    support_batch_quantize = False
    CAPTURE_DERIVE_POSITION_IDS = False
    module_tree = ["model", "decoder", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm": ("cross_attn_layer_norm:!",),
        "cross_attn": ("q:0", "k:0", "v:0", "out:1"),
        "pre_mlp_layernorm": ("pre_mlp_layernorm:!",),
        "mlp": ("fused_gate_up:0", "down:1"),
    }]

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "model.encoder"]

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        # The decoder query and encoder-memory projections have separate inputs.
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        audio_key = self.model.main_input_name
        model_type = self.model.config.model_type
        batches = []
        for row in rows:
            if audio_key not in row or batch_size != 1 or row[audio_key].shape[0] != 1:
                raise ValueError(f"Use one {audio_key} input per calibration row with batch_size=1")
            batch = dict(row)
            decoder_ids = batch.pop("decoder_input_ids", None)
            labels = batch.pop("labels", None)
            if decoder_ids is None and labels is not None:
                decoder_ids = self.model.prepare_decoder_input_ids_from_labels(labels)
            if decoder_ids is None or decoder_ids.shape[0] != 1:
                raise ValueError(f"Each {model_type} calibration row requires a decoder sequence or transcript labels")
            batch["input_ids"] = decoder_ids
            batches.append(batch)
        sort, minimum = pop_conversation_calibration_options(kwargs, label=model_type)
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label=model_type)
