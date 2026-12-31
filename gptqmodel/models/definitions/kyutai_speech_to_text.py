# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Kyutai's temporal decoder and preserve its Mimi codec."""

from collections.abc import Mapping

import torch

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.kyutai_speech_to_text.checkpoint import checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options


class KyutaiSpeechToTextQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.kyutai_speech_to_text.configuration.KyutaiSpeechToTextConfig",
        model_class="gptqmodel.models.ports.kyutai_speech_to_text.modeling.KyutaiSpeechToTextForConditionalGeneration",
        processor_class="gptqmodel.models.ports.kyutai_speech_to_text.processing.KyutaiSpeechToTextProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = True
    rotary_embedding = "model.rotary_emb"
    pre_lm_head_norm_module = "model.norm"
    calibration_device_modules = ("model.token_embedding", "model.rotary_emb", "audio_codec")

    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "mlp": ("fused_gate_up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        config = self.model.config
        batches = []
        for example in rows:
            row = dict(example)
            if "input_values" not in row:
                raise ValueError("Provide Kyutai processor waveform tensors for calibration")
            waveform = row["input_values"]
            if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3 or waveform.shape[1] != 1:
                raise ValueError("Provide Kyutai calibration waveform tensors shaped (batch, 1, samples)")
            batch, _, samples = waveform.shape
            frames = samples // config.frame_size
            if frames == 0:
                raise ValueError("Kyutai calibration requires at least one complete audio frame")
            if "input_ids" in row:
                if row["input_ids"].shape != (batch, frames):
                    raise ValueError("Kyutai teacher forcing needs one text ID per complete audio frame")
                ids = row["input_ids"]
            else:
                ids = torch.full((batch, frames), config.pad_token_id, dtype=torch.long, device=waveform.device)
                ids[:, 0] = config.bos_token_id
            batches.append({"input_values": waveform, "input_ids": ids})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="kyutai_speech_to_text")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="kyutai_speech_to_text")
