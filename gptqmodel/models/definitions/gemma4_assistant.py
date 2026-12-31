# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantization plans for Gemma 4 read-only speculative assistants."""

from collections.abc import Mapping

import torch

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options


def checkpoint_key(name):
    from ..ports.gemma4_assistant.modeling import checkpoint_key as translate

    return translate(name)


def _loader(family):
    prefix = "gptqmodel.models.ports.gemma4_assistant.modeling."
    return LocalModelLoader(
        config_class=prefix + family + "Config",
        model_class=prefix + family + "ForCausalLM",
        checkpoint_key_for_load=checkpoint_key,
    )


class Gemma4AssistantQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = _loader("Gemma4Assistant")
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    support_batch_quantize = False
    calibration_device_modules = ("pre_projection", "model.rotary_emb")
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!",),
        "mlp": ("gate:0", "up:0", "down:1"),
        "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
    }]

    @classmethod
    def get_base_modules(cls, model):
        modules = [*super().get_base_modules(model), "pre_projection", "post_projection"]
        if model.masked_embedding is not None:
            modules.append("masked_embedding")
        return modules

    def awq_fold_declarations(self, layer):
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if not {"inputs_embeds", "position_ids", "shared_kv_states"} <= row.keys() or batch_size != 1:
                raise ValueError("Calibrate each Gemma assistant example with target embeddings, positions and shared KV states")
            batch = dict(row)
            batch.setdefault("input_ids", torch.zeros(batch["inputs_embeds"].shape[:2],
                                                      device=batch["inputs_embeds"].device, dtype=torch.long))
            batches.append(batch)
        sort, minimum = pop_conversation_calibration_options(kwargs, label="gemma4_assistant")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="gemma4_assistant")


class Gemma4UnifiedAssistantQModel(Gemma4AssistantQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = _loader("Gemma4UnifiedAssistant")
