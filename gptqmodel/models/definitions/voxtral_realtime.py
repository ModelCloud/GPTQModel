# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantization of the Voxtral Realtime transcript decoder."""

from collections.abc import Mapping
from itertools import chain, islice

import torch
import torch.nn.functional as F

from gptqmodel import capabilities as caps

from ...utils.calibration import _frame_columns, _hf_dataset_types
from ..base import BaseQModel
from ..local import LocalModelLoader
from ._vlm_calibration import (
    finalize_conversation_batches,
    pop_conversation_calibration_options,
    prepare_vlm_calibration_dataset,
    processor_prepared_rows,
)


def checkpoint_key(name):
    from ..ports.voxtral_realtime.modeling import checkpoint_key as translate

    return translate(name)


class VoxtralRealtimeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.voxtral_realtime.configuration.VoxtralRealtimeConfig",
        model_class="gptqmodel.models.ports.voxtral_realtime.modeling.VoxtralRealtimeForConditionalGeneration",
        processor_class="gptqmodel.models.ports.voxtral_realtime.processing.VoxtralRealtimeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    rotary_embedding = "model.language_model.rotary_emb"
    pre_lm_head_norm_module = "model.language_model.norm"
    calibration_device_modules = (
        "model.audio_tower", "model.multi_modal_projector", "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
    )
    module_tree = [
        "model", "language_model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "delay_gate": ("gate_up_projection:!", "gate_down_projection:!"),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    def awq_fold_declarations(self, layer):
        return []

    def _prepare_processor_rows(self, rows):
        padded_rows = []
        for raw in rows:
            if not isinstance(raw, Mapping) or not {"input_ids", "input_features"} <= raw.keys():
                raise ValueError("Supply Voxtral Realtime processor tensors for calibration")
            row = dict(raw)
            length = row["input_features"].shape[-1] // self.model.config.audio_length_per_tok
            missing = length - row["input_ids"].shape[-1]
            if missing < 0:
                raise ValueError("Voxtral Realtime calibration prompt extends beyond its audio")
            # Replay the complete speech tape instead of calibrating only on the silent prefill.
            row["input_ids"] = F.pad(row["input_ids"], (0, missing), value=self.processor.stream_pad_id)
            if "attention_mask" in row:
                row["attention_mask"] = F.pad(row["attention_mask"], (0, missing), value=1)
            padded_rows.append(row)
        return padded_rows

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = _frame_columns(calibration_dataset)
        if rows is None:
            rows = calibration_dataset
        if isinstance(rows, Mapping):
            if {"input_ids", "input_features"} <= rows.keys() and torch.is_tensor(rows["input_features"]):
                rows = [rows]
        elif not isinstance(rows, (list, tuple, str, bytes)):
            # Keep dataset display formats available to the shared splitter for token rows.
            iterator = iter(rows)
            first = list(islice(iterator, 1))
            if processor_prepared_rows(first) is not None:
                rows = list(chain(first, iterator))
            elif not isinstance(rows, _hf_dataset_types()) or not callable(getattr(rows, "with_format", None)):
                # A single-pass stream cannot replay the row consumed above.
                rows = chain(first, iterator)
        prepared = processor_prepared_rows(rows)
        if prepared is not None:
            sort, minimum = pop_conversation_calibration_options(kwargs, label="voxtral_realtime")
            return finalize_conversation_batches(
                self._prepare_processor_rows(prepared),
                sort=sort,
                min_length=minimum,
                label="voxtral_realtime",
            )
        return prepare_vlm_calibration_dataset(
            self,
            rows,
            batch_size=batch_size,
            options=kwargs,
            prepare_conversations=self._prepare_processor_rows,
            label="voxtral_realtime",
        )
