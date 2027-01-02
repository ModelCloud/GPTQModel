# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize ViT encoder blocks."""

from dataclasses import replace

import numpy as np
import torch

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.vit.checkpoint import checkpoint_key


_INTERPOLATE_KEY = "interpolate_pos_encoding"


def resolve_vision_interpolation(example):
    """Resolve collated ``interpolate_pos_encoding`` flags to one batch boolean.

    Rejects mixed vectors instead of reducing them to ``False`` with ``.all()``.
    """
    flags = example.get(_INTERPOLATE_KEY)
    if flags is None:
        return None
    if isinstance(flags, (bool, np.bool_)):
        return bool(flags)
    if isinstance(flags, (torch.Tensor, np.ndarray)):
        is_tensor = isinstance(flags, torch.Tensor)
        is_bool = flags.dtype == (torch.bool if is_tensor else np.bool_)
        count = flags.numel() if is_tensor else flags.size
        if not is_bool or count == 0 or flags.ndim > 2 or (flags.ndim == 2 and 1 not in flags.shape):
            raise ValueError(f"`{_INTERPOLATE_KEY}` must be a boolean scalar or nonempty boolean vector")
        all_true = bool(flags.all())
        if bool(flags.any()) != all_true:
            raise ValueError(f"`{_INTERPOLATE_KEY}` must be uniform across the calibration batch")
        return all_true
    if isinstance(flags, (list, tuple)):
        if not flags or any(not isinstance(item, (bool, np.bool_)) for item in flags):
            raise ValueError(f"`{_INTERPOLATE_KEY}` must be a nonempty sequence of booleans")
        first = bool(flags[0])
        if any(bool(item) != first for item in flags):
            raise ValueError(f"`{_INTERPOLATE_KEY}` must be uniform across the calibration batch")
        return first
    raise ValueError(f"`{_INTERPOLATE_KEY}` must be a boolean scalar or nonempty boolean vector")


def capture_vision_tower(tower, example):
    """Forward ``example['pixel_values']`` through ``tower`` with a resolved batch interpolation flag."""
    interpolate = resolve_vision_interpolation(example)
    if interpolate is None:
        return tower(example["pixel_values"])
    return tower(example["pixel_values"], interpolate_pos_encoding=interpolate)


def with_vision_interpolation(example):
    """Return ``example`` with ``interpolate_pos_encoding`` resolved to a scalar bool without mutating input."""
    if _INTERPOLATE_KEY not in example:
        return example
    interpolate = resolve_vision_interpolation(example)
    if interpolate is None:
        return {key: value for key, value in example.items() if key != _INTERPOLATE_KEY}
    return {**example, _INTERPOLATE_KEY: interpolate}


class ViTQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vit.configuration.ViTConfig",
        model_class="gptqmodel.models.ports.vit.modeling.ViTForImageClassification",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.IMAGE_CLASSIFICATION]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("vit.embedder",)
    lm_head = "classifier"
    module_tree = ["vit", "encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]

    def awq_fold_declarations(self, layer):
        return []


class ViTMaskedQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(ViTQModel.loader, model_class="gptqmodel.models.ports.vit.masked.ViTForMaskedImageModeling")
    modality = [MODALITY.MASKED_IMAGE_MODELING]
    lm_head = "decoder.0"
