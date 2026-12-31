# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Pix2Struct's text decoder using processor-prepared image patches."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.pix2struct.checkpoint import checkpoint_key
from .t5 import T5QModel


class Pix2StructQModel(T5QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pix2struct.configuration.Pix2StructConfig",
        model_class="gptqmodel.models.ports.pix2struct.modeling.Pix2StructForConditionalGeneration",
        processor_class="gptqmodel.models.ports.pix2struct.processing.Pix2StructProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    lazy_checkpoint_aliases = ()
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_device_modules = ("encoder", "decoder.token_embedding")
    module_tree = T5QModel._gated_module_tree

    @classmethod
    def _model_module_tree(cls, model, quantize_config, detector=None):
        return cls.module_tree

    def move_input_capture_example(self, example, data_device):
        # The first two columns contain integer coordinates in a floating tensor. Only
        # the pixel payload may round to the encoder dtype, after the lookup indices split off.
        patches = example["flattened_patches"]
        example = super().move_input_capture_example(
            {key: value for key, value in example.items() if key != "flattened_patches"}, data_device,
        )
        example["flattened_patches"] = patches.to(data_device)
        return example
