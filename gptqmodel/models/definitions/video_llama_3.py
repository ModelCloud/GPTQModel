# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.video_llama_3.checkpoint import checkpoint_key
from .llava_next import LlavaNextQModel


class VideoLlama3QModel(LlavaNextQModel):
    """Quantize Qwen2 language projections with image and video calibration."""
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.video_llama_3.configuration.VideoLlama3Config",
        model_class="gptqmodel.models.ports.video_llama_3.modeling.VideoLlama3ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.video_llama_3.processing.VideoLlama3Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT, MODALITY.VIDEO_TO_TEXT]
    calibration_device_modules = (*LlavaNextQModel.calibration_device_modules[:-1], "model.modality_projector")

    def finalize_input_capture_example(self, example):
        example = super().finalize_input_capture_example(example)
        # Media vectors are packed over all assets, despite input capture
        # adding a batch axis to rank-one tensors.
        for name in ("image_merge_sizes", "video_merge_sizes", "video_compression_mask"):
            if name in example:
                example[name] = example[name].reshape(-1)
        return example
