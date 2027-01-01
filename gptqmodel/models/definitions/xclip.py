# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.clipseg.checkpoint import checkpoint_key as clip_key
from .clip import CLIPTextQModel, text_checkpoint_key
from .vit import ViTQModel
from .vit_msn import ViTMSNQModel


def checkpoint_key(name):
    return clip_key(name.replace("vision_model.pre_layernorm.", "vision_model.pre_layrnorm."))


class XCLIPQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.xclip.modeling.XCLIPConfig",
        model_class="gptqmodel.models.ports.xclip.modeling.XCLIPModel",
        processor_class="gptqmodel.models.ports.videomae.processing.VideoMAEProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        tokenicer_options=(("pad_tokens", ("<|endoftext|>",)),),
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("vision_model.embeddings", "vision_model.pre_layrnorm")
    lm_head = "visual_projection"
    module_tree = ["vision_model", *ViTQModel.module_tree[1:-1], {
        "message_fc:!": (),
        "message_attn:!": (),
        **ViTQModel.module_tree[-1],
    }]

    def get_input_embeddings(self):
        return self.model.text_model.embeddings.token_embedding

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.encode_frames(example["pixel_values"])


def vision_checkpoint_key(name):
    return checkpoint_key("vision_model." + name.removeprefix("vision_model.")).removeprefix("vision_model.")


class XCLIPVisionQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.xclip.modeling.XCLIPVisionConfig",
        model_class="gptqmodel.models.ports.xclip.modeling.XCLIPVisionModel",
        processor_class=XCLIPQModel.loader.processor_class,
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(vision_checkpoint_key)
    calibration_device_modules = ("embeddings", "pre_layrnorm")
    module_tree = XCLIPQModel.module_tree[1:]

    def run_input_capture(self, example, use_cache, data_device):
        flags = example.get("interpolate_pos_encoding")
        interpolate = bool(flags.all()) if flags is not None else False
        return self.model(example["pixel_values"], interpolate_pos_encoding=interpolate)


class XCLIPTextQModel(CLIPTextQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.xclip.modeling.XCLIPTextConfig",
        model_class="gptqmodel.models.ports.xclip.modeling.XCLIPTextModel",
        tokenizer_class=XCLIPQModel.loader.tokenizer_class,
        tokenicer_options=XCLIPQModel.loader.tokenicer_options,
        checkpoint_key_for_load=text_checkpoint_key,
    )
