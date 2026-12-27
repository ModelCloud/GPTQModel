# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bind the published Idefics2 tokenizer and image processor assets."""

from gptqmodel_torch.tokenization.legacy_llama import LlamaTokenizer

from ..native.idefics2.configuration_idefics2 import Idefics2Config
from ..native.idefics2.image_processing_pil_idefics2 import Idefics2ImageProcessorPil
from ..native.idefics2.processing_idefics2 import Idefics2Processor as NativeIdefics2Processor


class Idefics2Processor(NativeIdefics2Processor):
    @classmethod
    def load(cls, src, tokenizer=None, config=None, subfolder="", auth: str | None = None, **kwargs):
        from ..native.auto import _hub_options

        kwargs = _hub_options(auth, kwargs)
        selection = {"subfolder": subfolder, **kwargs}
        if config is None:
            config = Idefics2Config.load(src, **cls._component_options(selection))
        if tokenizer is None:
            tokenizer = LlamaTokenizer.load(src, **selection)
        settings, options = cls.get_processor_dict(src, **selection)
        image_settings = settings.get("image_processor")
        if image_settings is None:
            image_settings, _ = Idefics2ImageProcessorPil.get_image_processor_dict(src, **selection)
        image_processor = Idefics2ImageProcessorPil.from_dict(image_settings)
        template = options.get("chat_template") or settings.get("chat_template") or tokenizer.chat_template
        processor = cls(image_processor, tokenizer, config.perceiver_config.resampler_n_latents, template)
        if processor.image_token_id != config.image_token_id:
            raise ValueError("The Idefics2 tokenizer and model config disagree on the image token ID")
        return processor
