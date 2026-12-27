# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pair the shared image tiler with the Idefics3 prompt layout."""

from itertools import accumulate

from ..native.smolvlm.image_processing_pil_smolvlm import SmolVLMImageProcessorPil
from ..native.smolvlm.processing_smolvlm import get_image_prompt_string
from ..runtime.image_utils import make_nested_list_of_images
from ..runtime.processor_mixin import ProcessorMixin
from .configuration import Idefics3Config


class Idefics3ImageProcessor(SmolVLMImageProcessorPil):
    return_row_col_info = True


class Idefics3Processor(ProcessorMixin):
    image_token = "<image>"
    image_boundary_token = "<fake_token_around_image>"
    global_image_tag = "<global-img>"
    unused_input_names = ("rows", "cols")

    def __init__(self, image_processor, tokenizer, image_seq_len=169, chat_template=None):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer, chat_template=chat_template)
        self.image_seq_len = image_seq_len
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)

    @classmethod
    def load(cls, src, tokenizer=None, config=None, subfolder="", auth: str | None = None, **kwargs):
        from ....utils.hf import load_hf_tokenizer
        from ..native.auto import _hub_options

        kwargs = _hub_options(auth, kwargs)

        if config is None:
            config = Idefics3Config.load(src, subfolder=subfolder, **cls._component_options(kwargs))
        if tokenizer is None:
            tokenizer = load_hf_tokenizer(src, model_config=config, subfolder=subfolder, **kwargs)
        settings, options = cls.get_processor_dict(src, subfolder=subfolder, **kwargs)
        image_settings = settings.get("image_processor")
        if image_settings is None:
            image_settings, _ = Idefics3ImageProcessor.get_image_processor_dict(src, subfolder=subfolder, **kwargs)
        image_settings.setdefault("max_image_size", {"longest_edge": config.vision_config.image_size})
        processor = Idefics3ImageProcessor.from_dict(image_settings)
        template = options.get("chat_template") or settings.get("chat_template") or tokenizer.chat_template
        result = cls(processor, tokenizer, config.image_sequence_length, template)
        if result.image_token_id != config.image_token_id:
            raise ValueError("The Idefics3 tokenizer and model config disagree on the image token ID")
        return result

    def prepare_inputs_layout(self, images=None, text=None, videos=None, audio=None, **kwargs):
        if videos is not None or audio is not None:
            raise ValueError("Idefics3 accepts text and images")
        images, text, videos, audio = super().prepare_inputs_layout(images, text, videos, audio, **kwargs)
        if images is not None:
            nested = isinstance(images, (list, tuple)) and all(isinstance(row, (list, tuple)) for row in images)
            groups = make_nested_list_of_images(images)
            if not nested and text is not None:
                values = groups[0]
                bounds = tuple(accumulate((prompt.count(self.image_token) for prompt in text), initial=0))
                if bounds[-1] != len(values):
                    raise ValueError("Each Idefics3 image requires one placeholder")
                groups = [values[start:end] for start, end in zip(bounds, bounds[1:])]
            images = groups if any(groups) else None
        return images, text, videos, audio

    def validate_inputs(self, images=None, text=None, videos=None, audio=None, **kwargs):
        super().validate_inputs(images=images, text=text, videos=videos, audio=audio, **kwargs)
        if images is not None and text is not None:
            if [len(row) for row in images] != [prompt.count(self.image_token) for prompt in text]:
                raise ValueError("Idefics3 image counts must match placeholders in each prompt")

    def _process_images(self, images, **kwargs):
        kwargs["return_row_col_info"] = True
        return super()._process_images(images, **kwargs)

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        rows = [count for group in image_inputs["rows"] for count in group]
        cols = [count for group in image_inputs["cols"] for count in group]
        return get_image_prompt_string(
            rows[image_idx], cols[image_idx], self.image_seq_len,
            self.image_boundary_token, self.image_token, self.global_image_tag,
        )
