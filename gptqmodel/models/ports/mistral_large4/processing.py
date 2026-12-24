# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native image/text processor for the released Mistral-Large-4 checkpoint."""

from __future__ import annotations

from ..native.auto import NativeTokenizer
from ..native.pixtral.image_processing_pixtral import PixtralImageProcessor
from ..native.pixtral.processing_pixtral import PixtralProcessor


class MistralLarge4ImageProcessor(PixtralImageProcessor):
    patch_size = {"height": 14, "width": 14}
    size = {"longest_edge": 1540}


class MistralLarge4Processor(PixtralProcessor):
    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        chat_template=None,
        image_token: str = "[IMG]",
        image_break_token: str = "[IMG_BREAK]",
        image_end_token: str = "[IMG_END]",
        **kwargs,
    ):
        super().__init__(
            image_processor=image_processor,
            tokenizer=tokenizer,
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
            chat_template=chat_template,
            image_token=image_token,
            image_break_token=image_break_token,
            image_end_token=image_end_token,
            **kwargs,
        )

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        kwargs.pop("config", None)
        for key, loader in (
            ("image_processor", MistralLarge4ImageProcessor),
            ("tokenizer", NativeTokenizer),
        ):
            supplied = kwargs.pop(key, None)
            processor_dict[key] = (
                supplied
                if supplied is not None
                else loader.from_pretrained(pretrained_model_name_or_path, **kwargs)
            )
        return processor_dict, kwargs


__all__ = ["MistralLarge4ImageProcessor", "MistralLarge4Processor"]
