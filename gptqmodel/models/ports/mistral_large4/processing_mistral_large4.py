# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Processor and image processor for Mistral Large 4."""

from __future__ import annotations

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
        if chat_template is None:
            chat_template = getattr(tokenizer, "chat_template", None)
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


__all__ = ["MistralLarge4ImageProcessor", "MistralLarge4Processor"]
