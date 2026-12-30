# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .dinov2.processing import Dinov2Processor
from .native.clip.image_processing_pil_clip import CLIPImageProcessorPil


class CLIPVisionProcessor(Dinov2Processor):
    """Preserve CLIP's PIL preprocessing alongside the separately saved Tokenicer assets."""

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(CLIPImageProcessorPil.load(src, **kwargs))
