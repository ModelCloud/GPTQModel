# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from .dinov2.processing import Dinov2Processor
from .native.clip.image_processing_pil_clip import CLIPImageProcessorPil


class CLIPVisionProcessor(Dinov2Processor):
    """Preserve CLIP's PIL preprocessing alongside the separately saved Tokenicer assets."""

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(CLIPImageProcessorPil.load(src, **kwargs))


class ProjectedVisionProcessor(CLIPVisionProcessor):
    """Standalone IP-Adapter encoders ship without a processor configuration."""

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        if Path(src).is_dir() and not (Path(src) / "preprocessor_config.json").exists():
            return cls(CLIPImageProcessorPil(size=config.image_size, crop_size=config.image_size))
        return super().load(src, **kwargs)
