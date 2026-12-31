# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Processor and media preprocessors for Intern-S2-Mobius."""

from __future__ import annotations

import os

import torch

from ....utils.checkpoint_paths import normalize_checkpoint_subfolder, resolve_checkpoint_subfolder
from ..native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from ..native.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from ..native.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
from ..runtime import auto_docstring


class InternS2MobiusImageProcessor(Qwen2VLImageProcessor):
    """Image processor for Intern-S2-Mobius."""

    size = {"shortest_edge": 65536, "longest_edge": 16777216}
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]
    patch_size = 16
    temporal_patch_size = 2
    merge_size = 2


class InternS2MobiusVideoProcessor(Qwen3VLVideoProcessor):
    """Video processor for Intern-S2-Mobius."""

    size = {"shortest_edge": 4096, "longest_edge": 25165824}
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]
    patch_size = 16
    temporal_patch_size = 2
    merge_size = 2
    min_frames = 1
    do_sample_frames = False
    cap_pixels_per_frame = False

    def resize(self, videos, size, resample, factor, temporal_factor, **kwargs):
        # Single-frame clips still need a complete temporal patch for the
        # target's "repeat the last frame" contract before smart_resize.
        num_frames = videos.shape[1]
        if num_frames < temporal_factor:
            repeats = videos[:, -1:].expand(
                -1, temporal_factor - num_frames, *videos.shape[2:]
            )
            videos = torch.cat((videos, repeats), dim=1)
        return super().resize(
            videos=videos,
            size=size,
            resample=resample,
            factor=factor,
            temporal_factor=temporal_factor,
            **kwargs,
        )


@auto_docstring
class InternS2MobiusProcessor(Qwen3VLProcessor):
    """Multimodal processor for Intern-S2-Mobius."""

    return_mm_token_type_ids = False
    text_kwargs = {"return_token_type_ids": False}
    videos_kwargs = {"return_metadata": True}

    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None, **kwargs):
        if image_processor is None:
            image_processor = InternS2MobiusImageProcessor()
        if video_processor is None:
            video_processor = InternS2MobiusVideoProcessor()
        super().__init__(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=chat_template,
            **kwargs,
        )

    def create_mm_token_type_ids(self, input_ids):
        """Mark image pads as 1 and all other tokens (including video pads) as 0."""
        image_token_ids = {
            token_id for token_id in self.image_token_ids if token_id is not None
        }
        mm_token_type_ids = []
        for tokenizer_input in input_ids:
            ids = tokenizer_input.tolist() if hasattr(tokenizer_input, "tolist") else list(tokenizer_input)
            mm_token_type_ids.append([1 if token_id in image_token_ids else 0 for token_id in ids])
        return mm_token_type_ids

    @classmethod
    def load(
        cls,
        src,
        cache_dir=None,
        force_download=False,
        local_files_only=False,
        token=None,
        revision="main",
        *,
        subfolder="",
        **kwargs,
    ):
        """Load a processor with package-owned subprocessors.

        The local loader supplies the tokenizer and config during model
        loading. Direct calls also work from a checkpoint directory that
        stores tokenizer and processor metadata.
        """
        from .configuration_interns2_mobius import InternS2MobiusConfig
        from .tokenization_interns2_mobius import InternS1Tokenizer

        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        subfolder = normalize_checkpoint_subfolder(subfolder)
        if subfolder and os.path.isdir(src):
            src = resolve_checkpoint_subfolder(src, subfolder)
            subfolder = ""
        selection_kwargs = {
            "cache_dir": cache_dir,
            "force_download": force_download,
            "local_files_only": local_files_only,
            "token": token,
            "revision": revision,
            "subfolder": subfolder,
        }
        component_kwargs = cls._component_options(selection_kwargs)
        config = kwargs.pop("config", None)
        if config is None:
            try:
                config = InternS2MobiusConfig.load(
                    src, **component_kwargs
                )
            except OSError:
                config = None

        tokenizer = kwargs.pop("tokenizer", None)
        if tokenizer is None:
            tokenizer = InternS1Tokenizer.load(
                src, **selection_kwargs
            )

        image_processor = kwargs.pop("image_processor", None)
        if image_processor is None:
            try:
                image_processor = InternS2MobiusImageProcessor.load(
                    src, **component_kwargs
                )
            except (OSError, ValueError):
                image_processor = InternS2MobiusImageProcessor()

        video_processor = kwargs.pop("video_processor", None)
        if video_processor is None:
            try:
                video_processor = InternS2MobiusVideoProcessor.load(
                    src, **component_kwargs
                )
            except (OSError, ValueError):
                video_processor = InternS2MobiusVideoProcessor()

        chat_template = kwargs.pop("chat_template", None)
        if chat_template is None:
            template_path = os.path.join(str(src), "chat_template.jinja")
            if os.path.isfile(template_path):
                with open(template_path, encoding="utf-8") as stream:
                    chat_template = stream.read()
            else:
                chat_template = getattr(tokenizer, "chat_template", None)

        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=chat_template,
            **kwargs,
        )


__all__ = [
    "InternS2MobiusImageProcessor",
    "InternS2MobiusProcessor",
    "InternS2MobiusVideoProcessor",
]
