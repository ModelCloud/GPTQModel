# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared LLaVA image and video processor I/O and prompt expansion."""

import json
from pathlib import Path

from ..runtime import BatchFeature
from ..runtime.video_processing_utils import BaseVideoProcessor
from .processing import LlavaNextProcessor


class LlavaImageVideoProcessor(LlavaNextProcessor):
    video_token = "<video>"

    @classmethod
    def load(cls, model_id_or_path, tokenizer=None, config=None, subfolder="", **kwargs):
        if config is None:
            config = cls.config_class.load(model_id_or_path, subfolder=subfolder, **kwargs)
        processor = super().load(model_id_or_path, tokenizer=tokenizer, config=config, subfolder=subfolder, **kwargs)
        root = Path(model_id_or_path) / subfolder
        path = root / "processor_config.json"
        settings = json.loads(path.read_text()) if path.exists() else {}
        processor.video_token = settings.get("video_token", "<video>")
        path = root / "video_preprocessor_config.json"
        media = json.loads(path.read_text()) if path.exists() else {}
        processor.video_processor = BaseVideoProcessor.from_dict(processor._video_defaults() | media)
        return processor

    def save(self, directory, **kwargs):
        result = super().save(directory, **kwargs)
        root = Path(directory)
        path = root / "processor_config.json"
        settings = json.loads(path.read_text())
        settings["video_token"] = self.video_token
        path.write_text(json.dumps(settings, indent=2) + "\n")
        self.video_processor.save(directory)
        return result

    def __call__(self, text, images=None, videos=None, audio=None, return_tensors="pt", **kwargs):
        if audio is not None:
            raise ValueError("This processor accepts images, videos and text")
        prompts = [text] if isinstance(text, str) else list(text)
        options = self._merge_kwargs(self.valid_processor_kwargs, **kwargs)
        vision = self.config.vision_config
        patches = vision.image_size // vision.patch_size
        media = {}
        for token, values in ((self.image_token, images), (self.video_token, videos)):
            counts = []
            if values is not None and token == self.image_token:
                tensors, counts = self._image_batch(values)
                media.update(tensors)
            elif values is not None:
                video_kwargs = {key: val for key, val in options["videos_kwargs"].items() if key != "return_tensors"}
                batch = self.video_processor(values, return_tensors="pt", **video_kwargs).pixel_values_videos
                tokens_per_clip = self._video_token_count(patches, batch.shape[1])
                media["pixel_values_videos"] = batch
                counts = [tokens_per_clip] * batch.shape[0]
            prompts = self._expand_media_tokens(prompts, token, counts)
        return BatchFeature(dict(self.tokenizer(prompts, return_tensors=return_tensors, **options["text_kwargs"]), **media),
                            tensor_type=return_tensors)
