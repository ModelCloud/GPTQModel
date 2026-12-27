# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare LLaVA-NeXT overview images, spatial tiles and expanded prompts."""

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ..native.clip.image_processing_clip import CLIPImageProcessor
from ..runtime import BatchFeature, ProcessorMixin
from ..runtime.image_utils import SizeDict, make_flat_list_of_images
from .geometry import feature_count, tile_grid
from .modeling import LlavaNextConfig


class LlavaNextProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer, config, image_token="<image>", chat_template=None):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer, chat_template=chat_template)
        self.config = config
        self.image_token = image_token

    @classmethod
    def load(cls, model_id_or_path, tokenizer=None, config=None, subfolder="", **kwargs):
        from ....utils.hf import load_hf_tokenizer

        root = Path(model_id_or_path) / subfolder
        if config is None:
            config = LlavaNextConfig.load(model_id_or_path, subfolder=subfolder, **kwargs)
        if tokenizer is None:
            tokenizer = load_hf_tokenizer(model_id_or_path, model_config=config, subfolder=subfolder, **kwargs)
        path = root / "processor_config.json"
        settings = json.loads(path.read_text()) if path.exists() else {}
        image_settings = settings.get("image_processor")
        if image_settings is None:
            processor = CLIPImageProcessor.load(model_id_or_path, subfolder=subfolder, **kwargs)
        else:
            processor = CLIPImageProcessor.from_dict(image_settings)
        chat_template = root / "chat_template.jinja"
        legacy_template = root / "chat_template.json"
        template = tokenizer.chat_template
        if chat_template.exists():
            template = chat_template.read_text()
        elif legacy_template.exists():
            template = json.loads(legacy_template.read_text())["chat_template"]
        return cls(processor, tokenizer, config, settings.get("image_token", "<image>"), template)

    def save(self, directory, **kwargs):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        settings = {"processor_class": type(self).__name__, "image_token": self.image_token,
                    "image_processor": self.image_processor.to_dict()}
        (root / "processor_config.json").write_text(json.dumps(settings, indent=2) + "\n")
        if self.chat_template is not None:
            (root / "chat_template.jinja").write_text(self.chat_template)
        return self.tokenizer.save(directory, **kwargs)

    def _rgb(self, image):
        return self.image_processor(
            image, do_resize=False, do_center_crop=False, do_rescale=False, do_normalize=False, return_tensors="pt"
        ).pixel_values[0]

    def _image_tiles(self, image):
        tile = self.config.vision_config.image_size
        pixels = self._rgb(image)
        size = tuple(pixels.shape[-2:])
        rows, cols = tile_grid(size, self.config.image_grid_pinpoints, tile)
        height, width = rows * tile, cols * tile
        scale = min(height / size[0], width / size[1])
        h, w = min(height, math.ceil(size[0] * scale)), min(width, math.ceil(size[1] * scale))
        resize = self.image_processor.resize
        resample = self.image_processor.resample
        view = resize(pixels, SizeDict(height=tile, width=tile), resample)
        resized = resize(pixels, SizeDict(height=h, width=w), resample)
        top, left = (height - h) // 2, (width - w) // 2
        canvas = F.pad(resized, (left, width - w - left, top, height - h - top))
        crops = [canvas[:, y:y + tile, x:x + tile] for y in range(0, height, tile) for x in range(0, width, tile)]
        values = self.image_processor([view, *crops], do_resize=False, do_center_crop=False, return_tensors="pt")
        return values.pixel_values, size, (rows, cols)

    def _tile(self, image):
        pixels, size, grid = self._image_tiles(image)
        vision = self.config.vision_config
        count = feature_count(size, grid, vision.image_size // vision.patch_size,
                              self.config.vision_feature_select_strategy == "full",
                              self.config.use_image_newline_parameter)
        return pixels, size, count

    def _image_batch(self, images):
        groups = [self._tile(image) for image in make_flat_list_of_images(images)]
        if not groups:
            return {}, []
        max_tiles = max(pixels.shape[0] for pixels, _, _ in groups)
        pixels = torch.stack([
            F.pad(value, (0, 0, 0, 0, 0, 0, 0, max_tiles - value.shape[0])) for value, _, _ in groups
        ])
        sizes = torch.tensor([size for _, size, _ in groups])
        return {"pixel_values": pixels, "image_sizes": sizes}, [length for _, _, length in groups]

    def _expand_media_tokens(self, prompts, token, counts):
        if sum(prompt.count(token) for prompt in prompts) != len(counts):
            raise ValueError(f"Each {token} input requires one placeholder")
        lengths = iter(counts)
        expanded = []
        for prompt in prompts:
            head, *tails = prompt.split(token)
            expanded.append(head + "".join(token * next(lengths) + tail for tail in tails))
        return expanded

    def __call__(self, text, images=None, videos=None, audio=None, return_tensors="pt", **kwargs):
        if videos is not None or audio is not None:
            raise ValueError("LLaVA-NeXT accepts image and text inputs")
        prompts = [text] if isinstance(text, str) else list(text)
        media, counts = ({}, []) if images is None else self._image_batch(images)
        prompts = self._expand_media_tokens(prompts, self.image_token, counts)
        options = self._merge_kwargs(self.valid_processor_kwargs, **kwargs)["text_kwargs"]
        batch = dict(self.tokenizer(prompts, return_tensors=return_tensors, **options), **media)
        return BatchFeature(batch, tensor_type=return_tensors)
