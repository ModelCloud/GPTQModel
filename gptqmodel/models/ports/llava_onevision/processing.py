# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision input preparation for single images, photo groups, and video."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ..llava_next.processing import LlavaNextProcessor
from ..runtime import BatchFeature
from ..runtime.image_utils import SizeDict, is_valid_image, make_nested_list_of_images
from ..runtime.video_processing_utils import BaseVideoProcessor
from .geometry import image_layout
from .modeling import LlavaOnevisionConfig


class LlavaOnevisionProcessor(LlavaNextProcessor):
    video_token = "<video>"

    @classmethod
    def load(cls, directory, tokenizer=None, config=None, subfolder="", **kwargs):
        if config is None:
            config = LlavaOnevisionConfig.load(directory, subfolder=subfolder, **kwargs)
        processor = super().load(directory, tokenizer=tokenizer, config=config, subfolder=subfolder, **kwargs)
        root = Path(directory) / subfolder
        path = root / "processor_config.json"
        settings = json.loads(path.read_text()) if path.exists() else {}
        processor.video_token = settings.get("video_token", "<video>")
        path = root / "video_preprocessor_config.json"
        media = json.loads(path.read_text()) if path.exists() else {}
        tile = processor.config.vision_config.image_size
        defaults = {"size": {"height": tile, "width": tile}, "do_resize": True, "do_rescale": True, "do_normalize": True,
                        "do_convert_rgb": True, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "resample": 3}
        processor.video_processor = BaseVideoProcessor.from_dict(defaults | media)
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

    def _single_view(self, image):
        pixels = self._rgb(image)
        h, w = pixels.shape[-2:]
        side = max(h, w)
        color = torch.tensor(self.image_processor.image_mean).mul(255).to(pixels)
        square = color.reshape(-1, 1, 1).expand(pixels.shape[0], side, side).clone()
        y, x = (side - h) // 2, (side - w) // 2
        square[:, y:y+h, x:x+w] = pixels
        tile = self.config.vision_config.image_size
        resized = self.image_processor.resize(square, SizeDict(height=tile, width=tile), self.image_processor.resample)
        values = self.image_processor(resized, do_resize=False, do_center_crop=False, return_tensors="pt")
        return values.pixel_values, (h, w)

    def _image_batch(self, images, patches):
        # A flat list describes independent views. Nest images to group them
        # into the same conversation and use an overview for each image.
        if isinstance(images, (list, tuple)) and images and all(is_valid_image(image) for image in images):
            images = [[image] for image in images]
        groups = make_nested_list_of_images(images)
        if not any(groups):
            raise ValueError("Supply at least one OneVision image")
        sizes, counts, tiles = [], [], []
        newline = int(self.config.use_image_newline_parameter)
        for group in groups:
            for image in group:
                if len(group) == 1:
                    pixels, size, grid = self._image_tiles(image)
                    _, _, (height, width) = image_layout(size, grid, patches, self.config.max_image_tiles)
                    count = patches ** 2 + height * (width + newline)
                else:
                    pixels, size = self._single_view(image)
                    count = patches ** 2 + newline
                sizes.append(size)
                counts.append(count)
                tiles.append(pixels)
        width = max(t.shape[0] for t in tiles)
        batch = torch.stack([F.pad(t, (0, 0, 0, 0, 0, 0, 0, width - t.shape[0])) for t in tiles])
        return {
            "pixel_values": batch,
            "image_sizes": torch.tensor(sizes),
            "batch_num_images": torch.tensor([len(group) for group in groups]),
        }, counts

    def __call__(self, text, images=None, videos=None, audio=None, return_tensors="pt", **kwargs):
        if audio is not None:
            raise ValueError("OneVision accepts images, videos and text")
        prompts = [text] if isinstance(text, str) else list(text)
        options = self._merge_kwargs(self.valid_processor_kwargs, **kwargs)
        vision = self.config.vision_config
        patches = vision.image_size // vision.patch_size
        media = {}
        for token, values in ((self.image_token, images), (self.video_token, videos)):
            counts = []
            if values is not None and token == self.image_token:
                tensors, counts = self._image_batch(values, patches)
                media.update(tensors)
            elif values is not None:
                video_kwargs = {key: val for key, val in options["videos_kwargs"].items() if key != "return_tensors"}
                batch = self.video_processor(values, return_tensors="pt", **video_kwargs).pixel_values_videos
                tokens_per_clip = batch.shape[1] * ((patches + 1) // 2) ** 2 + int(self.config.use_image_newline_parameter)
                media["pixel_values_videos"] = batch
                counts = [tokens_per_clip] * batch.shape[0]
            if sum(prompt.count(token) for prompt in prompts) != len(counts):
                raise ValueError(f"Each OneVision {token} input requires one placeholder")
            sizes = iter(counts)
            expanded = []
            for prompt in prompts:
                head, *tails = prompt.split(token)
                expanded.append(head + "".join(token * next(sizes) + tail for tail in tails))
            prompts = expanded
        return BatchFeature(dict(self.tokenizer(prompts, return_tensors=return_tensors, **options["text_kwargs"]), **media),
                            tensor_type=return_tensors)
