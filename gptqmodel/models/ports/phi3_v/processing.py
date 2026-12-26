# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tile PIL images and expand Phi-3 Vision's numbered image placeholders."""

import math

import numpy as np
import pcre
import torch
from PIL import Image

from ..runtime import BaseImageProcessor, BatchFeature, ProcessorMixin, TokenizersBackend


class Phi3VImageProcessor(BaseImageProcessor):
    model_input_names = ["pixel_values", "image_sizes"]

    def __init__(self, num_crops=4, image_size=336, patch_size=14,
                 image_mean=(0.48145466, 0.4578275, 0.40821073),
                 image_std=(0.26862954, 0.26130258, 0.27577711), **kwargs):
        super().__init__(**kwargs)
        if num_crops < 1 or image_size % (2 * patch_size):
            raise ValueError("Expected a positive crop budget and even patch grid")
        self.num_crops = num_crops
        self.image_size = image_size
        self.patch_size = patch_size
        self.image_mean = image_mean
        self.image_std = image_std

    def _tiles(self, image):
        image = image.convert("RGB")
        portrait = image.height > image.width
        size = self.image_size
        ratio = max(image.size) / min(image.size)
        cols = max(n for n in range(1, self.num_crops + 1) if n * math.ceil(n / ratio) <= self.num_crops)
        height = max(1, int(cols * size / ratio))
        extra = -height % size
        shape = (cols * size, height) if portrait else (height, cols * size)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        pixels = torch.nn.functional.interpolate(
            pixels[None], shape, mode="bilinear", align_corners=False, antialias=True
        )[0]
        padding = (extra // 2, extra - extra // 2)
        pixels = torch.nn.functional.pad(pixels, padding if portrait else (0, 0, *padding), value=255)
        pixels = (pixels.float() / 255 - torch.tensor(self.image_mean)[:, None, None]) / torch.tensor(
            self.image_std
        )[:, None, None]
        overview = torch.nn.functional.interpolate(
            pixels[None], (size, size), mode="bicubic", align_corners=False
        )
        local = pixels.unfold(1, size, size).unfold(2, size, size).permute(1, 2, 0, 3, 4).flatten(0, 1)
        return torch.cat((overview, local)), list(pixels.shape[1:])

    def preprocess(self, images, return_tensors="pt", **kwargs):
        if isinstance(images, Image.Image):
            images = [images]
        tiles, sizes = zip(*(self._tiles(image) for image in images))
        values = torch.nn.utils.rnn.pad_sequence(tiles, batch_first=True)
        return BatchFeature(data={"pixel_values": values, "image_sizes": torch.tensor(sizes)}, tensor_type=return_tensors)


class Phi3VProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer, chat_template=tokenizer.chat_template)

    def save_pretrained(self, save_directory, **kwargs):
        files = super().save_pretrained(save_directory, **kwargs)
        self.image_processor.save_pretrained(save_directory)
        return files

    @classmethod
    def from_pretrained(cls, model_id_or_path, tokenizer=None, config=None, **kwargs):
        if tokenizer is None:
            tokenizer = TokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
        image_processor = Phi3VImageProcessor.from_pretrained(model_id_or_path, **kwargs)
        return cls(image_processor, tokenizer)

    def __call__(self, text, images=None, return_tensors="pt", **kwargs):
        if not isinstance(text, str):
            raise ValueError("Phi-3 Vision expects one prompt per call")
        parts = pcre.split(r"<[|]image(?:_([0-9]+))?[|]>", text)
        if len(parts) == 1 and images is None:
            return self.tokenizer(text, return_tensors=return_tensors, **kwargs)
        if images is None:
            raise ValueError("Missing images for the supplied placeholders")
        data = self.image_processor.preprocess(images, return_tensors="pt")
        sizes = data["image_sizes"].tolist()
        if len(parts) != 2 * len(sizes) + 1:
            raise ValueError("Expected one placeholder per image")
        size = self.image_processor.image_size
        side = size // (2 * self.image_processor.patch_size)
        ids = self.tokenizer.encode(parts[0], **kwargs)
        for index, (height, width) in enumerate(sizes, 1):
            number = parts[2 * index - 1]
            if number and int(number) != index:
                raise ValueError("Numbered image placeholders must be in order starting at one")
            rows, cols = height // size, width // size
            count = side * rows * (side * cols + 1) + 1 + side * (side + 1)
            ids.extend([-index] * count)
            ids.extend(self.tokenizer.encode(parts[2 * index], add_special_tokens=False))
        data["input_ids"] = torch.tensor([ids])
        data["attention_mask"] = torch.ones_like(data["input_ids"])
        return BatchFeature(data=dict(data), tensor_type=return_tensors)
