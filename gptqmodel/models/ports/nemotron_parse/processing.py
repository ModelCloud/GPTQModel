# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Center document thumbnails on a white page and tokenize decoder control tokens."""

import numpy as np
import torch
from PIL import Image

from ..runtime import BaseImageProcessor, BatchFeature, ProcessorMixin, TokenizersBackend


class NemotronParseImageProcessor(BaseImageProcessor):
    model_input_names = ["pixel_values"]

    def __init__(self, size=None, image_mean=(0.48145466, 0.4578275, 0.40821073),
                 image_std=(0.26862954, 0.26130258, 0.27577711), **kwargs):
        super().__init__(**kwargs)
        self.size = size or {"height": 2048, "width": 1664}
        self.image_mean = image_mean
        self.image_std = image_std

    def _page(self, image):
        h, w = self.size["height"], self.size["width"]
        image = image.convert("RGB")
        values = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        height = min(h, image.height)
        width = max(1, image.width * height // image.height)
        if width > w:
            width = w
            height = max(1, image.height * width // image.width)
        if (width, height) != image.size:
            values = torch.nn.functional.interpolate(
                values[None], (height, width), mode="bilinear", align_corners=False, antialias=True
            )[0]
        left, top = (w - width) // 2, (h - height) // 2
        values = torch.nn.functional.pad(values, (left, w - width - left, top, h - height - top), value=255)
        values = values.float() / 255
        return (values - torch.tensor(self.image_mean)[:, None, None]) / torch.tensor(self.image_std)[:, None, None]

    def preprocess(self, images, return_tensors="pt", **kwargs):
        if isinstance(images, Image.Image):
            images = [images]
        pages = torch.stack([self._page(image) for image in images])
        return BatchFeature(data={"pixel_values": pages}, tensor_type=return_tensors)


class NemotronParseProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)

    @classmethod
    def from_pretrained(cls, model_id_or_path, tokenizer=None, config=None, **kwargs):
        if tokenizer is None:
            tokenizer = TokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
        return cls(NemotronParseImageProcessor.from_pretrained(model_id_or_path, **kwargs), tokenizer)

    def save_pretrained(self, save_directory, **kwargs):
        files = super().save_pretrained(save_directory, **kwargs)
        self.image_processor.save_pretrained(save_directory)
        return files

    def __call__(self, images, text, return_tensors="pt", **kwargs):
        batch = self.image_processor.preprocess(images)
        tokens = self.tokenizer(text, add_special_tokens=False, return_tensors="pt", **kwargs)
        if len(batch.pixel_values) != len(tokens.input_ids):
            raise ValueError("Expected one decoder prompt per page")
        batch["decoder_input_ids"] = tokens.input_ids
        batch["decoder_attention_mask"] = tokens.attention_mask
        return BatchFeature(data=dict(batch), tensor_type=return_tensors)
