# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare document images and decode Donut's tagged output records."""

import torch
from torch.nn import functional as F

from ...processing import save_tokenizer
from ..runtime import BatchFeature, ProcessorMixin
from ..runtime.image_processing_backends import TorchvisionBackend
from ..runtime.image_utils import SizeDict
from ..runtime.processing import ImagesKwargs
from .configuration import DonutConfig


class DonutImagesKwargs(ImagesKwargs, total=False):
    do_align_long_axis: bool
    do_thumbnail: bool


def _image_size(size):
    if isinstance(size, (tuple, list)):
        width, height = size
        return {"height": height, "width": width}
    return size


class DonutImageProcessor(TorchvisionBackend):
    valid_kwargs = DonutImagesKwargs
    do_convert_rgb = True
    do_resize = True
    do_thumbnail = True
    do_align_long_axis = False
    do_pad = True
    do_rescale = True
    do_normalize = True
    resample = 2
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]
    size = {"height": 2560, "width": 1920}
    _thumbnail_resample = None

    def __init__(self, *, size=None, **kwargs):
        super().__init__(size=_image_size(size), **kwargs)

    @classmethod
    def from_dict(cls, image_processor_dict, **kwargs):
        image_type = image_processor_dict.get("image_processor_type")
        if cls is DonutImageProcessor and (
            image_type == "NougatImageProcessor"
            or (image_type is None and image_processor_dict.get("processor_class") == "NougatProcessor")
        ):
            from ..nougat.processing import NougatImageProcessor

            return NougatImageProcessor.from_dict(image_processor_dict, **kwargs)
        return super().from_dict(image_processor_dict, **kwargs)

    def preprocess(self, images, *, size=None, return_tensors="pt", **kwargs):
        if size is not None:
            kwargs["size"] = _image_size(size)
        return super().preprocess(images, return_tensors=return_tensors, **kwargs)

    def _prepare_page(self, image, *, size, resample, resize, thumbnail, align, pad):
        canvas_h, canvas_w = size.height, size.width
        if min(canvas_h, canvas_w) < 1 or image.numel() == 0:
            raise ValueError("Donut requires a nonempty image and positive document dimensions")
        height, width = image.shape[-2:]
        if align and ((width > height and canvas_h > canvas_w) or (height > width and canvas_w > canvas_h)):
            image = image.rot90(-1, (-2, -1))
        if resize:
            image = self.resize(image, SizeDict(shortest_edge=min(canvas_h, canvas_w)), resample)
        height, width = image.shape[-2:]
        if thumbnail and (height > canvas_h or width > canvas_w):
            target_h, target_w = min(height, canvas_h), min(width, canvas_w)
            if height > width:
                target_w = max(int(width * target_h / height), 1)
            elif width > height:
                target_h = max(int(height * target_w / width), 1)
            thumbnail_resample = resample if self._thumbnail_resample is None else self._thumbnail_resample
            image = self.resize(image, SizeDict(height=target_h, width=target_w), thumbnail_resample)
        if pad:
            extra_h, extra_w = canvas_h - image.size(-2), canvas_w - image.size(-1)
            top, left = extra_h // 2, extra_w // 2
            image = F.pad(image, (left, extra_w - left, top, extra_h - top))
        return image

    def _preprocess(self, images, *, size, resample, do_resize, do_thumbnail, do_align_long_axis, do_pad,
                    do_center_crop, crop_size, do_rescale, rescale_factor, do_normalize, image_mean, image_std,
                    return_tensors, **kwargs):
        images = [
            self._prepare_page(image, size=size, resample=resample, resize=do_resize, thumbnail=do_thumbnail,
                               align=do_align_long_axis, pad=do_pad)
            for image in images
        ]
        if do_center_crop:
            images = [self.center_crop(image, crop_size) for image in images]
        pixels = [self.rescale_and_normalize(img, do_rescale, rescale_factor, do_normalize, image_mean, image_std)
                  for img in images]
        if return_tensors == "pt":
            pixels = torch.stack(pixels)
        return BatchFeature({"pixel_values": pixels}, tensor_type=return_tensors)


def _read_tagged_records(text, categories):
    rows, fields = [], {}
    while text:
        folded = text.lower()
        left = folded.find("<s_")
        if left < 0:
            break
        right = text.find(">", left + 3)
        if right < 0:
            break
        key = text[left + 3:right]
        close = f"</s_{key.lower()}>"
        end = folded.find(close, right + 1)
        if end < 0:
            text = text[right + 1:]
            continue
        content = text[right + 1:end].strip()
        if "<s_" in content.lower() and "</s_" in content.lower():
            values, _ = _read_tagged_records(content, categories)
        else:
            values = [part.strip() for part in content.split("<sep/>")]
            values = [part[1:-2] if part.startswith("<") and part.endswith("/>") and part in categories else part
                      for part in values]
        if values:
            fields[key] = values[0] if len(values) == 1 else values
        text = text[end + len(close):].lstrip()
        if text.startswith("<sep/>"):
            rows.append(fields)
            text = text.removeprefix("<sep/>")
            fields = {}
    if fields:
        rows.append(fields)
    return rows, text


class DonutProcessor(ProcessorMixin):
    model_input_names = ["pixel_values", "input_ids", "attention_mask", "labels"]

    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        from ....utils.loading import load_tokenizer
        from ..nougat.processing import NougatImageProcessor, NougatProcessor

        if tokenizer is None:
            if config is None:
                config = DonutConfig.load(src, **kwargs)
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        image_processor = DonutImageProcessor.load(src, **kwargs)
        if cls is DonutProcessor and isinstance(image_processor, NougatImageProcessor):
            return NougatProcessor(image_processor, tokenizer)
        return cls(image_processor, tokenizer)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images=None, text=None, *, add_special_tokens=None, padding=False, truncation=False,
                 max_length=None, return_tensors="pt", **image_options):
        if images is None and text is None:
            raise ValueError("Supply a document image or Donut text")
        pixels = None if images is None else self.image_processor(images, return_tensors=return_tensors, **image_options)
        if text is None:
            return pixels
        encoded = self.tokenizer(
            text, return_tensors=return_tensors, padding=padding, truncation=truncation, max_length=max_length,
            add_special_tokens=(images is None) if add_special_tokens is None else add_special_tokens,
        )
        if pixels is None:
            return encoded
        pixels.update(encoded)
        pixels["labels"] = encoded.input_ids
        return pixels

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def token2json(self, text):
        """Parse document-specific field tags from decoded text."""
        rows, remainder = _read_tagged_records(text, self.tokenizer.get_added_vocab())
        if rows:
            return rows[0] if len(rows) == 1 else rows
        return {"text_sequence": remainder}
