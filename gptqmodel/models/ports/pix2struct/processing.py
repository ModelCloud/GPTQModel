# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare aspect-preserving image patches and optional document questions."""

import io
import math
from textwrap import fill

import torch
from torch.nn import functional as F

from ....utils.hub import cached_file
from ...processing import save_tokenizer
from ..runtime import BatchFeature, ProcessorMixin
from ..runtime.image_processing_backends import TorchvisionBackend
from ..runtime.processing import ImagesKwargs
from .configuration import Pix2StructConfig


_FONT_REPO = "ybelkada/fonts"
_FONT_REVISION = "7f29c3755a0de4c552c4b474cef01d10eb3d5e8b"


class Pix2StructImagesKwargs(ImagesKwargs, total=False):
    patch_size: dict[str, int]
    max_patches: int
    is_vqa: bool


def _question_font(font_path, font_bytes, local_files_only):
    from PIL import ImageFont

    if font_path is None:
        font_path = io.BytesIO(font_bytes) if font_bytes is not None else cached_file(
            _FONT_REPO, "Arial.TTF", revision=_FONT_REVISION, local_files_only=local_files_only, token=False,
        )
    return ImageFont.truetype(font_path, size=36, encoding="UTF-8")


def _with_question(image, question, font):
    from PIL import Image, ImageDraw
    from torchvision.transforms.v2 import functional as tvf

    text = fill(question, width=80)
    image_bytes = (image * 255).clamp(0, 255).to(torch.uint8) if image.is_floating_point() else image
    original = tvf.to_pil_image(image_bytes)
    text_bounds = ImageDraw.Draw(original).textbbox((0, 0), text, font=font)
    header = Image.new("RGB", (text_bounds[2] + 10, text_bounds[3] + 10), "white")
    ImageDraw.Draw(header).text((5, 5), text, fill="black", font=font)
    width = max(original.width, header.width)
    heights = [int(part.height * (width / part.width)) for part in (header, original)]
    combined = Image.new("RGB", (width, sum(heights)), "white")
    for part, height, top in zip((header, original), heights, (0, heights[0]), strict=True):
        combined.paste(part.resize((width, height)), (0, top))
    rendered = tvf.pil_to_tensor(combined).to(image.device)
    return rendered.float().div(255) if image.is_floating_point() else rendered


class Pix2StructImageProcessor(TorchvisionBackend):
    valid_kwargs = Pix2StructImagesKwargs
    model_input_names = ["flattened_patches", "attention_mask"]
    do_convert_rgb = True
    do_normalize = True
    patch_size = {"height": 16, "width": 16}
    max_patches = 2048
    is_vqa = False

    @staticmethod
    def _patches(image, patch_height, patch_width, max_patches, do_normalize):
        channels, height, width = image.shape
        image = image[None].contiguous().float()
        if do_normalize:
            axes = (1, 2, 3)
            divisor = image.std(dim=axes, keepdim=True, correction=int(image.numel() > 1))
            image = (image - image.mean(dim=axes, keepdim=True)) / divisor.clamp_min(image.numel() ** -0.5)
        scale = math.sqrt(max_patches * (patch_height / height) * (patch_width / width))
        rows = min(max(int(scale * height / patch_height), 1), max_patches)
        cols = min(max(int(scale * width / patch_width), 1), max_patches)
        resized = F.interpolate(image, size=(rows * patch_height, cols * patch_width),
                               mode="bilinear", align_corners=False, antialias=True)[0]
        pixels = resized.reshape(channels, rows, patch_height, cols, patch_width)
        pixels = pixels.permute(1, 3, 2, 4, 0).reshape(rows * cols, -1)
        coordinates = torch.cartesian_prod(
            torch.arange(1, rows + 1, device=image.device), torch.arange(1, cols + 1, device=image.device),
        )
        return F.pad(torch.cat((coordinates, pixels), dim=-1), (0, 0, 0, max_patches - rows * cols))

    def preprocess(self, images, *, header_text=None, return_tensors="pt", max_patches=None, patch_size=None,
                   do_normalize=None, do_convert_rgb=None, input_data_format=None, device=None, font_path=None,
                   font_bytes=None, local_files_only=False):
        max_patches = self.max_patches if max_patches is None else max_patches
        patch_size = self.patch_size if patch_size is None else patch_size
        do_convert_rgb = self.do_convert_rgb if do_convert_rgb is None else do_convert_rgb
        do_normalize = self.do_normalize if do_normalize is None else do_normalize
        patch_height, patch_width = patch_size["height"], patch_size["width"]
        if min(max_patches, patch_height, patch_width) < 1:
            raise ValueError("Pix2Struct patch count and dimensions must be positive")
        images = self._prepare_image_like_inputs(
            images, do_convert_rgb=do_convert_rgb, input_data_format=input_data_format, device=device,
        )
        if not images or any(not image.numel() for image in images):
            raise ValueError("Supply nonempty images to Pix2Struct")
        if self.is_vqa:
            questions = [header_text] * len(images) if isinstance(header_text, str) else header_text
            if questions is None or len(questions) != len(images):
                raise ValueError("Pix2Struct DocVQA requires one question per image")
            font = _question_font(font_path, font_bytes, local_files_only)
            images = [_with_question(image, question, font) for image, question in zip(images, questions, strict=True)]
        patches = [self._patches(image, patch_height, patch_width, max_patches, do_normalize) for image in images]
        masks = [rows.sum(dim=-1).ne(0) for rows in patches]
        if return_tensors == "pt":
            patches, masks = torch.stack(patches), torch.stack(masks)
        return BatchFeature({"flattened_patches": patches, "attention_mask": masks}, tensor_type=return_tensors)


class Pix2StructProcessor(ProcessorMixin):
    model_input_names = [*Pix2StructImageProcessor.model_input_names, "decoder_input_ids", "decoder_attention_mask"]

    def __init__(self, image_processor, tokenizer, *, local_files_only=False):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)
        self.local_files_only = local_files_only

    @classmethod
    def load(cls, src, tokenizer=None, config=None, **kwargs):
        from ....utils.loading import load_tokenizer

        if tokenizer is None:
            if config is None:
                config = Pix2StructConfig.load(src, **kwargs)
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        return cls(Pix2StructImageProcessor.load(src, **kwargs), tokenizer,
                   local_files_only=kwargs.get("local_files_only", False))

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images=None, text=None, *, header_text=None, padding=False, truncation=False, max_length=None,
                 add_special_tokens=None, return_tensors="pt", **image_options):
        if images is None:
            if text is None or self.image_processor.is_vqa:
                raise ValueError("Supply image inputs to Pix2Struct")
            batch = None
        else:
            image_options.setdefault("local_files_only", self.local_files_only)
            batch = self.image_processor(images, header_text=text if header_text is None else header_text,
                                         return_tensors=return_tensors, **image_options)
        if text is None or self.image_processor.is_vqa:
            return batch
        encoded = self.tokenizer(
            text, padding=padding, truncation=truncation, max_length=max_length,
            add_special_tokens=(images is None) if add_special_tokens is None else add_special_tokens,
            return_tensors=return_tensors,
        )
        if batch is None:
            return encoded
        batch["decoder_input_ids"] = encoded.input_ids
        batch["decoder_attention_mask"] = encoded.attention_mask
        return batch

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)
