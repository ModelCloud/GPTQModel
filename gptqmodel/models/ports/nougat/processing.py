# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare scientific document pages for Nougat optical recognition."""

from ..donut.processing import DonutImageProcessor, DonutImagesKwargs, DonutProcessor


class NougatImagesKwargs(DonutImagesKwargs, total=False):
    do_crop_margin: bool


class NougatImageProcessor(DonutImageProcessor):
    valid_kwargs = NougatImagesKwargs
    do_crop_margin = True
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]
    size = {"height": 896, "width": 672}
    _thumbnail_resample = 3  # Bicubic thumbnails after the initial resize.

    @staticmethod
    def crop_margin(image):
        from torchvision.transforms.v2.functional import rgb_to_grayscale

        if image.numel() == 0:
            return image
        gray = rgb_to_grayscale(image).squeeze(0)
        low, high = gray.aminmax()
        if low == high:
            return image

        contrast = (gray - low) / (high - low) * 255
        content = contrast < 200
        rows = content.any(dim=1).nonzero().flatten()
        columns = content.any(dim=0).nonzero().flatten()
        return image[:, rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]

    def _preprocess(self, images, *, do_crop_margin, **kwargs):
        if do_crop_margin:
            images = [self.crop_margin(image) for image in images]
        return super()._preprocess(images, **kwargs)


class NougatProcessor(DonutProcessor):
    def __call__(self, images=None, text=None, *, add_special_tokens=True, **kwargs):
        batch = super().__call__(images=images, text=text, add_special_tokens=add_special_tokens, **kwargs)
        if images is not None and text is not None:
            batch.pop("input_ids")
            batch.pop("attention_mask", None)
        return batch

    def post_process_generation(self, generation, **kwargs):
        """Format decoded page text with Tokenicer's Nougat Markdown postprocessor."""
        return self.tokenizer.post_process_generation(generation, **kwargs)
