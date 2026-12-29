# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resize RGB images to patch multiples and restore depth predictions to image size."""

import torch
from torch.nn import functional as F

from ..runtime import BatchFeature, ProcessorMixin, TorchvisionBackend
from ..runtime.image_transforms import group_images_by_shape, reorder_images
from ..runtime.image_utils import PILImageResampling, SizeDict
from ..runtime.processing import ImagesKwargs


class DepthAnythingImageKwargs(ImagesKwargs, total=False):
    keep_aspect_ratio: bool
    ensure_multiple_of: int
    size_divisor: int | None


class DepthAnythingImageProcessor(TorchvisionBackend):
    valid_kwargs = DepthAnythingImageKwargs
    model_input_names = ["pixel_values"]
    resample = PILImageResampling.BICUBIC
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]
    size = {"height": 518, "width": 518}
    do_convert_rgb = True
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_pad = False
    keep_aspect_ratio = True
    ensure_multiple_of = 14
    size_divisor = None

    def _resize_target(self, shape, size, keep_aspect_ratio, multiple):
        if not size.height or not size.width or multiple < 1:
            raise ValueError("Depth Anything requires positive resize dimensions and patch multiple")
        height, width = shape
        scales = (size.height / height, size.width / width)
        if keep_aspect_ratio:
            # DPT changes the dimension whose scale is nearest to one, preferring height on ties.
            scale = min(scales, key=lambda factor: abs(factor - 1))
            scales = (scale, scale)
        target = [max(multiple, multiple * round(dim * scale / multiple)) for dim, scale in zip(shape, scales)]
        return SizeDict(height=target[0], width=target[1])

    def _preprocess(
        self, images, *, do_resize, size, resample, do_rescale, rescale_factor, do_normalize,
        image_mean, image_std, do_pad, size_divisor, disable_grouping, return_tensors,
        keep_aspect_ratio, ensure_multiple_of, do_center_crop=False, crop_size=None, **kwargs,
    ):
        if not images:
            raise ValueError("Provide at least one image for depth estimation")
        if do_pad and (size_divisor is None or size_divisor < 1):
            raise ValueError("Depth Anything padding requires a positive size_divisor")
        groups, order = group_images_by_shape(images, disable_grouping=disable_grouping)
        for shape, batch in groups.items():
            if do_resize:
                target = self._resize_target(batch.shape[-2:], size, keep_aspect_ratio, ensure_multiple_of)
                batch = self.resize(batch, target, resample=resample)
            if do_center_crop:
                batch = self.center_crop(batch, crop_size)
            batch = self.rescale_and_normalize(batch, do_rescale, rescale_factor, do_normalize, image_mean, image_std)
            if do_pad:
                pad_h, pad_w = (-dim % size_divisor for dim in batch.shape[-2:])
                batch = F.pad(batch, (pad_w // 2, (pad_w + 1) // 2, pad_h // 2, (pad_h + 1) // 2))
            groups[shape] = batch
        return BatchFeature({"pixel_values": reorder_images(groups, order)}, tensor_type=return_tensors)

    @staticmethod
    def post_process_depth_estimation(outputs, target_sizes=None):
        depths = outputs.predicted_depth
        if target_sizes is None:
            return [{"predicted_depth": depth} for depth in depths]
        if len(target_sizes) != len(depths):
            raise ValueError("Provide one target size per predicted depth map")
        if torch.is_tensor(target_sizes):
            target_sizes = target_sizes.tolist()
        return [
            {"predicted_depth": F.interpolate(depth[None, None], size=tuple(size), mode="bicubic", align_corners=False)[0, 0]}
            for depth, size in zip(depths, target_sizes, strict=True)
        ]


class DepthAnythingProcessor(ProcessorMixin):
    model_input_names = ["pixel_values"]

    def __init__(self, image_processor):
        super().__init__(image_processor=image_processor)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(DepthAnythingImageProcessor.load(src, **kwargs))

    def save(self, dst, **kwargs):
        return self.image_processor.save(dst, **kwargs)

    def __call__(self, images, *, return_tensors="pt", **kwargs):
        return self.image_processor(images, return_tensors=return_tensors, **kwargs)

    def post_process_depth_estimation(self, outputs, target_sizes=None):
        return self.image_processor.post_process_depth_estimation(outputs, target_sizes)
