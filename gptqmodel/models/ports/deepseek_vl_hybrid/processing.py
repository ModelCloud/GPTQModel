# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Image preprocessing for paired SigLIP and SAM views."""

from ..native.deepseek_vl.image_processing_deepseek_vl import DeepseekVLImageProcessor, DeepseekVLImageProcessorKwargs
from ..native.deepseek_vl.processing_deepseek_vl import DeepseekVLProcessor
from ..runtime import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, BatchFeature, PILImageResampling, SizeDict, get_size_dict


class _ImageOptions(DeepseekVLImageProcessorKwargs, total=False):
    high_res_size: dict[str, int] | int
    high_res_resample: int
    high_res_image_mean: list[float]
    high_res_image_std: list[float]


class DeepseekVLHybridImageProcessor(DeepseekVLImageProcessor):
    high_res_size = {"height": 1024, "width": 1024}
    high_res_resample = PILImageResampling.BICUBIC
    high_res_image_mean = OPENAI_CLIP_MEAN
    high_res_image_std = OPENAI_CLIP_STD
    valid_kwargs = _ImageOptions
    model_input_names = ["pixel_values", "high_res_pixel_values"]

    def _standardize_kwargs(self, high_res_size=None, **kwargs):
        options = super()._standardize_kwargs(**kwargs)
        high_res_size = self.high_res_size if high_res_size is None else high_res_size
        options["high_res_size"] = SizeDict(**get_size_dict(high_res_size))
        return options

    def _preprocess(
        self, images, do_resize, size, high_res_size, min_size, resample, high_res_resample,
        do_rescale, rescale_factor, do_normalize, image_mean, image_std, high_res_image_mean,
        high_res_image_std, return_tensors, do_pad=True, **kwargs,
    ):
        high_res_image_mean, high_res_image_std = tuple(high_res_image_mean), tuple(high_res_image_std)
        low_views, high_views = [], []
        high_background = tuple(int(channel * 255) for channel in high_res_image_mean)
        for image in images:
            high = image.unsqueeze(0)
            if do_resize:
                high = self.resize(high, high_res_size, min_size, high_res_resample)
            if do_pad:
                high = self.pad_to_square(high, high_background)
            low = self.resize(high, size, min_size, resample) if do_resize else high
            if do_pad:
                low = self.pad_to_square(low, self.background_color)
            low_views.append(self.rescale_and_normalize(
                low[0], do_rescale, rescale_factor, do_normalize, image_mean, image_std,
            ))
            high_views.append(self.rescale_and_normalize(
                high[0], do_rescale, rescale_factor, do_normalize, high_res_image_mean, high_res_image_std,
            ))
        return BatchFeature({"pixel_values": low_views, "high_res_pixel_values": high_views},
                            tensor_type=return_tensors)


class DeepseekVLHybridProcessor(DeepseekVLProcessor):
    pass
