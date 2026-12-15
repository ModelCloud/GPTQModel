# SPDX-License-Identifier: Apache-2.0
"""Prepare Hunyuan's raster-order image and video patches and newline placeholders."""

import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import SizeDict
from transformers.processing_utils import ProcessorMixin
from transformers.video_processing_utils import BaseVideoProcessor

from ..native.auto import NativeTokenizer
from ..native.hunyuan_vl.image_processing_hunyuan_vl import HunYuanVLImageProcessor
from ..native.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessorInitKwargs
from ..runtime import ProcessingKwargs


class HYV4VLImageProcessor(HunYuanVLImageProcessor):
    pass


class HYV4VLVideoProcessor(BaseVideoProcessor):
    valid_kwargs = Qwen2VLVideoProcessorInitKwargs
    model_input_names = ["pixel_values_videos", "video_grid_thw"]
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    do_sample_frames = False
    min_frames = 2
    max_frames = 1024
    fps = 2
    patch_size = 16
    merge_size = 2
    temporal_patch_size = 1
    image_mean = [0.5] * 3
    image_std = [0.5] * 3
    size = {"shortest_edge": 4096, "longest_edge": 33554432}
    max_image_size = {"longest_edge": 1024**2}

    def _preprocess(
        self,
        videos,
        size,
        patch_size=None,
        merge_size=None,
        do_resize=True,
        resample=None,
        return_tensors=None,
        **kwargs,
    ):
        patch = patch_size or self.patch_size
        merge = merge_size or self.merge_size
        options = {
            key: kwargs[key]
            for key in (
                "do_rescale",
                "rescale_factor",
                "do_normalize",
                "image_mean",
                "image_std",
            )
            if key in kwargs
        }
        processor = HYV4VLImageProcessor(patch_size=patch, merge_size=merge, do_resize=False, **options)
        factor = patch * merge
        patches, grids = [], []
        for frames in videos:
            frame_count, _, height, width = frames.shape
            if do_resize:
                # Every merged patch row ends with a newline token. Count those
                # tokens against the video budget, alongside the actual patches.
                max_area = self.max_image_size["longest_edge"]
                max_tokens = size.longest_edge // (frame_count * factor**2)
                longest = max(height, width)

                def grid(edge):
                    divisor = longest * factor
                    return max(1, height * edge // divisor), max(1, width * edge // divisor)

                low, high = 0, longest
                while low < high:
                    midpoint = (low + high + 1) // 2
                    rows, cols = grid(midpoint)
                    if rows * cols * factor**2 <= max_area and rows * (cols + 1) <= max_tokens:
                        low = midpoint
                    else:
                        high = midpoint - 1
                rows, cols = grid(low)
                output = SizeDict(height=rows * factor, width=cols * factor)
                frames = self.resize(frames, size=output, resample=resample)
            batch = processor(list(frames), return_tensors="pt")
            patches.append(batch.pixel_values)
            grids.append([frame_count, *batch.image_grid_thw[0, 1:].tolist()])
        return BatchFeature(
            {"pixel_values_videos": torch.cat(patches), "video_grid_thw": torch.tensor(grids)},
            tensor_type=return_tensors,
        )


class _ProcessorKwargs(ProcessingKwargs, total=False):
    _defaults = {"text_kwargs": {"return_mm_token_type_ids": True}}


class HYV4VLProcessor(ProcessorMixin):
    valid_processor_kwargs = _ProcessorKwargs

    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None, **kwargs):
        self.image_token = tokenizer.image_token
        self.video_token = tokenizer.video_token
        self.image_token_id = tokenizer.image_token_id
        self.video_token_id = tokenizer.video_token_id
        super().__init__(image_processor, tokenizer, video_processor, chat_template=chat_template)

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        kwargs.pop("config", None)
        for key, loader in (
            ("image_processor", HYV4VLImageProcessor),
            ("video_processor", HYV4VLVideoProcessor),
            ("tokenizer", NativeTokenizer),
        ):
            supplied = kwargs.pop(key, None)
            processor_dict[key] = (
                supplied if supplied is not None else loader.from_pretrained(pretrained_model_name_or_path, **kwargs)
            )
        return processor_dict, kwargs

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        t, h, w = image_inputs["image_grid_thw"][image_idx].tolist()
        m = self.image_processor.merge_size
        return self.image_token * (t * (h // m) * (w // m + 1))

    def replace_video_token(self, video_inputs, video_idx, **kwargs):
        t, h, w = video_inputs["video_grid_thw"][video_idx].tolist()
        m = self.video_processor.merge_size
        return self.video_token * (t * (h // m) * (w // m + 1))
