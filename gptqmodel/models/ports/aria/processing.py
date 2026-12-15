# SPDX-License-Identifier: Apache-2.0
import torch
from torch.nn import functional as F
from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_processing_utils import BatchFeature, get_patch_output_size, select_best_resolution
from transformers.image_transforms import divide_to_patches
from transformers.image_utils import SizeDict
from transformers.processing_utils import ImagesKwargs, ProcessorMixin

from ..native.auto import NativeTokenizer
from ..runtime import ChannelDimension, PILImageResampling


class _ImageKwargs(ImagesKwargs, total=False):
    max_image_size: int
    min_image_size: int
    split_image: bool
    split_resolutions: list


class AriaImageProcessor(TorchvisionBackend):
    valid_kwargs = _ImageKwargs
    model_input_names = ["pixel_values", "pixel_mask"]
    max_image_size = 980
    min_image_size = 336
    split_image = False
    split_resolutions = (
        [[490, width] for width in range(980, 3921, 490)]
        + [[980, 1960], [980, 1470], [980, 980], [980, 490], [1470, 490], [1470, 980], [1960, 490], [1960, 980]]
        + [[height, 490] for height in range(2450, 3921, 490)]
    )
    resample = PILImageResampling.BICUBIC
    do_convert_rgb = True
    do_normalize = True
    do_rescale = True
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)

    def _tiles(self, image, edge, resolutions, resample):
        target = select_best_resolution(tuple(image.shape[-2:]), resolutions)
        h, w = get_patch_output_size(image, target, ChannelDimension.FIRST)
        image = self.resize(image, SizeDict(height=h, width=w), resample)
        dy, dx = target[0] - h, target[1] - w
        canvas = F.pad(image, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
        return divide_to_patches(canvas, edge)

    def _preprocess(
        self,
        images,
        max_image_size,
        min_image_size,
        split_image,
        split_resolutions,
        resample,
        do_rescale,
        rescale_factor,
        do_normalize,
        image_mean,
        image_std,
        return_tensors=None,
        **kwargs,
    ):
        pixels, masks, counts = [], [], []
        edge = max_image_size
        for image in images:
            crops = self._tiles(image, edge, split_resolutions, resample) if split_image else [image]
            counts.append(len(crops))
            for crop in crops:
                original_h, original_w = crop.shape[-2:]
                if original_h >= original_w:
                    h = edge
                    w = min(edge, max(min_image_size, original_w * edge // original_h))
                else:
                    w = edge
                    h = min(edge, max(min_image_size, original_h * edge // original_w))
                crop = self.resize(crop, SizeDict(height=h, width=w), resample)
                crop = F.pad(crop, (0, edge - w, 0, edge - h))
                mask = torch.zeros((edge, edge), device=crop.device, dtype=torch.bool)
                mask[:h, :w] = True
                pixels.append(crop)
                masks.append(mask)
        batch = self.rescale_and_normalize(
            torch.stack(pixels), do_rescale, rescale_factor, do_normalize, image_mean, image_std
        )
        return BatchFeature(
            {"pixel_values": batch, "pixel_mask": torch.stack(masks), "num_crops": max(counts), "crop_counts": counts},
            tensor_type=return_tensors,
        )


class AriaProcessor(ProcessorMixin):
    unused_input_names = ["num_crops", "crop_counts"]

    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, size_conversion=None):
        self.size_conversion = {int(k): int(v) for k, v in (size_conversion or {490: 128, 980: 256}).items()}
        self.image_token = tokenizer.image_token
        self.image_token_id = tokenizer.image_token_id
        super().__init__(image_processor, tokenizer, chat_template=chat_template)

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        kwargs.pop("config", None)
        for key, loader in (("image_processor", AriaImageProcessor), ("tokenizer", NativeTokenizer)):
            value = kwargs.pop(key, None)
            processor_dict[key] = (
                value if value is not None else loader.from_pretrained(pretrained_model_name_or_path, **kwargs)
            )
        return processor_dict, kwargs

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        size = image_inputs["pixel_values"].shape[-1]
        return self.image_token * (self.size_conversion[size] * int(image_inputs["crop_counts"][image_idx]))
