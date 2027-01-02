# Vendored from huggingface/transformers v5.26.0 (Apache-2.0) by GPT-QModel.
# Do not edit by hand except to keep it on the 5.26 ABI; see docs/transformers5-model-ports.md.
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from typing import Any

import torch

from ...runtime import (
    BaseImageProcessor,
    BatchFeature,
    ImageInput,
    TensorType,
    logging,
    make_flat_list_of_images,
    requires,
    to_pil_image,
)


def _tensor(image):
    from torchvision.transforms.functional import to_tensor

    return image if isinstance(image, torch.Tensor) else to_tensor(image)


logger = logging.get_logger(__name__)


@requires(backends=("torch", "torchvision"))
class TimmWrapperImageProcessor(BaseImageProcessor):
    """
    Image transforms for supported vision checkpoint layouts.

    Args:
        pretrained_cfg (`dict[str, Any]`):
            The configuration of the pretrained model used to resolve evaluation and
            training transforms.
        architecture (`Optional[str]`, *optional*):
            Name of the architecture of the model.
    """

    main_input_name = "pixel_values"

    def __init__(
        self,
        pretrained_cfg: dict[str, Any],
        architecture: str | None = None,
        **kwargs,
    ):
        super().__init__(architecture=architecture)

        from torchvision import transforms as T

        shape = tuple(pretrained_cfg.get("input_size", (3, 224, 224)))
        size = shape[-2:]
        crop = pretrained_cfg.get("crop_pct") or 0.875
        mode = pretrained_cfg.get("crop_mode") or "center"
        interpolation = pretrained_cfg.get("interpolation") or "bicubic"
        sampling = T.InterpolationMode(interpolation)
        mean = tuple(pretrained_cfg.get("mean") or (0.485, 0.456, 0.406))
        std = tuple(pretrained_cfg.get("std") or (0.229, 0.224, 0.225))
        self.data_config = {"input_size": shape, "interpolation": interpolation, "mean": mean, "std": std,
                                "crop_pct": crop, "crop_mode": mode}
        scale = tuple(int(x / crop) for x in size)
        if mode == "center" and size[0] == size[1]:
            scale = scale[0]
        elif mode != "squash":
            raise ValueError(f"Unsupported image crop mode {mode!r} for size {size}")
        normalize = [_tensor, T.Normalize(mean, std)]
        self.val_transforms = T.Compose([T.Resize(scale, sampling), T.CenterCrop(size), *normalize])
        self.train_transforms = T.Compose([
            T.RandomResizedCrop(size, interpolation=sampling), T.RandomHorizontalFlip(),
            T.ColorJitter(0.4, 0.4, 0.4), *normalize,
        ])

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes this instance to a Python dictionary.
        """
        output = super().to_dict()
        output.pop("train_transforms", None)
        output.pop("val_transforms", None)
        return output

    @classmethod
    def get_image_processor_dict(
        cls, src: str | os.PathLike, **kwargs
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Get the image processor dict for the model.
        """
        image_processor_filename = kwargs.pop("image_processor_filename", "config.json")
        return super().get_image_processor_dict(
            src, image_processor_filename=image_processor_filename, **kwargs
        )

    def preprocess(
        self,
        images: ImageInput,
        return_tensors: str | TensorType | None = "pt",
    ) -> BatchFeature:
        """
        Preprocess an image or batch of images.

        Args:
            images (`ImageInput`):
                Image to preprocess. Expects a single or batch of images
            return_tensors (`str` or `TensorType`, *optional*):
                The type of tensors to return.
        """
        if return_tensors != "pt":
            raise ValueError(f"return_tensors for TimmWrapperImageProcessor must be 'pt', but got {return_tensors}")

        # If the input is a torch tensor, then no conversion is needed
        # Otherwise, we need to pass in a list of PIL images
        if isinstance(images, torch.Tensor):
            images = self.val_transforms(images)
            # Add batch dimension if a single image
            images = images.unsqueeze(0) if images.ndim == 3 else images
        else:
            images = make_flat_list_of_images(images)
            images = [to_pil_image(image) for image in images]
            images = torch.stack([self.val_transforms(image) for image in images])

        return BatchFeature({"pixel_values": images}, tensor_type=return_tensors)

    def save(self, *args, **kwargs):
        # disable it to make checkpoint the same as in `timm` library.
        logger.warning_once(
            "The `save` method is disabled for TimmWrapperImageProcessor. "
            "The image processor configuration is saved directly in `config.json` when "
            "`save` is called for saving the model."
        )


__all__ = ["TimmWrapperImageProcessor"]
