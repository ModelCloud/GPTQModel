# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

from ..dinov2.processing import Dinov2Processor
from ..runtime import BatchFeature, TorchvisionBackend


class VitPoseImageProcessor(TorchvisionBackend):
    do_resize = False
    do_rescale = True
    do_normalize = True
    rescale_factor = 1 / 255
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]

    def preprocess(self, images, boxes, *, return_tensors="pt", **kwargs):
        if not isinstance(images, (list, tuple)):
            images = list(images) if getattr(images, "ndim", 0) == 4 else [images]
        crops = []
        for image, persons in zip(images, boxes, strict=True):
            rgb = super().preprocess(image, do_rescale=False, do_normalize=False, return_tensors="pt").pixel_values
            h, w = rgb.shape[-2:]
            if min(h, w) < 2 or rgb.shape[1] != 3:
                raise ValueError("ViTPose requires RGB images of at least 2 by 2")
            for person in persons:
                x, y, width, height = map(float, person)
                if min(width, height) <= 0:
                    raise ValueError("Expected a positive COCO box")
                span = max(width * 4 / 3, height) * 1.25
                rows = torch.linspace(-0.5, 0.5, 256, device=rgb.device) * span + y + height / 2
                cols = torch.linspace(-0.5, 0.5, 192, device=rgb.device) * span * 0.75 + x + width / 2
                v, u = torch.meshgrid(rows / (h - 1) * 2 - 1, cols / (w - 1) * 2 - 1, indexing="ij")
                grid = torch.stack((u, v), -1)
                crop = F.grid_sample(rgb.float(), grid[None], align_corners=True)
                if not rgb.is_floating_point():
                    crop = crop.round()
                crops.append(crop.masked_fill((grid.abs() > 1).any(-1), 0))
        if not crops:
            raise ValueError("ViTPose requires at least one person box")
        options = self._merge_and_standardize_kwargs(**kwargs)
        pixels = self.rescale_and_normalize(
            torch.cat(crops), options["do_rescale"], options["rescale_factor"], options["do_normalize"],
            options["image_mean"], options["image_std"],
        )
        return BatchFeature({"pixel_values": pixels}, tensor_type=return_tensors)


class VitPoseProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(VitPoseImageProcessor.load(src, **kwargs))
