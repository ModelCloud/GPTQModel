# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..dinov2.processing import Dinov2ImageProcessor, Dinov2Processor


class ConvNextImageProcessor(Dinov2ImageProcessor):
    model_input_names = ["pixel_values"]

    def __init__(self, size=224, crop_pct=0.875, crop_size=None, **kwargs):
        # The release specifies the crop size. Native saves store both resolved sizes.
        if crop_size is None:
            side = size if isinstance(size, int) else size["shortest_edge"]
            if side < 1 or not 0 < crop_pct <= 1:
                raise ValueError("Invalid ConvNeXt image size or crop fraction")
            crop_size = {"height": side, "width": side}
            if side >= 384:
                # Large ConvNeXt checkpoints resize the complete frame to a square.
                size = dict(crop_size)
                kwargs.setdefault("do_center_crop", False)
            else:
                size = {"shortest_edge": int(side / crop_pct)}
        super().__init__(size=size, crop_size=crop_size, **kwargs)


class ConvNextProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(ConvNextImageProcessor.load(src, **kwargs))
