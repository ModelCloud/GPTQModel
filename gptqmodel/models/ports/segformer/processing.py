# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch.nn import functional as F

from ..dinov2.processing import Dinov2ImageProcessor, Dinov2Processor
from ..runtime import PILImageResampling


class SegformerImageProcessor(Dinov2ImageProcessor):
    size = {"height": 512, "width": 512}
    default_to_square = True
    resample = PILImageResampling.BILINEAR
    do_center_crop = False

    @staticmethod
    def post_process_semantic_segmentation(outputs, target_sizes=None):
        logits = outputs.logits
        if target_sizes is None:
            return list(logits.argmax(dim=1))
        if len(target_sizes) != len(logits):
            raise ValueError("Provide one target size per segmentation map")
        return [
            F.interpolate(row[None], size=tuple(size), mode="bilinear", align_corners=False)[0].argmax(dim=0)
            for row, size in zip(logits, target_sizes, strict=True)
        ]


class SegformerProcessor(Dinov2Processor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(SegformerImageProcessor.load(src, **kwargs))

    def post_process_semantic_segmentation(self, outputs, target_sizes=None):
        return self.image_processor.post_process_semantic_segmentation(outputs, target_sizes)
