# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

from ..detr.processing import DetrImageProcessor, DetrProcessor
from ..runtime.image_processing_backends import SizeDict, get_size_with_aspect_ratio


class MaskFormerImageProcessor(DetrImageProcessor):
    size = {"shortest_edge": 512, "longest_edge": 2048}

    def resize(self, image, size, **kwargs):
        if size.shortest_edge:
            h, w = get_size_with_aspect_ratio(image.shape[-2:], size.shortest_edge, size.longest_edge)
            size = SizeDict(height=(h + 31) // 32 * 32, width=(w + 31) // 32 * 32)
        return super().resize(image, size, **kwargs)

    def post_process_semantic_segmentation(self, outputs, target_sizes=None):
        classes = outputs.class_queries_logits.softmax(-1)[..., :-1]
        masks = outputs.masks_queries_logits.sigmoid()
        scores = torch.einsum("bqc,bqhw->bchw", classes, masks)
        if target_sizes is None:
            return list(scores.argmax(1))
        return [
            F.interpolate(score[None], size=size, mode="bilinear", align_corners=False)[0].argmax(0)
            for score, size in zip(scores, target_sizes, strict=True)
        ]


class MaskFormerProcessor(DetrProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(MaskFormerImageProcessor.load(src, **kwargs))
