# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from ..d_fine.processing import DFineImageProcessor, DFineProcessor
from ..runtime.image_transforms import center_to_corners_format, get_size_with_aspect_ratio
from ..runtime.image_utils import SizeDict


class YolosImageProcessor(DFineImageProcessor):
    size = {"shortest_edge": 512, "longest_edge": 1333}
    do_pad = True
    do_normalize = True
    default_to_square = False

    def resize(self, image, size, **kwargs):
        if size.shortest_edge:
            h, w = get_size_with_aspect_ratio(image.shape[-2:], size.shortest_edge, size.longest_edge)
            size = SizeDict(height=h - h % 16, width=w - w % 16)
        return super().resize(image, size=size, **kwargs)

    def post_process_object_detection(self, outputs, threshold=0.5, target_sizes=None):
        scores, labels = outputs.logits.softmax(-1)[..., :-1].max(-1)
        boxes = center_to_corners_format(outputs.pred_boxes)
        if target_sizes is not None:
            sizes = torch.as_tensor(target_sizes, device=boxes.device)
            if sizes.shape != (boxes.shape[0], 2):
                raise ValueError("Supply one (height, width) pair per image")
            boxes = boxes * sizes.flip(-1).repeat(1, 2).unsqueeze(1)
        results = []
        for score, label, box in zip(scores, labels, boxes, strict=True):
            keep = score > threshold
            results.append({"scores": score[keep], "labels": label[keep], "boxes": box[keep]})
        return results


class YolosProcessor(DFineProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(YolosImageProcessor.load(src, **kwargs))
