# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Apply the learned pairwise reading order when decoding page regions."""

import torch

from ..d_fine.processing import DFineImageProcessor, DFineProcessor
from ..runtime import PILImageResampling
from ..runtime.image_transforms import center_to_corners_format


class PPDocLayoutV2ImageProcessor(DFineImageProcessor):
    size = {"height": 800, "width": 800}
    resample = PILImageResampling.BICUBIC
    do_normalize = True
    image_mean = (0.0, 0.0, 0.0)
    image_std = (1.0, 1.0, 1.0)

    def resize(self, image, size, resample=None, antialias=False, **kwargs):
        return super().resize(image, size, resample, antialias=antialias, **kwargs)

    def post_process_object_detection(self, outputs, threshold=0.5, target_sizes=None):
        _, queries, classes = outputs.logits.shape
        scores, candidates = outputs.logits.sigmoid().flatten(1).topk(queries, dim=1)
        regions = candidates.div(classes, rounding_mode="floor")
        labels = candidates.remainder(classes)
        boxes = center_to_corners_format(outputs.pred_boxes)
        if target_sizes is not None:
            sizes = torch.as_tensor(target_sizes, device=boxes.device)
            if sizes.shape != (boxes.shape[0], 2):
                raise ValueError("Provide one (height, width) pair per page")
            boxes = boxes * sizes.flip(-1).repeat(1, 2).unsqueeze(1)
        probability = outputs.order_logits.sigmoid()
        predecessors = probability.triu(1).sum(-2) + (1 - probability).triu(1).sum(-1)
        ranks = predecessors.argsort(stable=True).argsort(stable=True).gather(1, regions)
        boxes = boxes.gather(1, regions.unsqueeze(-1).expand(-1, -1, 4))
        results = []
        for confidence, label, box, sequence in zip(scores, labels, boxes, ranks, strict=True):
            selected = torch.where(confidence > threshold)[0]
            selected = selected[sequence[selected].argsort(stable=True)]
            results.append({"scores": confidence[selected], "labels": label[selected], "boxes": box[selected],
                            "order_seq": sequence[selected]})
        return results


class PPDocLayoutV2Processor(DFineProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(PPDocLayoutV2ImageProcessor.load(src, **kwargs))
