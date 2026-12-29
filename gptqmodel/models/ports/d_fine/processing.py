# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""D-FINE image preprocessing and scaled box decoding."""

import torch

from ..runtime import PILImageResampling, ProcessorMixin, TorchvisionBackend
from ..runtime.image_transforms import center_to_corners_format


class DFineImageProcessor(TorchvisionBackend):
    model_input_names = ["pixel_values"]
    default_to_square = True
    resample = PILImageResampling.BILINEAR
    size = {"height": 640, "width": 640}
    do_resize = True
    do_rescale = True
    do_normalize = False
    do_pad = False
    do_convert_rgb = True
    image_mean = (0.485, 0.456, 0.406)
    image_std = (0.229, 0.224, 0.225)

    detection_limit = None

    def post_process_object_detection(self, outputs, threshold=0.5, target_sizes=None):
        logits, boxes = outputs.logits, center_to_corners_format(outputs.pred_boxes)
        if target_sizes is not None:
            sizes = torch.as_tensor(target_sizes, device=boxes.device)
            if sizes.shape != (boxes.shape[0], 2):
                raise ValueError("D-FINE target sizes must supply one (height, width) pair per image")
            scale = sizes.flip(-1).repeat(1, 2)
            boxes = boxes * scale.unsqueeze(1)
        count = self.detection_limit or logits.shape[1]
        scores, indices = logits.sigmoid().flatten(1).topk(min(count, logits.shape[1] * logits.shape[2]), dim=1)
        labels = indices.remainder(logits.shape[-1])
        query_indices = indices.div(logits.shape[-1], rounding_mode="floor")
        boxes = boxes.gather(1, query_indices[..., None].expand(-1, -1, 4))
        results = []
        for score, label, box in zip(scores, labels, boxes, strict=True):
            selected = score > threshold
            results.append({"scores": score[selected], "labels": label[selected], "boxes": box[selected]})
        return results


class DFineProcessor(ProcessorMixin):
    model_input_names = ["pixel_values"]

    def __init__(self, image_processor):
        super().__init__(image_processor=image_processor)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(DFineImageProcessor.load(src, **kwargs))

    def save(self, dst, **kwargs):
        return self.image_processor.save(dst, **kwargs)

    def __call__(self, images, *, return_tensors="pt", **kwargs):
        return self.image_processor(images, return_tensors=return_tensors, **kwargs)

    def post_process_object_detection(self, outputs, threshold=0.5, target_sizes=None):
        return self.image_processor.post_process_object_detection(outputs, threshold, target_sizes)
