# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from ..runtime import ProcessorMixin
from ..runtime.constants import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
from ..runtime.image_transforms import center_to_corners_format
from ..runtime.image_utils import PILImageResampling
from ..vit.processing import ViTImageProcessor, ViTProcessor
from .configuration import OwlViTConfig


class OwlViTImageProcessor(ViTImageProcessor):
    resample = PILImageResampling.BICUBIC
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    size = {"height": 768, "width": 768}

    def _scale_sizes(self, sizes):
        return sizes

    def post_process_image_guided_detection(self, outputs, threshold=0.0, nms_threshold=0.3, target_sizes=None):
        """Return surviving boxes in patch order with per-image display scores."""
        from torchvision.ops import nms

        boxes = center_to_corners_format(outputs.target_pred_boxes.float())
        if target_sizes is not None:
            sizes = torch.as_tensor(target_sizes, device=boxes.device)
            if sizes.shape != (boxes.size(0), 2):
                raise ValueError("Supply one (height, width) pair per image")
            boxes = boxes * self._scale_sizes(sizes).flip(1).repeat(1, 2)[:, None]

        detections = []
        probabilities = outputs.logits.float().amax(-1).sigmoid()
        for scores, coords in zip(probabilities, boxes, strict=True):
            # Exemplar scores map the range from ten percent of the peak to the peak to [0, 1].
            peak = scores.amax().clamp_min(1e-6)
            display = ((scores / peak - 0.1) / 0.9).clamp(0, 1)
            keep = (scores >= threshold) & (display > 0)
            if nms_threshold < 1:
                # Preserve torch sort order for tied patch scores.
                order = scores.argsort(descending=True)
                ranks = torch.arange(scores.numel(), 0, -1, device=scores.device, dtype=coords.dtype)
                survivors = order[nms(coords[order], ranks, nms_threshold)]
                keep &= torch.zeros_like(keep).scatter_(0, survivors, True)
            detections.append({"scores": display[keep], "labels": None, "boxes": coords[keep]})
        return detections

    def post_process_object_detection(self, outputs, threshold=0.1, target_sizes=None):
        logits, labels = outputs.logits.max(dim=-1)
        boxes = center_to_corners_format(outputs.pred_boxes.float())
        if target_sizes is not None:
            sizes = torch.as_tensor(target_sizes, device=boxes.device)
            if sizes.shape != (boxes.size(0), 2):
                raise ValueError("Supply one (height, width) pair per image")
            boxes = boxes * self._scale_sizes(sizes).flip(1).repeat(1, 2)[:, None]
        detections = []
        for scores, indices, coords in zip(logits.sigmoid(), labels, boxes, strict=True):
            keep = scores > threshold
            detections.append({"scores": scores[keep], "labels": indices[keep], "boxes": coords[keep]})
        return detections


class OwlViTProcessor(ProcessorMixin):
    model_input_names = ["pixel_values", "input_ids", "attention_mask"]
    image_processor_class = OwlViTImageProcessor
    config_class = OwlViTConfig

    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        from ....utils.loading import load_tokenizer

        if tokenizer is None:
            config = cls.config_class.load(src, **kwargs) if config is None else config
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        return cls(cls.image_processor_class.load(src, **kwargs), tokenizer)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return self.tokenizer.save(dst, **kwargs)

    def __call__(self, images, text=None, *, query_images=None, return_tensors="pt", **kwargs):
        pixels = self.image_processor(images, return_tensors=return_tensors, **kwargs)
        if query_images is not None:
            if text is not None:
                raise ValueError("Choose image or text queries")
            queries = self.image_processor(query_images, return_tensors=return_tensors, **kwargs)
            pixels["query_pixel_values"] = queries.pixel_values
            return pixels
        if text is None:
            return pixels
        prompts = [text] if isinstance(text, str) else list(text)
        if prompts and isinstance(prompts[0], (tuple, list)):
            if (len(prompts) != len(pixels.pixel_values)
                    or not all(isinstance(row, (tuple, list)) and row for row in prompts)
                    or len({len(row) for row in prompts}) != 1):
                raise ValueError("Provide equal nonempty query lists per image")
            prompts = [query for row in prompts for query in row]
        else:
            prompts = prompts * len(pixels.pixel_values)
        if not prompts or not all(isinstance(query, str) and query.strip() for query in prompts):
            raise ValueError("Provide at least one nonempty text query")
        pixels.update(self.tokenizer(prompts, padding="max_length", truncation=True, return_tensors=return_tensors,
                                     return_token_type_ids=False))
        return pixels

    def post_process_image_guided_detection(self, outputs, threshold=0.0, nms_threshold=0.3, target_sizes=None):
        return self.image_processor.post_process_image_guided_detection(outputs, threshold, nms_threshold, target_sizes)

    def post_process_grounded_object_detection(self, outputs, threshold=0.1, target_sizes=None, text_labels=None):
        detections = self.image_processor.post_process_object_detection(outputs, threshold, target_sizes)
        if text_labels is not None:
            if len(text_labels) != len(detections) or any(len(row) != outputs.logits.size(-1) for row in text_labels):
                raise ValueError("Supply one list of labels per image")
            for result, labels in zip(detections, text_labels, strict=True):
                result["text_labels"] = [labels[i] for i in result["labels"].tolist()]
        return detections


class OwlViTVisionProcessor(ViTProcessor):
    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(OwlViTImageProcessor.load(src, **kwargs))
