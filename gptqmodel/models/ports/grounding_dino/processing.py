# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from ...processing import save_tokenizer
from ..runtime import BatchFeature, ProcessorMixin
from ..runtime.image_processing_backends import TorchvisionBackend
from .configuration import GroundingDinoConfig


class GroundingDinoImageProcessor(TorchvisionBackend):
    do_convert_rgb = True
    do_resize = True
    do_pad = True
    do_rescale = True
    do_normalize = True
    resample = 2
    size = {"shortest_edge": 800, "longest_edge": 1333}
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]

    def _preprocess(
        self, images, *, size, resample, do_resize, do_pad, pad_size,
        do_rescale, rescale_factor, do_normalize, image_mean, image_std,
        return_tensors, disable_grouping=None, **kwargs,
    ):
        pixels = []
        for image in images:
            if not image.numel():
                raise ValueError("Grounding DINO requires nonempty images")
            if do_resize:
                if not ((size.shortest_edge and size.longest_edge) or (size.height and size.width)
                        or (size.max_height and size.max_width)):
                    raise ValueError("Grounding DINO size requires a pair of image dimensions or edge limits")
                image = self.resize(image.unsqueeze(0), size=size, resample=resample)[0]
            pixels.append(self.rescale_and_normalize(image, do_rescale, rescale_factor, do_normalize, image_mean, image_std))
        data = {}
        if do_pad:
            pixels, masks = self.pad(pixels, pad_size=pad_size, return_mask=True, disable_grouping=disable_grouping)
            data["pixel_mask"] = torch.stack(masks)
        data["pixel_values"] = torch.stack(pixels)
        return BatchFeature(data, tensor_type=return_tensors)


def _labels_prompt(labels):
    if not labels or not all(isinstance(label, str) and label.strip() for label in labels):
        raise ValueError("Grounding DINO requires at least one nonempty text label per image")
    return ". ".join(label.strip().lower() for label in labels) + "."


def _prompts(text, batch_size):
    if isinstance(text, str):
        prompts = [text]
    elif isinstance(text, (list, tuple)) and text:
        if all(isinstance(item, str) for item in text):
            prompts = [_labels_prompt(text)] if batch_size == 1 and all("." not in item for item in text) else list(text)
        else:
            prompts = [_labels_prompt(item) if isinstance(item, (list, tuple)) else item for item in text]
    else:
        raise ValueError("Grounding DINO requires text prompts or candidate labels")
    if len(prompts) != batch_size or not all(isinstance(item, str) and item.strip() for item in prompts):
        raise ValueError("Grounding DINO requires one nonempty text prompt per image")
    return prompts


class GroundingDinoProcessor(ProcessorMixin):
    model_input_names = ["pixel_values", "pixel_mask", "input_ids", "attention_mask", "token_type_ids"]

    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        from ....utils.loading import load_tokenizer

        config = GroundingDinoConfig.load(src, **kwargs) if config is None else config
        if tokenizer is None:
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        return cls(GroundingDinoImageProcessor.load(src, **kwargs), tokenizer)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images, text, *, return_tensors="pt", padding=True, truncation=False, max_length=None, **image_kwargs):
        pixels = self.image_processor(images, return_tensors=return_tensors, **image_kwargs)
        prompts = _prompts(text, len(pixels.pixel_values))
        pixels.update(self.tokenizer(
            prompts, return_tensors=return_tensors, padding=padding, truncation=truncation,
            max_length=max_length, return_token_type_ids=True,
        ))
        return pixels

    def post_process_grounded_object_detection(
        self, outputs, input_ids=None, threshold=0.25, text_threshold=0.25, target_sizes=None,
    ):
        if input_ids is None:
            input_ids = outputs.input_ids
        if input_ids is None or input_ids.ndim != 2 or input_ids.size(0) != outputs.logits.size(0):
            raise ValueError("Grounding DINO postprocessing requires input_ids for each image")
        probabilities = outputs.logits.sigmoid()
        scores = probabilities.amax(-1)
        coordinates = outputs.pred_boxes
        if coordinates.dtype in (torch.float16, torch.bfloat16):
            coordinates = coordinates.float()
        centers, sizes = coordinates.split(2, dim=-1)
        boxes = torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1)
        if target_sizes is not None:
            target_sizes = torch.as_tensor(target_sizes, dtype=boxes.dtype, device=boxes.device)
            if target_sizes.shape != (boxes.size(0), 2):
                raise ValueError("Grounding DINO target_sizes must contain one (height, width) pair per image")
            boxes = boxes * target_sizes.flip(-1).repeat(1, 2)[:, None]

        results = []
        end = min(input_ids.size(1), probabilities.size(-1) - 1)
        for batch_scores, batch_boxes, batch_probs, ids in zip(scores, boxes, probabilities, input_ids, strict=True):
            keep = batch_scores > threshold
            group = (batch_probs[keep, 1:end] > text_threshold).cpu()
            ids = ids[1:end].cpu()
            labels = self.tokenizer.batch_decode([ids[row].tolist() for row in group]) if group.size(0) else []
            results.append({"scores": batch_scores[keep], "boxes": batch_boxes[keep], "text_labels": labels, "labels": labels})
        return results
