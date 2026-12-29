# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resize cropped text lines and pass CTC predictions to Tokenicer."""

import json
from functools import lru_cache
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..native.parakeet.tokenization_parakeet import ParakeetTokenizer
from ..runtime import BatchFeature, ProcessorMixin, TorchvisionBackend
from ..runtime.image_transforms import group_images_by_shape, reorder_images
from ..runtime.image_utils import PILImageResampling, SizeDict
from ..runtime.processing import ImagesKwargs


class PPOCRV5MobileRecImageKwargs(ImagesKwargs, total=False):
    max_image_width: int
    character_list: list[str]


@lru_cache(maxsize=4)
def _character_provider(characters):
    if not characters or characters[0] != "blank" or len(set(characters)) != len(characters):
        raise ValueError("PP-OCR requires a unique character list beginning with its CTC blank token")
    tokenizer_spec = {
        "version": "1.0",
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "vocab": {char: index for index, char in enumerate(characters)},
            "unk_token": characters[0],
        },
    }
    with TemporaryDirectory(prefix="gptqmodel-ppocr-") as directory:
        tokenizer_file = Path(directory) / "tokenizer.json"
        tokenizer_file.write_text(json.dumps(tokenizer_spec, ensure_ascii=False), encoding="utf-8")
        return ParakeetTokenizer(
            tokenizer_file=str(tokenizer_file), pad_token=characters[0], clean_up_tokenization_spaces=False,
        )


class PPOCRV5MobileRecImageProcessor(TorchvisionBackend):
    valid_kwargs = PPOCRV5MobileRecImageKwargs
    model_input_names = ["pixel_values"]
    resample = PILImageResampling.BILINEAR
    image_mean = [0.5] * 3
    image_std = [0.5] * 3
    size = {"height": 48, "width": 320}
    pad_size = {"height": 48, "width": 320}
    do_resize = True
    do_rescale = True
    do_convert_rgb = True
    do_normalize = True
    do_pad = True
    max_image_width = 3200
    character_list = ()

    def _prepare_recognition_batch(self, batch, *, do_resize, target, resample):
        return self.resize(batch.float(), target, resample=resample) if do_resize else batch

    def _preprocess(
        self, images, *, do_resize, size, resample, do_rescale, rescale_factor, do_normalize,
        image_mean, image_std, do_pad, pad_size, disable_grouping, return_tensors, max_image_width,
        do_center_crop=False, crop_size=None, **kwargs,
    ):
        if not images:
            raise ValueError("Provide at least one text line crop")
        # The widest source determines the common resize shape of the entire batch.
        height, width = max((image.shape[-2:] for image in images), key=lambda shape: shape[1])
        line_width = size.height * (width / height)
        planned_width = int(max(size.width, line_width))
        target_width = min(planned_width, ceil(line_width)) if planned_width <= max_image_width else max_image_width
        target = SizeDict(height=size.height, width=target_width)

        groups, order = group_images_by_shape(images, disable_grouping=disable_grouping)
        for shape, batch in groups.items():
            batch = self._prepare_recognition_batch(batch, do_resize=do_resize, target=target, resample=resample)
            if do_center_crop:
                batch = self.center_crop(batch, crop_size)
            groups[shape] = self.rescale_and_normalize(
                batch, do_rescale, rescale_factor, do_normalize, image_mean, image_std,
            )
        pixels = reorder_images(groups, order)
        if do_pad and target.width < pad_size.width:
            pixels = self.pad(pixels, pad_size=pad_size, disable_grouping=disable_grouping)
        return BatchFeature({"pixel_values": pixels}, tensor_type=return_tensors)

    def post_process_text_recognition(self, predictions):
        """Decode greedy CTC IDs and compute mean first-frame character confidence."""
        probabilities = predictions.last_hidden_state
        scores, ids = probabilities.max(dim=-1)
        ids = ids.cpu()
        scores = scores.cpu()
        characters = tuple(self.character_list)
        if len(characters) != probabilities.shape[-1]:
            raise ValueError("PP-OCR character list must match the model's CTC class count")
        tokenizer = _character_provider(characters)
        texts = tokenizer.batch_decode(ids.tolist())
        # Tokenicer owns text decoding. Only the confidence calculation uses frame selection here.
        first = torch.ones_like(ids[:, :1], dtype=torch.bool)
        begins_run = torch.cat((first, ids[:, 1:] != ids[:, :-1]), dim=1)
        selected = begins_run & ids.ne(tokenizer.pad_token_id)
        return [
            {"text": text, "score": row[keep].mean().item()}
            for text, row, keep in zip(texts, scores, selected, strict=True)
        ]


class PPOCRV5MobileRecProcessor(ProcessorMixin):
    model_input_names = ["pixel_values"]

    def __init__(self, image_processor):
        super().__init__(image_processor=image_processor)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(PPOCRV5MobileRecImageProcessor.load(src, **kwargs))

    def save(self, dst, **kwargs):
        return self.image_processor.save(dst, **kwargs)

    def __call__(self, images, *, return_tensors="pt", **kwargs):
        return self.image_processor(images, return_tensors=return_tensors, **kwargs)

    def post_process_text_recognition(self, predictions):
        return self.image_processor.post_process_text_recognition(predictions)
