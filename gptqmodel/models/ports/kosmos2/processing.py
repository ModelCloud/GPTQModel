# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Image slots and grounded regions around the released Tokenicer vocabulary."""

import math

import pcre

from ...processing import save_tokenizer
from ..native.clip.image_processing_clip import CLIPImageProcessor
from ..runtime import BatchFeature, ProcessorMixin
from .configuration import Kosmos2Config


_PHRASE = pcre.compile(r"<phrase>([^<>]*)</phrase>")
_OBJECT = pcre.compile(r"<phrase>([^<>]*)</phrase><object>(.*?)</object>")
_PATCH = pcre.compile(r"<patch_index_(\d{4})>")
_TAGS = pcre.compile(
    r"</?image>|</?phrase>|</?object>|</delimiter_of_multi_objects/>|<patch_index_\d{4}>|<grounding>|</(?:doc|chunk|line)>"
)
_OBJECT_SEPARATOR = "</delimiter_of_multi_objects/>"


def _box_to_patches(box, grid):
    if len(box) == 2 and all(isinstance(value, int) for value in box):
        if any(value < 0 or value >= grid**2 for value in box):
            raise ValueError("Kosmos-2 patch indices must fall inside the spatial grid")
        return box
    if len(box) != 4 or not all(0 <= value <= 1 for value in box):
        raise ValueError("Use two patch indices or four normalized Kosmos-2 box coordinates")
    x0, y0, x1, y1 = box
    start = min(int(y0 * grid), grid - 1) * grid + min(int(x0 * grid), grid - 1)
    end = max(math.ceil(y1 * grid) - 1, 0) * grid + max(math.ceil(x1 * grid) - 1, 0)
    return start, end


def _annotate(text, boxes, grid):
    phrases = list(_PHRASE.finditer(text))
    if len(phrases) != len(boxes):
        raise ValueError("Supply one box entry per <phrase> in the Kosmos-2 prompt")
    pieces = []
    offset = 0
    for phrase, regions in zip(phrases, boxes, strict=True):
        pieces.append(text[offset:phrase.end()])
        offset = phrase.end()
        if regions is None:
            continue
        indices = [_box_to_patches(box, grid) for box in ([regions] if isinstance(regions, tuple) else regions)]
        if indices:
            tags = _OBJECT_SEPARATOR.join(f"<patch_index_{start:04d}><patch_index_{end:04d}>" for start, end in indices)
            pieces.append(f"<object>{tags}</object>")
    pieces.append(text[offset:])
    return "".join(pieces)


def _coordinates(region, grid):
    patches = [int(match.group(1)) for match in _PATCH.finditer(region)]
    if len(patches) != 2 or max(patches) >= grid**2:
        return None
    return tuple(coordinate for patch in patches for coordinate in ((patch % grid + 0.5) / grid, (patch // grid + 0.5) / grid))


class Kosmos2Processor(ProcessorMixin):
    model_input_names = ["pixel_values", "input_ids", "attention_mask", "image_embeds_position_mask"]

    def __init__(self, image_processor, tokenizer, *, num_image_tokens=64, num_patch_index_tokens=1024):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)
        self.num_image_tokens = num_image_tokens
        self.num_patch_index_tokens = num_patch_index_tokens
        self.grid_size = math.isqrt(num_patch_index_tokens)
        if self.grid_size**2 != num_patch_index_tokens or self.grid_size == 0:
            raise ValueError("Kosmos-2 patch-index tokens must form a square grid")

    @classmethod
    def load(cls, src, tokenizer=None, config=None, **kwargs):
        from ....utils.loading import load_tokenizer

        if config is None:
            config = Kosmos2Config.load(src, **kwargs)
        if tokenizer is None:
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        image_processor = CLIPImageProcessor.load(src, **kwargs)
        return cls(image_processor, tokenizer, num_image_tokens=config.latent_query_num)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images=None, text=None, bboxes=None, *, num_image_tokens=None, first_image_token_id=4,
                 add_eos_token=False, padding=False, truncation=False, max_length=None, pad_to_multiple_of=None,
                 padding_side=None, return_tensors=None, **image_options):
        pixels = {} if images is None else self.image_processor(images, return_tensors=return_tensors, **image_options)
        if text is None:
            if images is None:
                raise ValueError("Supply images or a Kosmos-2 prompt")
            return pixels
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        if bboxes is not None:
            if len(bboxes) != len(texts):
                raise ValueError("Supply one Kosmos-2 box list per prompt")
            texts = [
                prompt if boxes is None else _annotate(prompt, boxes, self.grid_size)
                for prompt, boxes in zip(texts, bboxes, strict=True)
            ]
        tokenizer = self.tokenizer
        image_slots = self.num_image_tokens if num_image_tokens is None else num_image_tokens
        prefix = []
        if images is not None:
            if len(pixels["pixel_values"]) != len(texts) or image_slots < 1:
                raise ValueError("Supply one image and positive image-slot count per Kosmos-2 prompt")
            boi, eoi = tokenizer.convert_tokens_to_ids(["<image>", "</image>"])
            prefix = [boi, *range(first_image_token_id, first_image_token_id + image_slots), eoi]
        if truncation and max_length is not None and max_length <= len(prefix):
            raise ValueError("Kosmos-2 maximum length cannot remove the image slot prefix")
        text_max_length = None if max_length is None else max_length - len(prefix)
        # Tokenicer handles text segmentation and special-token IDs. The model's latent slots
        # are reserved after the initial BOS, before the encoded text.
        rows = tokenizer(texts, padding=False, truncation=truncation, max_length=text_max_length).input_ids
        if not add_eos_token:
            rows = [ids[:-1] if ids and ids[-1] == tokenizer.eos_token_id else ids for ids in rows]
        masked_rows = [[ids[0], *prefix, *ids[1:]] if prefix else ids for ids in rows]
        batch = tokenizer.pad(
            {"input_ids": masked_rows}, padding=padding, max_length=max_length, pad_to_multiple_of=pad_to_multiple_of,
            padding_side=padding_side, return_attention_mask=True,
        )
        if prefix:
            if padding_side is None:
                padding_side = tokenizer.padding_side
            masks = []
            for padded_ids, row in zip(batch.input_ids, masked_rows, strict=True):
                mask = [0, 0] + [1] * image_slots + [0] * (len(row) - image_slots - 2)
                pad = [0] * (len(padded_ids) - len(row))
                masks.append(pad + mask if padding_side == "left" else mask + pad)
            batch["image_embeds_position_mask"] = masks
        if single and return_tensors is None:
            batch = {key: value[0] for key, value in batch.items()}
        return BatchFeature({**pixels, **batch}, tensor_type=return_tensors)

    def post_process_generation(self, text, cleanup_and_extract=True):
        text = text.rsplit("</image>", 1)[-1].removesuffix(self.tokenizer.eos_token)
        if not cleanup_and_extract:
            return text
        pieces, entities = [], []
        cursor = length = 0
        for match in _OBJECT.finditer(text):
            head = _TAGS.sub("", text[cursor:match.start()])
            name = _TAGS.sub("", match.group(1))
            left = length + len(head) + len(name) - len(name.lstrip())
            coords = [_coordinates(part, self.grid_size) for part in match.group(2).split(_OBJECT_SEPARATOR)]
            coords = [region for region in coords if region is not None]
            if name.strip() and coords:
                entities.append((name.strip(), (left, left + len(name.strip())), coords))
            pieces.extend((head, name))
            length += len(head) + len(name)
            cursor = match.end()
        pieces.append(_TAGS.sub("", text[cursor:]))
        caption = "".join(pieces)
        offset = len(caption) - len(caption.lstrip())
        return caption.strip(), [(name, (left - offset, right - offset), regions) for name, (left, right), regions in entities]
