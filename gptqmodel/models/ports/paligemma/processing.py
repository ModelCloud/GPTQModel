# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare native PaliGemma image prefixes and optional supervised suffixes."""

import torch

from ..native.siglip.image_processing_siglip import SiglipImageProcessor
from ..runtime import BatchFeature, TokenizersBackend


class PaliGemmaProcessor:
    def __init__(self, image_processor, tokenizer, config, image_seq_length):
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token_id = config.image_token_id
        self.bos_token_id = config.bos_token_id
        self.eos_token_id = config.eos_token_id
        self.pad_token_id = config.pad_token_id
        self.image_seq_length = image_seq_length

    @classmethod
    def from_pretrained(cls, directory, tokenizer=None, config=None, **kwargs):
        if config is None:
            from .modeling import PaliGemmaConfig

            config = PaliGemmaConfig.from_pretrained(directory, **kwargs)
        if tokenizer is None:
            tokenizer = TokenizersBackend.from_pretrained(directory, **kwargs)
        vision = config.vision_config
        image_processor = SiglipImageProcessor.from_pretrained(directory, **kwargs)
        return cls(image_processor, tokenizer, config, (vision.image_size // vision.patch_size) ** 2)

    def save_pretrained(self, directory, **kwargs):
        self.image_processor.save_pretrained(directory, **kwargs)
        return self.tokenizer.save_pretrained(directory, **kwargs)

    def __call__(self, images, text="", suffix=None, *, padding=True, return_tensors="pt"):
        texts = [text] if isinstance(text, str) else list(text)
        if not isinstance(images, (tuple, list)):
            images = [images]
        if len(texts) == 1 and images and not isinstance(images[0], (tuple, list)):
            images = [images]
        if len(images) != len(texts):
            raise ValueError("Expected one image group per text prompt")
        groups = [list(value) if isinstance(value, (tuple, list)) else [value] for value in images]
        if any(not group for group in groups):
            raise ValueError("Each PaliGemma prompt needs at least one image")
        suffixes = [suffix] if isinstance(suffix, (str, type(None))) else list(suffix)
        if suffix is None:
            suffixes *= len(texts)
        if len(suffixes) != len(texts):
            raise ValueError("Expected one suffix per text prompt")

        ids, types = [], []
        for group, prompt, target in zip(groups, texts, suffixes, strict=True):
            prefix = [self.image_token_id] * (len(group) * self.image_seq_length)
            prefix += [self.bos_token_id]
            prefix += self.tokenizer.encode(prompt.replace("<image>", "") + "\n", add_special_tokens=False)
            answer = [] if target is None else [
                *self.tokenizer.encode(target, add_special_tokens=False), self.eos_token_id,
            ]
            ids.append([*prefix, *answer])
            types.append([0] * len(prefix) + [1] * len(answer))

        longest = max(map(len, ids))
        if not padding and any(len(row) != longest for row in ids):
            raise ValueError("Tensor batches with unequal text lengths require padding")
        masks = []
        for row, row_types in zip(ids, types, strict=True):
            extra = longest - len(row)
            pad = [self.pad_token_id] * extra
            if self.tokenizer.padding_side == "left":
                masks.append([0] * extra + [1] * len(row))
                row[:0] = pad
                row_types[:0] = [0] * extra
            else:
                masks.append([1] * len(row) + [0] * extra)
                row.extend(pad)
                row_types.extend([0] * extra)
        pixels = self.image_processor([image for group in groups for image in group], return_tensors="pt").pixel_values
        batch = {"pixel_values": pixels, "input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks),
                 "token_type_ids": torch.tensor(types)}
        if suffix is not None:
            batch["labels"] = batch["input_ids"].masked_fill(batch["token_type_ids"].eq(0), -100)
        return BatchFeature(data=batch, tensor_type=return_tensors)

    def decode(self, tokens, **kwargs):
        return self.tokenizer.decode(tokens, **kwargs)
