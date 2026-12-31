# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Document patches and Kosmos-2.5 image slots around Tokenicer text."""

from ...processing import save_tokenizer
from ..pix2struct.processing import Pix2StructImageProcessor
from ..runtime import BatchFeature, ProcessorMixin
from .configuration import Kosmos25Config


class Kosmos25ImageProcessor(Pix2StructImageProcessor):
    model_input_names = ["flattened_patches", "attention_mask", "width", "height", "rows", "cols"]
    max_patches = 4096

    def preprocess(self, images, *, patch_size=None, return_tensors="pt", **kwargs):
        patch_size = self.patch_size if patch_size is None else patch_size
        batch = super().preprocess(images, patch_size=patch_size, return_tensors=None, **kwargs)
        dimensions = [patches[:, :2].amax(dim=0).long().tolist() for patches in batch.flattened_patches]
        batch["width"] = [columns * patch_size["width"] for _, columns in dimensions]
        batch["height"] = [rows * patch_size["height"] for rows, _ in dimensions]
        batch["rows"] = [rows for rows, _ in dimensions]
        batch["cols"] = [columns for _, columns in dimensions]
        batch["attention_mask"] = [mask.long() for mask in batch.attention_mask]
        return batch.convert_to_tensors(return_tensors)


class Kosmos25Processor(ProcessorMixin):
    model_input_names = ["flattened_patches", "width", "height", "input_ids", "attention_mask", "image_embeds_position_mask"]

    def __init__(self, image_processor, tokenizer, *, num_image_tokens=2048):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer)
        self.num_image_tokens = num_image_tokens

    @classmethod
    def load(cls, src, tokenizer=None, config=None, **kwargs):
        from ....utils.loading import load_tokenizer

        if config is None:
            config = Kosmos25Config.load(src, **kwargs)
        if tokenizer is None:
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        return cls(Kosmos25ImageProcessor.load(src, **kwargs), tokenizer, num_image_tokens=config.latent_query_num)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images=None, text=None, *, padding=False, truncation=False, max_length=None,
                 padding_side=None, pad_to_multiple_of=None, return_tensors="pt", **image_options):
        if images is None:
            if text is None:
                raise ValueError("Supply images or a Kosmos-2.5 prompt")
            return self.tokenizer(text, padding=padding, truncation=truncation, max_length=max_length,
                                  pad_to_multiple_of=pad_to_multiple_of, return_tensors=return_tensors)
        image_data = self.image_processor(images, return_tensors=return_tensors, **image_options)
        if text is None:
            return image_data
        image_data.pop("rows")
        image_data.pop("cols")
        prompts = [text] if isinstance(text, str) else list(text)
        if len(prompts) != len(image_data.flattened_patches):
            raise ValueError("Supply one Kosmos-2.5 prompt per image")
        tokenizer = self.tokenizer
        start, end = tokenizer.convert_tokens_to_ids(["<image>", "</image>"])
        prefix = [tokenizer.bos_token_id, start] + [tokenizer.bos_token_id] * self.num_image_tokens + [end]
        if truncation and max_length is not None and max_length <= len(prefix):
            raise ValueError("Kosmos-2.5 maximum length must leave room for the image slots and task prompt")
        limit = None if max_length is None else max_length - len(prefix)
        tokens = tokenizer(prompts, padding=False, truncation=truncation, max_length=limit,
                           add_special_tokens=False).input_ids
        rows = [prefix + ids for ids in tokens]
        padded = tokenizer.pad(
            {"input_ids": rows}, padding=padding, max_length=max_length, pad_to_multiple_of=pad_to_multiple_of,
            padding_side=padding_side, return_attention_mask=True,
        )
        if padding_side is None:
            padding_side = tokenizer.padding_side
        masks = []
        for padded_ids, ids in zip(padded.input_ids, tokens, strict=True):
            mask = [0, -1] + [1] * self.num_image_tokens + [-1] + [0] * len(ids)
            pad = [0] * (len(padded_ids) - len(mask))
            masks.append(pad + mask if padding_side == "left" else mask + pad)
        return BatchFeature({**image_data, **padded, "image_embeds_position_mask": masks}, tensor_type=return_tensors)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)
