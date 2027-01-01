# SPDX-License-Identifier: Apache-2.0
import torch
from torch.nn import functional as F

from ..runtime import (
    BatchFeature,
    PILImageResampling,
    ProcessorMixin,
    SizeDict,
    TorchvisionBackend,
    make_flat_list_of_images,
)
from .tokenization_fuyu import FuyuTokenizer


class FuyuImageProcessor(TorchvisionBackend):
    size = {"height": 1080, "width": 1920}
    patch_size = {"height": 30, "width": 30}
    padding_value = 1.0
    resample = PILImageResampling.BILINEAR
    do_resize = True
    do_convert_rgb = True
    do_rescale = True
    do_normalize = True
    rescale_factor = 1 / 255
    image_mean = 0.5
    image_std = 0.5
    model_input_names = ["pixel_values"]

    def __init__(self, patch_size=None, padding_value=1.0, target_height=1080, target_width=1920, **kwargs):
        kwargs.setdefault("size", {"height": target_height, "width": target_width})
        super().__init__(**kwargs)
        self.padding_value = padding_value
        self.patch_size = patch_size or type(self).patch_size

    def patch_grid(self, image, **kwargs):
        options = self._merge_and_standardize_kwargs(**kwargs)
        pixels = self.process_image(image, do_convert_rgb=True)
        channels, height, width = pixels.shape
        size = options["size"]
        ratio = min(size.height / height, size.width / width) if options["do_resize"] else 1
        if ratio < 1:
            height, width = max(1, int(height * ratio)), max(1, int(width * ratio))
            pixels = self.resize(pixels, SizeDict(height=height, width=width), resample=options["resample"])
        ph, pw = self.patch_size["height"], self.patch_size["width"]
        pixels = F.pad(pixels, (0, -width % pw, 0, -height % ph), value=self.padding_value)
        rows, cols = pixels.shape[-2] // ph, pixels.shape[-1] // pw
        pixels = self.rescale_and_normalize(
            pixels, options["do_rescale"], options["rescale_factor"], options["do_normalize"],
            options["image_mean"], options["image_std"],
        )
        patches = pixels.reshape(channels, rows, ph, cols, pw)
        return patches.permute(1, 3, 2, 4, 0).reshape(rows * cols, -1), rows, cols

    def preprocess(self, images, **kwargs):
        patches = [self.patch_grid(image, **kwargs)[0] for image in make_flat_list_of_images(images)]
        return BatchFeature({"pixel_values": torch.cat(patches)}, tensor_type=kwargs.get("return_tensors"))


class FuyuProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template=chat_template, **kwargs)

    @classmethod
    def _resolve_subprocessors(cls, src, processor_dict, *, backend=None, **kwargs):
        from gptqmodel_torch.tokenization import Tokenicer

        tokenizer = kwargs.pop("tokenizer", None)
        config = kwargs.get("config")
        if tokenizer is None:
            tokenizer = FuyuTokenizer.load(src, **cls._component_options(kwargs))
            tokenizer = Tokenicer.load(tokenizer, model_config=config, trust_remote_code=False).tokenizer
        processor_dict.update(
            image_processor=FuyuImageProcessor.load(src, **cls._component_options(kwargs)),
            tokenizer=tokenizer,
        )
        return processor_dict, kwargs

    def __call__(self, images=None, text=None, return_legacy_image_output=True, return_tensors=None, **kwargs):
        if images is None:
            return self.tokenizer(text, return_tensors=return_tensors, **kwargs)
        entries = make_flat_list_of_images(images)
        prompts = [text] if isinstance(text, str) else text
        if prompts is None or len(entries) != len(prompts):
            raise ValueError("Supply one prompt per Fuyu image")
        symbol = self.tokenizer.convert_tokens_to_ids
        patch, newline, start, end = map(symbol, ("|SPEAKER|", "|NEWLINE|", "<s>", "<0x04>"))
        input_ids, patches = [], []
        options = {**kwargs, **kwargs.get("images_kwargs", {})}
        for entry, prompt in zip(entries, prompts):
            pixels, rows, cols = self.image_processor.patch_grid(entry, **options)
            patches.append(pixels)
            tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            input_ids.append(([patch] * cols + [newline]) * rows + [start] + tokens + [end])
        longest = max(map(len, input_ids))
        mask = [[0] * (longest - len(ids)) + [1] * len(ids) for ids in input_ids]
        padded = [[self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.unk_token_id] * (longest - len(ids)) + ids for ids in input_ids]
        key = "image_patches" if return_legacy_image_output else "pixel_values"
        return BatchFeature({"input_ids": padded, "attention_mask": mask, key: torch.cat(patches)}, tensor_type=return_tensors)
