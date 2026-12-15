# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import SizeDict
from transformers.processing_utils import ProcessorMixin

from ..native.got_ocr2.image_processing_got_ocr2 import (
    GotOcr2ImageProcessor,
    GotOcr2ImageProcessorKwargs,
    get_all_supported_aspect_ratios,
)
from ..runtime import make_nested_list_of_images


class DoclingImageKwargs(GotOcr2ImageProcessorKwargs, total=False):
    fine_route: bool
    dense_max_patches: int
    dense_max_scale: float
    dense_min_aspect: float
    dense_max_aspect: float


class GraniteDoclingImageProcessor(GotOcr2ImageProcessor):
    size = {"height": 512, "width": 512}
    crop_to_patches = True
    max_patches = 32
    fine_route = False
    dense_max_patches = 0
    dense_max_scale = 0.0
    dense_min_aspect = 0.0
    dense_max_aspect = 0.0
    valid_kwargs = DoclingImageKwargs
    model_input_names = ["pixel_values", "pixel_attention_mask", "tile_fine_mask"]

    def get_tile_grid(self, height, width, images_kwargs=None):
        options = images_kwargs or {}
        if not options.get("crop_to_patches", self.crop_to_patches):
            return 1, 1
        size = options.get("size", self.size)
        th, tw = size["height"], size["width"]
        lo = options.get("min_patches", self.min_patches)
        hi = options.get("max_patches", self.max_patches)
        ratio = width / height

        def choose(cap):
            error = float("inf")
            grid = (1, 1)
            for cols, rows in get_all_supported_aspect_ratios(lo, cap):
                if max(cols, rows) > 16:
                    continue
                delta = abs(ratio - cols / rows)
                if delta < error or (delta == error and width * height > th * tw * cols * rows / 2):
                    grid, error = (rows, cols), delta
            return grid

        rows, cols = choose(hi)
        dense_max = options.get("dense_max_patches", self.dense_max_patches)
        if dense_max > hi and options.get("dense_min_aspect", self.dense_min_aspect) < ratio <= options.get(
            "dense_max_aspect", self.dense_max_aspect
        ):
            if min(rows * th / height, cols * tw / width) < options.get("dense_max_scale", self.dense_max_scale):
                rows, cols = choose(dense_max)
        return rows, cols

    def get_number_of_image_patches(self, height, width, images_kwargs=None):
        rows, cols = self.get_tile_grid(height, width, images_kwargs)
        return rows * cols + int(rows * cols > 1)

    def preprocess(self, images, **kwargs):
        pages = make_nested_list_of_images(images)
        size = kwargs.get("size", self.size)
        th, tw = size["height"], size["width"]
        resample = kwargs.get("resample", self.resample)
        batches, rows_by_page, cols_by_page = [], [], []
        for page in pages:
            tiles, rows_list, cols_list = [], [], []
            for image in page:
                image = self.process_image(
                    image,
                    do_convert_rgb=kwargs.get("do_convert_rgb", self.do_convert_rgb),
                    input_data_format=kwargs.get("input_data_format"),
                    device=kwargs.get("device"),
                )
                r, c = self.get_tile_grid(*image.shape[-2:], kwargs)
                grid = self.resize(image, SizeDict(height=r * th, width=c * tw), resample=resample)
                parts = (
                    grid.reshape(grid.shape[0], r, th, c, tw)
                    .permute(1, 3, 0, 2, 4)
                    .reshape(r * c, grid.shape[0], th, tw)
                )
                if r * c > 1:
                    thumb = self.resize(image, SizeDict(height=th, width=tw), resample=resample)
                    parts = torch.cat((parts, thumb[None]))
                tiles.append(parts)
                rows_list.append(r)
                cols_list.append(c)
            joined = torch.cat(tiles)
            batches.append(
                self.rescale_and_normalize(
                    joined,
                    kwargs.get("do_rescale", self.do_rescale),
                    kwargs.get("rescale_factor", self.rescale_factor),
                    kwargs.get("do_normalize", self.do_normalize),
                    kwargs.get("image_mean", self.image_mean),
                    kwargs.get("image_std", self.image_std),
                )
            )
            rows_by_page.append(rows_list)
            cols_by_page.append(cols_list)
        pixels = torch.nn.utils.rnn.pad_sequence(batches, batch_first=True)
        lengths = torch.tensor([len(x) for x in batches], device=pixels.device)
        mask = torch.arange(pixels.size(1), device=pixels.device)[None] < lengths[:, None]
        data = {"pixel_values": pixels, "pixel_attention_mask": mask}
        if kwargs.get("fine_route", self.fine_route):
            data["tile_fine_mask"] = torch.ones_like(lengths, dtype=torch.bool)
        out = BatchFeature(data=data, tensor_type=kwargs.get("return_tensors"))
        out["rows"], out["cols"] = rows_by_page, cols_by_page
        return out


class GraniteDoclingProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer=None, image_seq_len=64, chat_template=None, **kwargs):
        self.image_token = getattr(tokenizer, "image_token", None) or "<image>"
        self.fake_image_token = "<fake_token_around_image>"
        self.global_image_tag = "<global-img>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.fake_image_token_id = tokenizer.convert_tokens_to_ids(self.fake_image_token)
        self.image_seq_len = image_seq_len
        super().__init__(image_processor, tokenizer, chat_template=chat_template, **kwargs)

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        from ....utils.hf import load_hf_tokenizer
        from .configuration import GraniteDoclingConfig

        kwargs.pop("trust_remote_code", None)
        config = kwargs.pop("config", None) or GraniteDoclingConfig.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
        tokenizer = kwargs.pop("tokenizer", None) or load_hf_tokenizer(
            str(pretrained_model_name_or_path), model_config=config, trust_remote_code=False, **kwargs
        )
        processor_dict.update(
            image_processor=GraniteDoclingImageProcessor.from_pretrained(pretrained_model_name_or_path, **kwargs),
            tokenizer=tokenizer,
        )
        return processor_dict, kwargs

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        rows = [r for batch in image_inputs["rows"] for r in batch][image_idx]
        cols = [c for batch in image_inputs["cols"] for c in batch][image_idx]
        tokens = self.image_token * self.image_seq_len * (4 if "tile_fine_mask" in image_inputs else 1)
        prompt = "".join(
            "".join(f"{self.fake_image_token}<row_{r + 1}_col_{c + 1}>{tokens}" for c in range(cols)) + "\n"
            for r in range(rows)
        )
        if rows * cols > 1:
            prompt += "\n" + self.fake_image_token + self.global_image_tag + tokens + self.fake_image_token
        return prompt

    def _process_images(self, images, **kwargs):
        data, replacements = super()._process_images(images, **kwargs)
        data.pop("rows")
        data.pop("cols")
        return data, replacements
