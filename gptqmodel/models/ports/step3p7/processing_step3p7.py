# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-3.7-Flash prompt expansion and multimodal input assembly."""

from __future__ import annotations

import json
import math
from pathlib import Path

from gptqmodel_torch.checkpoint_paths import get_config_selection_kwargs

from ....utils.hf import load_hf_tokenizer
from ....utils.hub import cached_file
from ..runtime import BatchFeature, ProcessorMixin
from ..runtime.io import safe_load_json_file
from .configuration_step3p7 import Step3p7Config
from .image_processing_step3p7 import Step3p7ImageProcessor


_PATCH_START = "<patch_start>"
_PATCH_END = "<patch_end>"
_PATCH_NEWLINE = "<patch_newline>"


class Step3p7Processor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        config=None,
        chat_template=None,
        *,
        image_token_len=None,
        patch_token_len=None,
    ):
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        if chat_template is None:
            chat_template = getattr(tokenizer, "chat_template", None)
        super().__init__(image_processor, tokenizer, chat_template=chat_template)
        self.config = config if config is not None else Step3p7Config()
        self.im_start_token = self.config.im_start_token
        self.im_end_token = self.config.im_end_token
        self.im_patch_token = self.config.im_patch_token
        self.image_token_len = self.config.image_token_len if image_token_len is None else int(image_token_len)
        self.patch_token_len = self.config.patch_token_len if patch_token_len is None else int(patch_token_len)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        config=None,
        tokenizer=None,
        **kwargs,
    ):
        selection = get_config_selection_kwargs(kwargs)
        if config is None:
            config = Step3p7Config.from_pretrained(
                pretrained_model_name_or_path, **selection
            )
        if tokenizer is None:
            tokenizer = load_hf_tokenizer(
                str(pretrained_model_name_or_path),
                model_config=config,
                trust_remote_code=False,
                **selection,
            )

        def read_metadata(filename):
            path = cached_file(
                pretrained_model_name_or_path,
                filename,
                _raise_exceptions_for_missing_entries=False,
                **selection,
            )
            if path is None:
                return {}
            return safe_load_json_file(path)

        processor_dict = read_metadata("processor_config.json")
        image_dict = processor_dict.get("image_processor")
        if image_dict is None:
            image_dict = read_metadata("preprocessor_config.json")
        patch_token_len = processor_dict.get(
            "patch_token_len", image_dict.get("patch_token_len", config.patch_token_len)
        )
        image_settings = {"image_size": config.vision_config.image_size, **image_dict}
        image_settings["patch_token_len"] = patch_token_len
        return cls(
            Step3p7ImageProcessor.from_dict(image_settings),
            tokenizer,
            config=config,
            chat_template=processor_dict.get("chat_template"),
            image_token_len=processor_dict.get("image_token_len"),
            patch_token_len=patch_token_len,
        )

    @property
    def model_input_names(self):
        names = []
        for owner in (self.tokenizer, self.image_processor):
            names.extend(getattr(owner, "model_input_names", []))
        return list(dict.fromkeys(names))

    def save_pretrained(self, save_directory, **kwargs):
        del kwargs
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.image_processor.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        config = {
            "processor_class": type(self).__name__,
            "patch_token_len": self.patch_token_len,
            "image_token_len": self.image_token_len,
        }
        if self.chat_template is not None:
            config["chat_template"] = self.chat_template
        destination = directory / "processor_config.json"
        destination.write_text(json.dumps(config, indent=2) + "\n")
        return [str(destination)]

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @staticmethod
    def _rows(token_len: int) -> int:
        side = int(math.isqrt(token_len))
        return side if side * side == token_len else 1

    def _grid_text(self, token_len: int) -> str:
        rows = self._rows(token_len)
        if rows <= 1:
            return self.im_patch_token * token_len
        columns = token_len // rows
        row = self.im_patch_token * columns
        return _PATCH_NEWLINE.join([row] * rows)

    def _local_group(self) -> str:
        return (
            _PATCH_START
            + self._grid_text(self.patch_token_len)
            + _PATCH_END
        )

    def _global_group(self) -> str:
        return (
            self.im_start_token
            + self.im_patch_token * self.image_token_len
            + self.im_end_token
        )

    def _expand_sample(self, text: str, local_counts: list[int]) -> str:
        parts = text.split(self.im_patch_token)
        if len(parts) - 1 != len(local_counts):
            raise ValueError(
                "image placeholder count does not match supplied images"
            )
        result = parts[0]
        for part, count in zip(parts[1:], local_counts):
            result += self._local_group() * count
            result += self._global_group()
            result += part
        return result

    def __call__(self, text=None, images=None, videos=None, audio=None, **kwargs):
        if videos is not None or audio is not None:
            raise ValueError("Step3p7Processor supports text and images")
        if isinstance(text, str):
            texts = [text]
        elif isinstance(text, (list, tuple)) and all(
            isinstance(item, str) for item in text
        ):
            texts = list(text)
        else:
            raise ValueError(
                "Step3p7Processor expects text as a string or list of strings"
            )

        return_tensors = kwargs.pop("return_tensors", None)
        image_kwargs = dict(kwargs.pop("images_kwargs", None) or {})
        text_kwargs = dict(kwargs.pop("text_kwargs", None) or {})
        for key in ("image_size", "local_size", "image_mean", "image_std"):
            if key in kwargs:
                image_kwargs.setdefault(key, kwargs.pop(key))
        text_kwargs.update(kwargs)

        if images is None:
            image_groups = [[] for _ in texts]
        elif isinstance(images, (list, tuple)):
            if (
                len(images) == len(texts)
                and all(isinstance(item, (list, tuple)) for item in images)
            ):
                image_groups = [list(group) for group in images]
            else:
                image_groups = []
                offset = 0
                for sample in texts:
                    count = sample.count(self.im_patch_token)
                    image_groups.append(list(images[offset : offset + count]))
                    offset += count
                if offset != len(images):
                    raise ValueError(
                        "image placeholder count does not match supplied images"
                    )
        else:
            image_groups = [[] for _ in texts]
            if len(texts) == 1 and texts[0].count(self.im_patch_token) == 1:
                image_groups[0] = [images]
            else:
                raise ValueError(
                    "image placeholder count does not match supplied images"
                )

        marker_counts = [sample.count(self.im_patch_token) for sample in texts]
        for count, group in zip(marker_counts, image_groups):
            if count != len(group):
                raise ValueError(
                    "image placeholder count does not match supplied images"
                )

        all_images = [image for group in image_groups for image in group]
        counts = [0] * len(all_images)
        image_data = {}
        if all_images:
            image_data = self.image_processor(
                all_images,
                return_tensors="pt",
                patch_token_len=self.patch_token_len,
                **image_kwargs,
            )
            counts = [int(value) for value in image_data["num_local_patches"].tolist()]

        expanded = []
        image_offset = 0
        for sample, group in zip(texts, image_groups):
            sample_counts = counts[image_offset : image_offset + len(group)]
            image_offset += len(group)
            expanded.append(self._expand_sample(sample, sample_counts))

        tokenizer_kwargs = dict(text_kwargs)
        if return_tensors is not None:
            tokenizer_kwargs.setdefault("return_tensors", return_tensors)
        tokenized = self.tokenizer(expanded, **tokenizer_kwargs)
        data = dict(tokenized)
        data.update(image_data)
        return BatchFeature(data=data, tensor_type=return_tensors)


__all__ = ["Step3p7Processor"]
