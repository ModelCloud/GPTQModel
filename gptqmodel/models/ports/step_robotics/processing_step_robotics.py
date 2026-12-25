# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Processor for Step3-VL-10B multimodal prompts."""

from __future__ import annotations

import json
from typing import Any

from ....utils.hf import load_hf_tokenizer
from ....utils.hub import cached_file
from ..runtime import BatchFeature, ProcessorMixin
from .configuration_step_robotics import StepRoboticsConfig
from .image_processing_step_robotics import Step3VLImageProcessor
from .tokenization_step_robotics import Step3VLTokenizer


IM_PATCH_TOKEN = "<im_patch>"
PATCH_START_TOKEN = "<patch_start>"
PATCH_END_TOKEN = "<patch_end>"
PATCH_NEWLINE_TOKEN = "<patch_newline>"
IM_START_TOKEN = "<im_start>"
IM_END_TOKEN = "<im_end>"

CROP_IMAGE_TOKENS = 81
GLOBAL_IMAGE_TOKENS = 169


def _flatten_images(images) -> list[Any]:
    if images is None:
        return []
    if isinstance(images, (list, tuple)):
        result: list[Any] = []
        for item in images:
            if isinstance(item, (list, tuple)):
                result.extend(_flatten_images(item))
            else:
                result.append(item)
        return result
    return [images]


def _pad_sequences(
    sequences: list[list[int]],
    pad_token_id: int,
    *,
    padding: Any = False,
    max_length: int | None = None,
    padding_side: str = "right",
) -> tuple[list[list[int]], list[list[int]]]:
    lengths = [len(seq) for seq in sequences]
    if not sequences:
        return [], []
    if padding == "max_length":
        target = max(max(lengths), max_length or 0)
    elif padding in (True, "longest"):
        target = max(lengths)
    elif padding in (False, None, "do_not_pad"):
        return sequences, [[1] * len(seq) for seq in sequences]
    else:
        raise ValueError(f"Unsupported padding mode: {padding!r}")
    if padding_side not in ("left", "right"):
        raise ValueError(f"Unsupported padding side: {padding_side!r}")
    input_ids = []
    attention_mask = []
    for seq in sequences:
        pad = target - len(seq)
        pad_ids = [pad_token_id] * pad
        token_mask = [1] * len(seq)
        pad_mask = [0] * pad
        if padding_side == "left":
            input_ids.append(pad_ids + seq)
            attention_mask.append(pad_mask + token_mask)
        else:
            input_ids.append(seq + pad_ids)
            attention_mask.append(token_mask + pad_mask)
    return input_ids, attention_mask


class Step3VLProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        **kwargs,
    ):
        if image_processor is None:
            image_processor = Step3VLImageProcessor()
        super().__init__(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=chat_template,
            **kwargs,
        )
        self.image_token = IM_PATCH_TOKEN
        self.image_token_id = self._token_id(IM_PATCH_TOKEN)
        self.patch_start_token_id = self._token_id(PATCH_START_TOKEN)
        self.patch_end_token_id = self._token_id(PATCH_END_TOKEN)
        self.patch_newline_token_id = self._token_id(PATCH_NEWLINE_TOKEN)
        self.im_start_token_id = self._token_id(IM_START_TOKEN)
        self.im_end_token_id = self._token_id(IM_END_TOKEN)

    def _token_id(self, token: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer does not define the token {token!r}")
        return int(token_id)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *,
        config=None,
        tokenizer=None,
        image_processor=None,
        chat_template=None,
        **kwargs,
    ):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        return_unused = kwargs.pop("return_unused_kwargs", False)
        transport = {
            key: kwargs[key]
            for key in (
                "cache_dir",
                "force_download",
                "local_files_only",
                "token",
                "revision",
                "subfolder",
            )
            if key in kwargs
        }
        processor_data: dict[str, Any] = {}
        image_settings = None
        for filename in ("processor_config.json", "preprocessor_config.json"):
            path = cached_file(
                pretrained_model_name_or_path,
                filename,
                _raise_exceptions_for_missing_entries=False,
                **transport,
            )
            if path is None:
                continue
            with open(path, encoding="utf-8") as stream:
                loaded = json.load(stream)
            if not isinstance(loaded, dict):
                raise ValueError(f"{filename} must contain a JSON object")
            if filename == "processor_config.json":
                processor_data = loaded
                image_settings = loaded.get("image_processor")
            else:
                image_settings = loaded
                if not processor_data:
                    processor_data = loaded
            if image_processor is not None or image_settings is not None:
                break
        if image_processor is None:
            if image_settings is None:
                image_settings = {}
            if not isinstance(image_settings, dict):
                raise ValueError("image_processor settings must contain a JSON object")
            image_options = {
                key: image_settings[key]
                for key in Step3VLImageProcessor.valid_kwargs.__annotations__
                if key in image_settings
            }
            image_processor = Step3VLImageProcessor(**image_options)
        if tokenizer is None:
            if config is None and cached_file(
                pretrained_model_name_or_path,
                "config.json",
                _raise_exceptions_for_missing_entries=False,
                **transport,
            ) is not None:
                config = StepRoboticsConfig.from_pretrained(
                    pretrained_model_name_or_path, **transport
                )
            if config is not None:
                tokenizer = load_hf_tokenizer(
                    str(pretrained_model_name_or_path),
                    model_config=config,
                    trust_remote_code=False,
                    **transport,
                )
            else:
                tokenizer = Step3VLTokenizer.from_pretrained(
                    str(pretrained_model_name_or_path), **transport
                )
        if chat_template is None:
            chat_template = processor_data.get("chat_template")
            if chat_template is None:
                template_path = cached_file(
                    pretrained_model_name_or_path,
                    "chat_template.jinja",
                    _raise_exceptions_for_missing_entries=False,
                    **transport,
                )
                if template_path is not None:
                    with open(template_path, encoding="utf-8") as stream:
                        chat_template = stream.read()
            if chat_template is None:
                chat_template = getattr(tokenizer, "chat_template", None)
        processor = cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=chat_template,
        )
        if return_unused:
            return processor, kwargs
        return processor

    @property
    def model_input_names(self):
        return [
            "input_ids",
            "attention_mask",
            "pixel_values",
            "patch_pixel_values",
            "num_patches",
            "patch_newline_mask",
        ]

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def _expand_image(self, count: int, newline_mask: list[bool]) -> list[int]:
        tokens: list[int] = []
        for index in range(count):
            tokens.append(self.patch_start_token_id)
            tokens.extend([self.image_token_id] * CROP_IMAGE_TOKENS)
            tokens.append(self.patch_end_token_id)
            if newline_mask[index]:
                tokens.append(self.patch_newline_token_id)
        tokens.append(self.im_start_token_id)
        tokens.extend([self.image_token_id] * GLOBAL_IMAGE_TOKENS)
        tokens.append(self.im_end_token_id)
        return tokens

    def _tokenize_with_placeholders(
        self,
        text: str,
        expansions: list[list[int]],
        *,
        add_special_tokens: bool,
    ) -> list[int]:
        placeholder_count = text.count(IM_PATCH_TOKEN)
        if placeholder_count != len(expansions):
            raise ValueError(
                "Text placeholder count does not match supplied image count"
            )
        encoded = self.tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        full_ids = list(encoded["input_ids"])
        positions = [
            index
            for index, token in enumerate(full_ids)
            if token == self.image_token_id
        ]
        if len(positions) == placeholder_count:
            result: list[int] = []
            expansion_index = 0
            for token in full_ids:
                if token == self.image_token_id:
                    result.extend(expansions[expansion_index])
                    expansion_index += 1
                else:
                    result.append(token)
            return result
        # Fallback for tokenizers that do not tokenize the placeholder as a
        # single token: tokenize text segments around the literal placeholder.
        parts = text.split(IM_PATCH_TOKEN)
        result = []
        for index, part in enumerate(parts):
            if index:
                result.extend(expansions[index - 1])
            segment = self.tokenizer(
                part,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            result.extend(segment["input_ids"])
        return result

    def __call__(self, images=None, text=None, **kwargs):
        return_tensors = kwargs.pop("return_tensors", None)
        padding = kwargs.pop("padding", False)
        truncation = kwargs.pop("truncation", False)
        max_length = kwargs.pop("max_length", None)
        padding_side = kwargs.pop("padding_side", None) or self.tokenizer.padding_side
        add_special_tokens = kwargs.pop("add_special_tokens", True)
        # Accept and ignore the modality container kwargs processors commonly
        # receive; the Step3-VL processor has no video or audio path.
        kwargs.pop("videos", None)
        kwargs.pop("audio", None)

        if text is None:
            raise ValueError("Step3VLProcessor requires text input")
        if isinstance(text, str):
            texts = [text]
        elif isinstance(text, (list, tuple)) and all(
            isinstance(item, str) for item in text
        ):
            texts = list(text)
        else:
            raise ValueError("text must be a string or a list of strings")

        placeholder_counts = [sample.count(IM_PATCH_TOKEN) for sample in texts]
        if isinstance(images, (list, tuple)) and any(isinstance(item, (list, tuple)) for item in images):
            groups = [_flatten_images(item) for item in images]
            if [len(group) for group in groups] != placeholder_counts:
                raise ValueError("Each image group must match the placeholders in its corresponding prompt")
            flat_images = [image for group in groups for image in group]
        else:
            flat_images = _flatten_images(images)
        if not flat_images:
            if any(IM_PATCH_TOKEN in sample for sample in texts):
                raise ValueError(
                    "Image placeholders were supplied without any images"
                )
            encoded = self.tokenizer(
                texts,
                padding=padding,
                padding_side=padding_side,
                truncation=truncation,
                max_length=max_length,
                add_special_tokens=add_special_tokens,
                return_tensors=None,
            )
            data = dict(encoded)
            if "attention_mask" not in data:
                data["attention_mask"] = [
                    [1] * len(ids) for ids in data["input_ids"]
                ]
            return BatchFeature(data, tensor_type=return_tensors)

        if sum(placeholder_counts) != len(flat_images):
            raise ValueError(
                "Number of image placeholders does not match the number of images: "
                f"{sum(placeholder_counts)} != {len(flat_images)}"
            )
        image_outputs = self.image_processor(flat_images)
        counts = [int(value) for value in image_outputs["num_patches"].tolist()]
        newline = (
            image_outputs["patch_newline_mask"].tolist()
            if "patch_newline_mask" in image_outputs
            else []
        )
        expansions: list[list[int]] = []
        newline_offset = 0
        for count in counts:
            image_mask = newline[newline_offset : newline_offset + count]
            newline_offset += count
            expansions.append(self._expand_image(count, image_mask))

        tokenized: list[list[int]] = []
        expansion_offset = 0
        for sample, placeholder_count in zip(texts, placeholder_counts):
            sample_expansions = expansions[
                expansion_offset : expansion_offset + placeholder_count
            ]
            expansion_offset += placeholder_count
            tokenized.append(
                self._tokenize_with_placeholders(
                    sample,
                    sample_expansions,
                    add_special_tokens=add_special_tokens,
                )
            )
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0
        if truncation not in (False, "do_not_truncate", None) and max_length is not None:
            image_tokens = {
                self.image_token_id, self.im_start_token_id, self.im_end_token_id,
                self.patch_start_token_id, self.patch_end_token_id, self.patch_newline_token_id,
            }
            for index, seq in enumerate(tokenized):
                overflow = len(seq) - max_length
                if overflow <= 0:
                    continue
                if self.tokenizer.truncation_side == "left":
                    removed, kept = seq[:overflow], seq[overflow:]
                else:
                    kept, removed = seq[:max_length], seq[max_length:]
                if not image_tokens.isdisjoint(removed):
                    raise ValueError("Truncation would remove image tokens. Increase max_length.")
                tokenized[index] = kept
        input_ids, attention_mask = _pad_sequences(
            tokenized,
            int(pad_id),
            padding=padding,
            max_length=max_length,
            padding_side=padding_side,
        )
        data = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": image_outputs["pixel_values"],
            "num_patches": image_outputs["num_patches"],
        }
        for key in ("patch_pixel_values", "patch_newline_mask"):
            if key in image_outputs:
                data[key] = image_outputs[key]
        return BatchFeature(data, tensor_type=return_tensors)


__all__ = ["Step3VLProcessor"]
