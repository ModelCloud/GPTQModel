# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/paddleocr_vl/SPEC.md; see NOTICE.
"""Prompt rendering, placeholder expansion, and tokenizer/image wiring for PaddleOCR-VL."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from ....utils.hf import load_hf_tokenizer
from ....utils.hub import cached_file
from ....utils.image import fetch_image
from ..runtime import BatchFeature, ProcessorMixin
from .configuration_paddleocr_vl import PaddleOCRVLConfig
from .image_processing_paddleocr_vl import PaddleOCRVLImageProcessor


BOS_TOKEN = "<|begin_of_sentence|>"
EOS_TOKEN_DEFAULT = "<|end_of_sentence|>"
IMAGE_START_TOKEN = "<|IMAGE_START|>"
IMAGE_PLACEHOLDER_TOKEN = "<|IMAGE_PLACEHOLDER|>"
IMAGE_END_TOKEN = "<|IMAGE_END|>"
VIDEO_PLACEHOLDER_TOKEN = "<|VIDEO_PLACEHOLDER|>"
IMAGE_TRIPLE = f"{IMAGE_START_TOKEN}{IMAGE_PLACEHOLDER_TOKEN}{IMAGE_END_TOKEN}"


def _content_parts(content):
    if isinstance(content, str):
        return content, 0
    if isinstance(content, list):
        texts = []
        images = 0
        for item in content:
            if isinstance(item, str):
                texts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind in ("image", "image_url") or "image" in item or "image_url" in item:
                images += 1
                continue
            if kind in ("audio", "audio_url") or "audio" in item or "audio_url" in item:
                raise ValueError("PaddleOCR-VL does not support audio inputs")
            if kind in ("video", "video_url") or "video" in item or "video_url" in item:
                raise ValueError("PaddleOCR-VL does not support video inputs")
            if "text" in item:
                texts.append(str(item["text"]))
            elif kind == "text":
                texts.append("")
        return "".join(texts), images
    if content is None:
        return "", 0
    return str(content), 0


def _normalize_messages(conversation):
    if isinstance(conversation, str):
        return [{"role": "user", "content": conversation}]
    if isinstance(conversation, list):
        if conversation and isinstance(conversation[0], dict):
            return conversation
        if not conversation:
            return []
    raise ValueError("conversation must be a string or a list of role/content messages")


def _render_messages(messages, add_generation_prompt, eos_token):
    chunks = [BOS_TOKEN]
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each conversation message must be a mapping")
        role = str(message.get("role", "user")).lower()
        text, image_count = _content_parts(message.get("content"))
        if role == "system":
            chunks.append(text + "\n")
        elif role == "user":
            chunks.append("User: " + IMAGE_TRIPLE * image_count + text + "\n")
        elif role == "assistant":
            chunks.append("Assistant:\n" + text + eos_token)
        else:
            raise ValueError(f"Unsupported message role {role!r}")
    if add_generation_prompt:
        chunks.append("Assistant:\n")
    return "".join(chunks)


def _is_batch_conversation(conversation):
    return (
        isinstance(conversation, list)
        and bool(conversation)
        and isinstance(conversation[0], (list, tuple))
    )


class PaddleOCRVLProcessor(ProcessorMixin):
    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template=chat_template)
        self.image_placeholder = IMAGE_PLACEHOLDER_TOKEN
        self.image_token = getattr(tokenizer, "image_token", IMAGE_PLACEHOLDER_TOKEN)
        self.video_token = getattr(tokenizer, "video_token", VIDEO_PLACEHOLDER_TOKEN)
        self.vision_start_token = IMAGE_START_TOKEN
        self.vision_end_token = IMAGE_END_TOKEN
        self.image_token_id = getattr(tokenizer, "image_token_id", None)
        if self.image_token_id is None and hasattr(tokenizer, "convert_tokens_to_ids"):
            self.image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER_TOKEN)
        self.vision_start_token_id = getattr(tokenizer, "vision_start_token_id", None)
        if self.vision_start_token_id is None and hasattr(tokenizer, "convert_tokens_to_ids"):
            self.vision_start_token_id = tokenizer.convert_tokens_to_ids(IMAGE_START_TOKEN)
        self.vision_end_token_id = getattr(tokenizer, "vision_end_token_id", None)
        if self.vision_end_token_id is None and hasattr(tokenizer, "convert_tokens_to_ids"):
            self.vision_end_token_id = tokenizer.convert_tokens_to_ids(IMAGE_END_TOKEN)
        self.video_token_id = getattr(tokenizer, "video_token_id", None)
        if self.video_token_id is None and hasattr(tokenizer, "convert_tokens_to_ids"):
            self.video_token_id = tokenizer.convert_tokens_to_ids(VIDEO_PLACEHOLDER_TOKEN)

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "pixel_values", "image_grid_thw"]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, config=None, tokenizer=None, **kwargs):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        model_config = config
        image_processor_override = kwargs.pop("image_processor", None)
        chat_template = kwargs.pop("chat_template", None)
        return_unused = kwargs.pop("return_unused_kwargs", False)
        transport_names = (
            "cache_dir", "force_download", "local_files_only", "token", "revision", "subfolder",
        )
        transport = {name: kwargs[name] for name in transport_names if name in kwargs}

        processor_path = cached_file(
            pretrained_model_name_or_path,
            "processor_config.json",
            _raise_exceptions_for_missing_entries=False,
            **transport,
        )
        data = {}
        if processor_path is not None:
            with open(processor_path, encoding="utf-8") as stream:
                data = json.load(stream)

        if image_processor_override is not None:
            image_processor = image_processor_override
        else:
            try:
                image_processor = PaddleOCRVLImageProcessor.from_pretrained(
                    pretrained_model_name_or_path, **transport
                )
            except OSError:
                component = data.get("image_processor")
                if not isinstance(component, dict):
                    raise
                image_processor = PaddleOCRVLImageProcessor.from_dict(component)

        if tokenizer is None:
            if model_config is None:
                model_config = PaddleOCRVLConfig.from_pretrained(pretrained_model_name_or_path, **transport)
            tokenizer = load_hf_tokenizer(
                str(pretrained_model_name_or_path),
                model_config=model_config,
                config=model_config,
                trust_remote_code=False,
                **kwargs,
            )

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
            else:
                chat_template = data.get("chat_template", getattr(tokenizer, "chat_template", None))
        processor = cls(tokenizer=tokenizer, image_processor=image_processor, chat_template=chat_template)
        if return_unused:
            return processor, {}
        return processor

    def save_pretrained(self, save_directory, push_to_hub: bool = False, **kwargs):
        if push_to_hub:
            raise NotImplementedError("GPT-QModel does not upload processors from save_pretrained")
        files = super().save_pretrained(save_directory, push_to_hub=push_to_hub, **kwargs)
        image_files = self.image_processor.save_pretrained(save_directory)
        return list(files) + list(image_files or [])

    @staticmethod
    def process_vision_info(conversations):
        if isinstance(conversations, dict):
            conversations = [conversations]
        if isinstance(conversations, list) and conversations and isinstance(conversations[0], dict):
            conversations = [conversations]
        images = []
        for conversation in conversations:
            if isinstance(conversation, str):
                continue
            if isinstance(conversation, dict):
                conversation = [conversation]
            for message in conversation:
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, list):
                    continue
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if not ("image" in item or "image_url" in item or item.get("type") in ("image", "image_url")):
                        continue
                    value = item.get("image", item.get("image_url", item.get("url")))
                    if isinstance(value, dict):
                        value = value.get("url", value.get("image", value))
                    if isinstance(value, Image.Image):
                        images.append(value)
                    elif isinstance(value, (np.ndarray,)) or hasattr(value, "dim"):
                        images.append(value)
                    elif isinstance(value, str):
                        images.append(fetch_image({"image": value}))
                    else:
                        raise ValueError(f"Unsupported image content {value!r}")
        return images or None

    def apply_chat_template(
        self,
        conversation,
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
        **kwargs,
    ):
        batch = _is_batch_conversation(conversation)
        conversations = conversation if batch else [conversation]
        eos_token = getattr(self.tokenizer, "eos_token", None) or EOS_TOKEN_DEFAULT
        rendered = []
        for item in conversations:
            messages = _normalize_messages(item)
            rendered.append(_render_messages(messages, add_generation_prompt, eos_token))
        if not tokenize:
            return rendered if batch else rendered[0]
        token_kwargs = dict(kwargs)
        token_kwargs["add_special_tokens"] = False
        encoded = self(
            text=rendered if batch else rendered[0],
            images=self.process_vision_info(conversations),
            **token_kwargs,
        )
        if return_dict:
            return encoded
        ids = encoded["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if batch:
            return ids
        if ids and isinstance(ids[0], list):
            return ids[0]
        return ids

    def _grids_from_result(self, result):
        grid = result.get("image_grid_thw")
        if grid is None:
            return []
        if hasattr(grid, "tolist"):
            grid = grid.tolist()
        return [[int(value) for value in row] for row in grid]

    def _expand_text(self, text: str, grids: list[list[int]], cursor: int) -> tuple[str, int]:
        marker = self.image_placeholder
        if marker not in text:
            return text, cursor
        parts = text.split(marker)
        expanded = [parts[0]]
        for part in parts[1:]:
            if cursor >= len(grids):
                raise ValueError("image placeholder count exceeds image count")
            frame, height, width = grids[cursor]
            cursor += 1
            merge = getattr(self.image_processor, "merge_size", 2)
            count = (frame * height * width) // (merge * merge)
            if count <= 0:
                raise ValueError("Image grid produces no visual placeholder tokens")
            expanded.append(marker * count)
            expanded.append(part)
        return "".join(expanded), cursor

    def __call__(
        self,
        images=None,
        text=None,
        videos=None,
        audio=None,
        return_tensors=None,
        **kwargs,
    ):
        if videos is not None:
            raise ValueError("PaddleOCR-VL does not support video inputs")
        if audio is not None:
            raise ValueError("PaddleOCR-VL does not support audio inputs")

        data = {}
        grids = []
        if images is not None:
            image_result = self.image_processor(images, return_tensors=return_tensors)
            grids = self._grids_from_result(image_result)
            data["pixel_values"] = image_result["pixel_values"]
            data["image_grid_thw"] = image_result["image_grid_thw"]

        if text is not None:
            if isinstance(text, str):
                texts = [text]
            elif isinstance(text, list) and text and isinstance(text[0], str):
                texts = list(text)
            else:
                raise ValueError("text must be a string or a list of strings")
            expanded = []
            cursor = 0
            for sample in texts:
                sample_expanded, cursor = self._expand_text(sample, grids, cursor)
                expanded.append(sample_expanded)
            if cursor != len(grids):
                raise ValueError(
                    f"Found {len(grids)} images but {cursor} image placeholders in the text batch"
                )
            tokenizer_kwargs = dict(kwargs)
            tokenizer_kwargs["add_special_tokens"] = False
            if return_tensors is not None:
                tokenizer_kwargs["return_tensors"] = return_tensors
            tokenized = self.tokenizer(expanded, **tokenizer_kwargs)
            if hasattr(tokenized, "items"):
                data.update(tokenized)
            else:
                data["input_ids"] = tokenized
        elif grids:
            raise ValueError("Images were supplied without prompt text")
        return BatchFeature(data=data, tensor_type=return_tensors)


__all__ = [
    "BOS_TOKEN",
    "EOS_TOKEN_DEFAULT",
    "IMAGE_END_TOKEN",
    "IMAGE_PLACEHOLDER_TOKEN",
    "IMAGE_START_TOKEN",
    "IMAGE_TRIPLE",
    "PaddleOCRVLProcessor",
]
