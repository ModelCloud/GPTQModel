# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi-VL conversation rendering, image expansion and processor boundary."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from .image_processing_kimi_vl import KimiVLImageProcessor


_DEFAULT_SYSTEM = "You are a helpful assistant"
_IMAGE_MARKER = (
    "<|media_start|>image<|media_content|><|media_pad|><|media_end|>"
)
_ROLE_PREFIX = {
    "system": "<|im_system|>system<|im_middle|>",
    "user": "<|im_user|>user<|im_middle|>",
    "assistant": "<|im_assistant|>assistant<|im_middle|>",
}
_TURN_END = "<|im_end|>"
_ASSISTANT_PROMPT = "<|im_assistant|>assistant<|im_middle|>"


class KimiVLProcessor:
    """Render Kimi-VL chat turns and expand media placeholders by merged cells."""

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        config=None,
        chat_template=None,
        **kwargs,
    ):
        if image_processor is None or tokenizer is None:
            raise ValueError("KimiVLProcessor requires image_processor and tokenizer")
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.config = config
        self.chat_template = chat_template
        self.extra_kwargs = kwargs

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *,
        config=None,
        tokenizer=None,
        image_processor=None,
        **kwargs,
    ):
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        if config is None:
            from .configuration_kimi_vl import KimiVLConfig

            config = KimiVLConfig.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
        if image_processor is None:
            image_processor = KimiVLImageProcessor.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
        if tokenizer is None:
            from .tokenization_kimi_vl import KimiVLTokenizer

            tokenizer = KimiVLTokenizer.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
        elif not hasattr(tokenizer, "encode") and hasattr(tokenizer, "tokenizer"):
            tokenizer = tokenizer.tokenizer
        chat_template = kwargs.pop("chat_template", None)
        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            config=config,
            chat_template=chat_template,
        )

    def save_pretrained(self, save_directory, **kwargs):
        root = Path(save_directory)
        root.mkdir(parents=True, exist_ok=True)
        self.image_processor.save_pretrained(root)
        self.tokenizer.save_pretrained(root, **kwargs)
        if self.config is not None and hasattr(self.config, "save_pretrained"):
            self.config.save_pretrained(root)
        return root

    def _content_parts(self, content):
        if isinstance(content, str):
            return content, []
        if isinstance(content, list):
            text_parts = []
            inline_images = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Conversation content parts must be mappings")
                kind = part.get("type")
                if kind == "text":
                    value = part.get("text")
                    if not isinstance(value, str):
                        raise ValueError("Text content parts require a string 'text'")
                    text_parts.append(value)
                elif kind in ("image", "image_url"):
                    text_parts.append(_IMAGE_MARKER)
                    inline_images.append(part)
                else:
                    raise ValueError(f"Unsupported content part type: {kind!r}")
            return "".join(text_parts), inline_images
        raise ValueError("Message content must be a string or a list of content parts")

    def _render(self, messages, add_generation_prompt):
        if not isinstance(messages, (list, tuple)) or not messages:
            raise ValueError("Conversation must contain at least one message")
        has_system = any(
            isinstance(message, dict) and message.get("role") == "system"
            for message in messages
        )
        rendered = []
        media_count = 0
        inline_images = []
        if not has_system:
            rendered.append(
                f"{_ROLE_PREFIX['system']}{_DEFAULT_SYSTEM}{_TURN_END}"
            )
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("Each message must be a mapping")
            role = message.get("role")
            if role not in _ROLE_PREFIX:
                raise ValueError(f"Unsupported chat role: {role!r}")
            content, images = self._content_parts(message.get("content", ""))
            if content:
                rendered.append(f"{_ROLE_PREFIX[role]}{content}{_TURN_END}")
            else:
                rendered.append(f"{_ROLE_PREFIX[role]}{_TURN_END}")
            media_count += content.count(_IMAGE_MARKER)
            inline_images.extend(images)
        if add_generation_prompt:
            rendered.append(_ASSISTANT_PROMPT)
        return "".join(rendered), media_count, inline_images

    def _media_placeholder_id(self) -> int:
        try:
            ids = self.tokenizer.encode(
                "<|media_pad|>", add_special_tokens=False
            )
            if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], int):
                return ids[0]
        except (TypeError, ValueError):
            pass
        if self.config is not None:
            return int(self.config.media_placeholder_token_id)
        raise ValueError("Cannot resolve the Kimi-VL media placeholder token ID")

    def _prepare_images(self, images):
        if images is None:
            return None
        if isinstance(images, (Image.Image, str, dict)):
            images = [images]
        elif not isinstance(images, (list, tuple)):
            raise ValueError("images must be an image or a list of images")
        if not images:
            raise ValueError("images cannot be empty")
        return list(images)

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        return_dict=False,
        return_tensors=None,
        images=None,
        **kwargs,
    ):
        rendered, media_count, inline_images = self._render(
            messages, bool(add_generation_prompt)
        )
        if not tokenize:
            return rendered

        images = self._prepare_images(images)
        if images is None and inline_images:
            resolved = []
            for part in inline_images:
                value = part.get("image")
                if value is None:
                    value = part.get("image_url")
                if isinstance(value, dict):
                    value = value.get("url")
                if value is None:
                    raise ValueError("Media placeholder has no image payload")
                resolved.append(value)
            images = resolved

        image_count = 0 if images is None else len(images)
        if image_count != media_count:
            raise ValueError(
                "The number of media placeholders must match the supplied images"
            )

        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        if not isinstance(ids, list):
            ids = list(ids)
        media = None
        if images is not None:
            media = self.image_processor(images=images, return_tensors="pt")
            image_grid_hws = media["image_grid_hws"]
            merge = getattr(self.image_processor, "merge_kernel_size", (2, 2))
            if self.config is not None and not hasattr(self.image_processor, "merge_kernel_size"):
                merge = tuple(self.config.vision_config.merge_kernel_size)
            merge_height, merge_width = int(merge[0]), int(merge[1])
            cells = []
            for height, width in image_grid_hws.tolist():
                if height % merge_height or width % merge_width:
                    raise ValueError("Image grids must contain complete merge blocks")
                cells.append((height // merge_height) * (width // merge_width))
            pad_id = self._media_placeholder_id()
            positions = [index for index, value in enumerate(ids) if value == pad_id]
            if len(positions) != image_count:
                raise ValueError(
                    "Encoded media placeholders do not match the supplied image count"
                )
            expanded = []
            cursor = 0
            for index, value in enumerate(ids):
                if cursor < len(positions) and index == positions[cursor]:
                    expanded.extend([value] * cells[cursor])
                    cursor += 1
                else:
                    expanded.append(value)
            ids = expanded

        if return_tensors == "pt":
            result = {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }
            if media is not None:
                result["pixel_values"] = media["pixel_values"]
                result["image_grid_hws"] = media["image_grid_hws"]
            return result
        if return_dict or return_tensors:
            result = {
                "input_ids": [ids],
                "attention_mask": [[1] * len(ids)],
            }
            if media is not None:
                result["pixel_values"] = media["pixel_values"]
                result["image_grid_hws"] = media["image_grid_hws"].tolist()
            return result
        return ids


__all__ = ["KimiVLProcessor"]
