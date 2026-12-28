# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Build interleaved IDEFICS prompts using Tokenicer and native image transforms."""

from urllib.parse import urlsplit

import torch

from ..blip.processing import BlipImageProcessor
from ..runtime import BatchFeature, ProcessorMixin


_IMAGE = "<image>"
_BOUNDARY = "<fake_token_around_image>"
_END_OF_UTTERANCE = "<end_of_utterance>"


class IdeficsImageProcessor(BlipImageProcessor):
    size = {"height": 224, "width": 224}
    image_num_channels = 3

    def __init__(self, image_size=None, **kwargs):
        if image_size is not None:
            kwargs["size"] = {"height": image_size, "width": image_size}
        super().__init__(**kwargs)


def _prompt_segments(text, images):
    if images is None:
        if isinstance(text, str):
            return [[text]]
        if isinstance(text, (list, tuple)) and text:
            return text if all(isinstance(row, (list, tuple)) for row in text) else [text]
        raise ValueError("Supply IDEFICS text, an interleaved prompt or images")

    image_rows = images if isinstance(images, (list, tuple)) else [images]
    if not image_rows:
        raise ValueError("Supply at least one image row")
    if text is None:
        text = [""] * len(image_rows)
    elif isinstance(text, str):
        text = [text]
    if len(text) != len(image_rows) or not all(isinstance(row, str) for row in text):
        raise ValueError("Supply one text prompt per image row")
    return [
        [prompt, *row] if isinstance(row, (list, tuple)) else [row, prompt]
        for row, prompt in zip(image_rows, text)
    ]


def _image_visibility(input_ids, image_token_id, eos_token_id, image_counts, slots):
    # The last image applies through EOS, then visibility stays off until another image.
    locations = torch.arange(input_ids.size(1), device=input_ids.device)
    placeholders = input_ids == image_token_id
    image_index = placeholders.long().cumsum(dim=-1) - 1
    last_image = torch.where(placeholders, locations, -1).cummax(dim=-1).values
    ends = input_ids == eos_token_id
    previous_eos = torch.where(ends, locations, -1).cummax(dim=-1).values
    previous_eos = torch.cat((previous_eos.new_full((input_ids.size(0), 1), -1), previous_eos[:, :-1]), dim=-1)
    valid = (last_image > previous_eos) & (image_index < image_counts[:, None])
    return valid.unsqueeze(-1) & (image_index.unsqueeze(-1) == torch.arange(slots, device=input_ids.device))


class IdeficsProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer, **kwargs):
        super().__init__(image_processor, tokenizer, **kwargs)
        self.image_token_id = tokenizer.convert_tokens_to_ids(_IMAGE)

    def __call__(self, images=None, text=None, *, add_eos_token=False, add_end_of_utterance_token=None,
                 padding=True, return_tensors="pt", **kwargs):
        if return_tensors != "pt":
            raise ValueError("IDEFICS processor output requires return_tensors='pt'")
        prompts = _prompt_segments(text, images)
        image_options = kwargs.pop("images_kwargs", {})
        text_options = {**kwargs.pop("text_kwargs", {}), **kwargs}
        if add_end_of_utterance_token is None:
            extra_tokens = self.tokenizer.special_tokens_map.get("additional_special_tokens", ())
            add_end_of_utterance_token = _END_OF_UTTERANCE in extra_tokens

        texts, image_rows = [], []
        for row in prompts:
            parts, row_images = [self.tokenizer.bos_token], []
            previous_was_text = False
            for index, part in enumerate(row):
                if isinstance(part, str):
                    part = part.strip(" ")
                    url = urlsplit(part) if part.startswith(("http://", "https://")) and " " not in part else None
                    if url and url.scheme in ("http", "https") and url.netloc:
                        part = self.image_processor.fetch_images(part)
                if isinstance(part, str):
                    if index and add_end_of_utterance_token and previous_was_text:
                        parts.append(_END_OF_UTTERANCE)
                    parts.append(part)
                else:
                    if index == 0 or previous_was_text:
                        parts.append(_BOUNDARY)
                    parts.extend((_IMAGE, _BOUNDARY))
                    row_images.append(part)
                previous_was_text = isinstance(part, str)
            if add_eos_token:
                parts.append(self.tokenizer.eos_token)
            texts.append("".join(parts))
            image_rows.append(row_images)

        text_options.update(add_special_tokens=False, padding=padding, return_tensors="pt", return_attention_mask=True)
        encoding = self.tokenizer(texts, **text_options)
        input_ids = encoding["input_ids"]
        image_counts = input_ids.new_tensor([len(row) for row in image_rows])
        counts = image_counts.minimum((input_ids == self.image_token_id).long().sum(-1)).tolist()
        slots = max(1, max(len(row) for row in image_rows))
        pixel_values = None
        for index, count in enumerate(counts):
            if count:
                row = self.image_processor(image_rows[index][:count], **{**image_options, "return_tensors": "pt"})
                pixels = row["pixel_values"]
                if pixel_values is None:
                    pixel_values = pixels.new_zeros(len(texts), slots, *pixels.shape[1:])
                pixel_values[index, :count] = pixels
        if pixel_values is None:
            pixel_values = torch.zeros(
                len(texts), slots, self.image_processor.image_num_channels,
                self.image_processor.size.height, self.image_processor.size.width,
            )
        return BatchFeature({
            "input_ids": input_ids,
            "attention_mask": encoding["attention_mask"],
            "pixel_values": pixel_values,
            "image_attention_mask": _image_visibility(
                input_ids, self.image_token_id, self.tokenizer.eos_token_id, image_counts, slots,
            ),
        })

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "pixel_values", "image_attention_mask"]
