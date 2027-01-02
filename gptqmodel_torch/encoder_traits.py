# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Encoder inputs consumed before decoder prefill."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EncoderInputTraits:
    primary: str
    optional: tuple[str, ...] = ()

    @property
    def accepted_inputs(self):
        return (self.primary, *self.optional)

    def select(self, arguments):
        return {k: arguments[k] for k in self.accepted_inputs if k in arguments}


TEXT_ENCODER = EncoderInputTraits("input_ids", ("attention_mask", "inputs_embeds"))


@dataclass(frozen=True, slots=True, kw_only=True)
class EncoderOutputTraits:
    """Interface between a source encoder and a decoder consuming its states."""

    width: int
    layout: str = "batch_sequence_hidden"
    mask: str = "none"

    def __post_init__(self):
        if self.width <= 0:
            raise ValueError("Encoder width must be positive")


@dataclass(frozen=True, slots=True)
class ModalityBinding:
    """One feature source and its placeholder convention across generation phases."""

    name: str
    inputs_field: str
    encoder_field: str
    token_field: str
    slice_rows: Callable | None = None


VISUAL_BINDINGS = (
    ModalityBinding("image", "image_inputs", "get_image_features", "image_token_id"),
    ModalityBinding("video", "video_inputs", "get_video_features", "video_token_id"),
)
