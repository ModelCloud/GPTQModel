# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Encoder inputs consumed before decoder prefill."""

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
