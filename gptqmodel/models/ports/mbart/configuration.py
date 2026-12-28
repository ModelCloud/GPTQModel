# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the released flat mBART config for the pre-norm stacks."""

from ..speech_to_text.configuration import FairseqStackConfig


class MBartStackConfig(FairseqStackConfig):
    model_type = "mbart_stack"

    @classmethod
    def from_mbart(cls, config, *, decoder=False):
        return cls.from_parent(config, decoder=decoder, attn_implementation=config._attn_implementation)
