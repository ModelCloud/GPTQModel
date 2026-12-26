# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Generation configuration for Clover block diffusion."""

from __future__ import annotations

import math
from typing import Any

from ..runtime import GenerationConfig


class CloverGenerationConfig(GenerationConfig):
    """Released generation defaults plus Clover's block-diffusion controls."""

    def __init__(self, **kwargs):
        self.presence_penalty = kwargs.pop("presence_penalty", 0.0)
        self.frequency_penalty = kwargs.pop("frequency_penalty", 0.0)
        self.dllm_length_penalty = kwargs.pop("dllm_length_penalty", 0.0)
        self.dllm_length_penalty_start = kwargs.pop("dllm_length_penalty_start", 0)
        self.dllm_length_penalty_window = kwargs.pop("dllm_length_penalty_window", 1)
        self.dllm_think_end_bias = kwargs.pop("dllm_think_end_bias", 0.0)
        self.dllm_think_end_start = kwargs.pop("dllm_think_end_start", 0)
        self.dllm_think_end_window = kwargs.pop("dllm_think_end_window", 1)
        self.dllm_think_end_token_id = kwargs.pop("dllm_think_end_token_id", None)
        self.threshold = kwargs.pop("threshold", None)
        self.block_size = kwargs.pop("block_size", None)

        kwargs.setdefault("do_sample", False)
        kwargs.setdefault("use_cache", True)
        kwargs.setdefault("temperature", 1.0)
        kwargs.setdefault("top_k", None)
        kwargs.setdefault("top_p", 1.0)
        kwargs.setdefault("repetition_penalty", 1.0)
        if kwargs.get("repetition_penalty") is None:
            kwargs["repetition_penalty"] = 1.0
        super().__init__(**kwargs)

    @classmethod
    def from_model_config(cls, model_config):
        data = model_config.to_dict() if not isinstance(model_config, dict) else dict(model_config)
        names = ("bos_token_id", "eos_token_id", "pad_token_id")
        values = {name: data.get(name) for name in names}
        values["do_sample"] = False
        values["use_cache"] = data.get("use_cache", True)
        return cls(**values)

    def validate(self, strict=False, user_set_attributes=None):
        super().validate(
            strict=strict,
            user_set_attributes=user_set_attributes,
        )
        for name in ("presence_penalty", "frequency_penalty", "repetition_penalty",
                     "dllm_length_penalty", "dllm_think_end_bias"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        for name in ("dllm_length_penalty_start", "dllm_length_penalty_window",
                     "dllm_think_end_start", "dllm_think_end_window"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
        for name in ("dllm_length_penalty_window", "dllm_think_end_window"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("dllm_length_penalty_start", "dllm_think_end_start"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("dllm_length_penalty", "dllm_think_end_bias"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if not 0.0 < float(self.repetition_penalty) <= 2.0:
            raise ValueError("repetition_penalty must be in (0, 2]")
        if not -2.0 <= float(self.presence_penalty) <= 2.0:
            raise ValueError("presence_penalty must be in [-2, 2]")
        if not -2.0 <= float(self.frequency_penalty) <= 2.0:
            raise ValueError("frequency_penalty must be in [-2, 2]")
        if self.dllm_think_end_token_id is not None:
            if not isinstance(self.dllm_think_end_token_id, int) or isinstance(self.dllm_think_end_token_id, bool):
                raise ValueError("dllm_think_end_token_id must be an integer")

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs):
        return super().from_dict(config_dict, **kwargs)


__all__ = ["CloverGenerationConfig"]
