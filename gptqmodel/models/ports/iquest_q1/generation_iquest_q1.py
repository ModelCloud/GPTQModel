# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released IQuest-Q1 generation defaults."""

from __future__ import annotations

from ..runtime import GenerationConfig


class IQuestQ1GenerationConfig(GenerationConfig):
    """Generation defaults carried by the released IQuest-Q1 model."""

    def __init__(self, **kwargs):
        kwargs.setdefault("do_sample", True)
        kwargs.setdefault("eos_token_id", [0])
        kwargs.setdefault("pad_token_id", 0)
        kwargs.setdefault("top_k", 20)
        kwargs.setdefault("top_p", 0.95)
        kwargs.setdefault("temperature", 1.0)
        kwargs.setdefault("use_cache", True)
        super().__init__(**kwargs)

    @classmethod
    def from_model_config(cls, model_config):
        data = (
            model_config.to_dict()
            if not isinstance(model_config, dict)
            else dict(model_config)
        )
        eos = data.get("eos_token_id", [0])
        if eos is None:
            eos = [0]
        if isinstance(eos, int):
            eos = [eos]
        pad = data.get("pad_token_id")
        if pad is None:
            pad = 0
        values = {
            "bos_token_id": data.get("bos_token_id"),
            "eos_token_id": eos,
            "pad_token_id": pad,
            "use_cache": data.get("use_cache", True),
        }
        return cls(**values)


__all__ = ["IQuestQ1GenerationConfig"]
