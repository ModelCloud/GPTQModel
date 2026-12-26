# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-tokenizer bridge for the Step3-VL-10B family."""

from __future__ import annotations

from ..native.auto import NativeTokenizer


class Step3VLTokenizer(NativeTokenizer):
    """Resolve the checkpoint tokenizer through the shared Tokenicer."""

    @classmethod
    def from_pretrained(cls, model_id_or_path, *, model_type=None, **kwargs):
        kwargs.pop("trust_remote_code", None)
        return super().from_pretrained(
            model_id_or_path, model_type=model_type, **kwargs
        )


__all__ = ["Step3VLTokenizer"]
