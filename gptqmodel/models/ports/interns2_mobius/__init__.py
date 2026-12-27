# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Intern-S2-Mobius native port with lazy package exports."""

from __future__ import annotations

import importlib


_EXPORTS = {}
_EXPORTS.update({
    "InternS2MobiusConfig": ".configuration_interns2_mobius",
    "InternS2MobiusTextConfig": ".configuration_interns2_mobius",
    "InternS2MobiusVisionConfig": ".configuration_interns2_mobius",
})
_EXPORTS.update({
    "InternS2MobiusForCausalLM": ".modeling_interns2_mobius",
    "InternS2MobiusForConditionalGeneration": ".modeling_interns2_mobius",
    "InternS2MobiusModel": ".modeling_interns2_mobius",
    "InternS2MobiusTextModel": ".modeling_interns2_mobius",
    "InternS2MobiusVisionModel": ".modeling_interns2_mobius",
})
_EXPORTS.update({
    "InternS2MobiusImageProcessor": ".processing_interns2_mobius",
    "InternS2MobiusProcessor": ".processing_interns2_mobius",
    "InternS2MobiusVideoProcessor": ".processing_interns2_mobius",
    "InternS1Tokenizer": ".tokenization_interns2_mobius",
    "InternS2MobiusTokenizer": ".tokenization_interns2_mobius",
})

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value
