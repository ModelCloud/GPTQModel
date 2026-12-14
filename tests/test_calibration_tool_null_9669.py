# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tool schemas with an explicit JSON ``null`` must tokenize like inference.

``_normalize_template_input_value`` strips ``None`` entries that Arrow injects
when it unifies a ``tools`` struct column. It used to strip every ``None``,
including the valid ``{"default": null}`` / ``{"const": null}`` that
Pydantic-style function schemas carry. Calibration then rendered a tool block
without those entries, so its token IDs differed from
``apply_chat_template(..., tokenize=True)`` (#9669).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch

from gptqmodel.utils.calibration import (
    _normalize_template_input_value,
    prepare_calibration_dataset,
)


MESSAGES = [{"role": "user", "content": "What's the weather in Paris?"}]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "default": None},
                    "precision": {"const": None},
                },
                "required": ["city"],
            },
        },
    }
]


class _ToolTokenizer:
    """Deterministic tokenizer that renders ``tools`` as JSON."""

    chat_template = "{{ messages }}"
    pad_token_id = 0
    padding_side = "right"
    truncation_side = "right"

    def __init__(self):
        self.seen_tools = []

    def apply_chat_template(
        self,
        messages,
        tools=None,
        tokenize=False,
        add_generation_prompt=False,
        **kwargs,
    ):
        self.seen_tools.append(tools)
        payload = {"messages": messages}
        if tools is not None:
            payload["tools"] = tools
        text = json.dumps(payload, ensure_ascii=False)
        if tokenize:
            return self(text, add_special_tokens=False)
        return text

    def __call__(self, text, add_special_tokens=True, return_tensors="pt"):
        ids = [ord(character) for character in text]
        if add_special_tokens:
            ids = [1, *ids]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(token)) for token in ids if int(token) != 1)


def _qmodel(tokenizer):
    return SimpleNamespace(
        tokenizer=tokenizer,
        support_batch_quantize=True,
        model=SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=8192),
        ),
    )


def _calibration_ids(tokenizer, tools):
    prepared = prepare_calibration_dataset(
        _qmodel(tokenizer),
        [{"messages": MESSAGES, "tools": tools}],
        batch_size=1,
        calibration_data_min_length=0,
    )
    return prepared[0]["input_ids"][0].tolist()


def _inference_ids(tokenizer, tools):
    encoded = tokenizer.apply_chat_template(
        MESSAGES,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
    )["input_ids"]
    return encoded[0].tolist() if torch.is_tensor(encoded) else list(encoded[0])


def test_calibration_keeps_explicit_schema_nulls_like_inference():
    tokenizer = _ToolTokenizer()

    calibration = _calibration_ids(tokenizer, TOOLS)
    inference = _inference_ids(tokenizer, TOOLS)

    assert calibration == inference
    # The red/green signal: inference renders both explicit nulls.
    rendered = json.dumps(tokenizer.seen_tools[0])
    assert '"default": null' in rendered
    assert '"const": null' in rendered


def test_calibration_still_strips_arrow_injected_property_nulls():
    # Arrow unified the struct schema across rows, so a row that only declares
    # ``city`` gains ``"precision": None`` from a sibling row. It must render
    # like the row that never carried the injected key.
    padded = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "precision": None,
                    },
                },
            },
        }
    ]
    original = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]

    tokenizer = _ToolTokenizer()
    assert _calibration_ids(tokenizer, padded) == _calibration_ids(tokenizer, original)


def test_property_named_default_that_is_padding_is_still_dropped():
    # A property literally named ``default`` is not a JSON-Schema value keyword.
    # Arrow padding under ``properties`` must still be removed.
    value = {
        "type": "object",
        "properties": {
            "default": None,
            "city": {"type": "string", "default": None},
        },
    }

    assert _normalize_template_input_value(value) == {
        "type": "object",
        "properties": {"city": {"type": "string", "default": None}},
    }
