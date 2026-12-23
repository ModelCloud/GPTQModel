# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi-3-small special IDs shared by the tokenizer and the output mask."""


# The release fills the gap before EOS with dummy_id_2, then continues
# numbering around the chat markers and cl100k end-of-prompt token.
_DUMMY_SLOTS = (100264, 100265, 100256, *range(100267, 100276), *range(100277, 100352))
SPECIAL_TOKENS = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|system|>": 100261,
    "<|user|>": 100262,
    "<|assistant|>": 100263,
    "<|end|>": 100266,
    "<|endofprompt|>": 100276,
    **{f"<|dummy_id_{i}|>": slot for i, slot in enumerate(_DUMMY_SLOTS)},
}
SPECIAL_IDS = frozenset(SPECIAL_TOKENS.values())
DUMMY_IDS = tuple(
    sorted(
        slot for token, slot in SPECIAL_TOKENS.items()
        if token.startswith(("<|dummy_id_", "<|fim_")) or token == "<|endofprompt|>"
    )
)
