# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .loss import aligned_cross_entropy
from .outputs import MultipleChoiceModelOutput


def flatten_choices(input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                    inputs_embeds=None, **extra_inputs):
    """Run each candidate as a separate sequence while preserving example order."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Provide exactly one of input_ids or inputs_embeds")
    tokens = input_ids if input_ids is not None else inputs_embeds
    if tokens.ndim != (3 if input_ids is not None else 4) or not all(tokens.shape):
        raise ValueError("Multiple choice requires nonempty [batch, choices, tokens] axes")
    inputs = {"input_ids": input_ids, "inputs_embeds": inputs_embeds, "attention_mask": attention_mask,
              "token_type_ids": token_type_ids, "position_ids": position_ids, **extra_inputs}
    flattened = {}
    for name, value in inputs.items():
        if value is None:
            continue
        if name != "inputs_embeds" and value.shape != tokens.shape[:3]:
            raise ValueError(f"{name} must match [batch, choices, tokens]")
        flattened[name] = value.flatten(0, 1)
    return tokens.shape[1], flattened


def multiple_choice_output(scores, choices, encoded, labels=None):
    """Group one score per candidate and retain the encoder's flattened diagnostics."""
    logits = scores.reshape(-1, choices)
    return MultipleChoiceModelOutput(
        loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
        logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
    )
