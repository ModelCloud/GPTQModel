# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unsupported attention implementations are rejected during model construction."""

import pytest

from gptqmodel.models.ports.instella import InstellaConfig, InstellaForCausalLM


def _config():
    return InstellaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )


@pytest.mark.parametrize(
    ("implementation", "match"),
    [("flash_attention_2", "Flash Attention 2"), ("flex_attention", "flex_attention")],
)
def test_unsupported_attention_implementations_are_rejected(implementation, match):
    with pytest.raises(ValueError, match=match):
        InstellaForCausalLM._from_config(_config(), attn_implementation=implementation)
