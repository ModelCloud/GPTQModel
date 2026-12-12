# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every port's rotary embedding follows the one shared standard.

The standard lives in ``gptqmodel/models/ports/rotary.py``. A family declares
its variation through ``layout`` and ``compute_frequencies``; it does not
re-register the frequency buffers or rebuild the cos/sin phase. These tests
pin both the inheritance contract and the numeric contract for the families
that have been migrated, including the interleaved and partial-rotation
variants.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.native.cohere.modeling_cohere import CohereRotaryEmbedding
from gptqmodel.models.ports.native.gemma.modeling_gemma import GemmaRotaryEmbedding
from gptqmodel.models.ports.native.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
from gptqmodel.models.ports.native.gpt_neox.modeling_gpt_neox import GPTNeoXRotaryEmbedding
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaRotaryEmbedding
from gptqmodel.models.ports.native.mistral.modeling_mistral import MistralRotaryEmbedding
from gptqmodel.models.ports.native.phi.modeling_phi import PhiRotaryEmbedding
from gptqmodel.models.ports.native.starcoder2.modeling_starcoder2 import Starcoder2RotaryEmbedding
from gptqmodel.models.ports.rotary import INTERLEAVED, PatternRotaryEmbedding, RotaryEmbedding


SINGLE_PATTERN = (
    LlamaRotaryEmbedding,
    MistralRotaryEmbedding,
    GemmaRotaryEmbedding,
    GPTNeoXRotaryEmbedding,
    PhiRotaryEmbedding,
    Starcoder2RotaryEmbedding,
    CohereRotaryEmbedding,
)


def _config(**overrides):
    values = {
        "max_position_embeddings": 128,
        "head_dim": 8,
        "hidden_size": 32,
        "attention_heads": 4,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _reference(position_ids, inv_freq, dtype, scaling, *, interleaved):
    phase = position_ids.float().unsqueeze(-1) * inv_freq.float()
    angles = phase.repeat_interleave(2, dim=-1) if interleaved else torch.cat((phase, phase), dim=-1)
    return (angles.cos() * scaling).to(dtype), (angles.sin() * scaling).to(dtype)


def test_rotary_classes_share_one_base():
    for cls in SINGLE_PATTERN:
        assert issubclass(cls, RotaryEmbedding), cls.__name__
    assert issubclass(Gemma3RotaryEmbedding, PatternRotaryEmbedding)
    assert CohereRotaryEmbedding.layout == INTERLEAVED


@pytest.mark.parametrize("cls", SINGLE_PATTERN)
def test_single_pattern_forward_matches_the_declared_layout(cls):
    module = cls(_config())
    position_ids = torch.arange(5)
    cos, sin = module(torch.zeros(1, 5, 8), position_ids)
    expected_cos, expected_sin = _reference(
        position_ids,
        module.inv_freq,
        torch.float32,
        module.attention_scaling,
        interleaved=module.layout == INTERLEAVED,
    )
    torch.testing.assert_close(cos, expected_cos)
    torch.testing.assert_close(sin, expected_sin)


def test_default_frequencies_honor_partial_rotation():
    module = GPTNeoXRotaryEmbedding(
        _config(rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5})
    )
    width = 4  # head_dim 8 * 0.5
    powers = torch.arange(0, width, 2, dtype=torch.float32) / width
    expected = (10000.0 ** powers).reciprocal()
    torch.testing.assert_close(module.inv_freq, expected)
    assert module.inv_freq.numel() == width // 2


def test_pattern_forward_selects_the_layer_type():
    config = _config(
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 500000.0},
        },
    )
    module = Gemma3RotaryEmbedding(config)
    position_ids = torch.arange(4)
    sliding_cos, _ = module(torch.zeros(1, 4, 8), position_ids, "sliding_attention")
    full_cos, _ = module(torch.zeros(1, 4, 8), position_ids, "full_attention")
    assert not torch.equal(sliding_cos, full_cos)
    torch.testing.assert_close(
        sliding_cos,
        _reference(position_ids, module.get_buffer("sliding_attention_inv_freq"), torch.float32,
                   module.attention_scaling["sliding_attention"], interleaved=False)[0],
    )


def test_reset_frequencies_rebuilds_the_buffers():
    module = LlamaRotaryEmbedding(_config())
    expected = module.inv_freq.clone()
    with torch.no_grad():
        module.inv_freq.zero_()
        module.original_inv_freq.zero_()
        module.reset_frequencies()
    torch.testing.assert_close(module.inv_freq, expected)
    torch.testing.assert_close(module.original_inv_freq, expected)
