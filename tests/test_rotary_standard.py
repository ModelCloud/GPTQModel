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

from gptqmodel.models.ports.llada2.modeling_llada2_moe import LLaDA2MoeRotaryEmbedding
from gptqmodel.models.ports.native.cohere.modeling_cohere import CohereRotaryEmbedding
from gptqmodel.models.ports.native.gemma.modeling_gemma import GemmaRotaryEmbedding
from gptqmodel.models.ports.native.gemma3.configuration_gemma3 import Gemma3TextConfig
from gptqmodel.models.ports.native.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
from gptqmodel.models.ports.native.gpt_neox.modeling_gpt_neox import GPTNeoXRotaryEmbedding
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaRotaryEmbedding
from gptqmodel.models.ports.native.mistral.modeling_mistral import MistralRotaryEmbedding
from gptqmodel.models.ports.native.phi.modeling_phi import PhiRotaryEmbedding
from gptqmodel.models.ports.native.starcoder2.modeling_starcoder2 import Starcoder2RotaryEmbedding
from gptqmodel.models.ports.rotary import INTERLEAVED, PatternRotaryEmbedding, RotaryEmbedding
from gptqmodel.models.ports.xing4_0.modeling_xing4_0 import Xing4_0RotaryEmbedding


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


@pytest.mark.parametrize(
    ("cls", "partial", "output_dtype"),
    [(Xing4_0RotaryEmbedding, 1.0, torch.float32), (LLaDA2MoeRotaryEmbedding, 0.5, torch.bfloat16)],
)
def test_custom_ports_use_shared_batched_rotary_phase(cls, partial, output_dtype):
    module = cls(_config(
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": partial}
    ))
    positions = torch.tensor([[0, 13, 131071], [9, 220, 23456]])
    x = torch.zeros(2, 3, 8, dtype=torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = module(x, positions)
    width = int(8 * partial)
    frequencies = (10000.0 ** (torch.arange(0, width, 2, dtype=torch.float32) / width)).reciprocal()
    expected = _reference(positions, frequencies, output_dtype, 1.0, interleaved=False)
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == output_dtype
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert cls.forward is RotaryEmbedding.forward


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


def test_dynamic_pattern_growth_keeps_the_other_pattern_scaling():
    module = Gemma3RotaryEmbedding(Gemma3TextConfig(
        max_position_embeddings=8,
        head_dim=8,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0},
        },
    ))
    positions = torch.arange(12).unsqueeze(0)
    x = torch.zeros(1, 12, 8)
    sliding_before = module(x, positions, "sliding_attention")
    full_cos, full_sin = module(x, positions, "full_attention")
    base = 10000.0 * (2.0 * 12 / 8 - 1.0) ** (8 / 6)
    frequencies = (base ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8)).reciprocal()
    expected_cos, expected_sin = _reference(positions, frequencies, x.dtype, 1.0, interleaved=False)
    torch.testing.assert_close(full_cos, expected_cos)
    torch.testing.assert_close(full_sin, expected_sin)
    sliding_after = module(x, positions, "sliding_attention")
    for before, after in zip(sliding_before, sliding_after, strict=True):
        torch.testing.assert_close(after, before, rtol=0, atol=0)


def test_reset_frequencies_rebuilds_the_buffers():
    module = LlamaRotaryEmbedding(_config())
    expected = module.inv_freq.clone()
    with torch.no_grad():
        module.inv_freq.zero_()
        module.original_inv_freq.zero_()
        module.reset_frequencies()
    torch.testing.assert_close(module.inv_freq, expected)
    torch.testing.assert_close(module.original_inv_freq, expected)


def test_decoder_rotary_exports_every_consumer_symbol():
    """Every symbol a port imports from ``decoder_rotary`` must exist."""

    from gptqmodel.models.ports.llada2 import modeling_llada2_moe  # noqa: F401
    from gptqmodel.models.ports.mimo_v2 import modeling_mimo_v2  # noqa: F401
    from gptqmodel.models.ports.native import decoder_rotary
    from gptqmodel.models.ports.native.qwen3_vl import modeling_qwen3_vl  # noqa: F401

    for name in ("BatchedRotaryForward", "DecoderRotaryEmbedding", "default_rotary_frequencies"):
        assert hasattr(decoder_rotary, name), name


def test_batched_rotary_forward_matches_the_shared_phase():
    from gptqmodel.models.ports.rotary import BatchedRotaryForward

    class Module(BatchedRotaryForward):
        pass

    module = Module()
    module.inv_freq = LlamaRotaryEmbedding(_config()).inv_freq
    module.attention_scaling = 1.0
    module.rope_type = "default"
    position_ids = torch.arange(6).unsqueeze(0)
    cos, sin = module.forward(torch.zeros(1, 6, 8), position_ids)
    expected_cos, expected_sin = _reference(
        position_ids[0], module.inv_freq, torch.float32, 1.0, interleaved=False
    )
    torch.testing.assert_close(cos[0], expected_cos)
    torch.testing.assert_close(sin[0], expected_sin)


def test_dynamic_rope_steady_state_reads_sequence_length_once():
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig

    class ScalarReads(torch.utils._python_dispatch.TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    rope = LlamaRotaryEmbedding(LlamaConfig(
        head_dim=8, max_position_embeddings=128,
        rope_parameters={"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0},
    ))
    positions = torch.arange(8).unsqueeze(0)
    x = torch.zeros(1, 8, 8)
    reads = ScalarReads()
    with reads:
        actual_cos, actual_sin = rope(x, positions)
    assert reads.count == 1
    expected_cos, expected_sin = _reference(positions, rope.original_inv_freq, x.dtype, 1.0, interleaved=False)
    torch.testing.assert_close(actual_cos, expected_cos, rtol=0, atol=0)
    torch.testing.assert_close(actual_sin, expected_sin, rtol=0, atol=0)
