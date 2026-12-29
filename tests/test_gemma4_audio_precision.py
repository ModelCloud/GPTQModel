# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 audio attention and relative-position parity with Transformers."""

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig as ReferenceConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioAttention as ReferenceAttention
from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel as ReferenceAudioModel
from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioRelPositionalEncoding as ReferencePosition

from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4AudioConfig as LocalConfig
from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import Gemma4AudioModel as LocalAudioModel
from gptqmodel_torch.gemma4_media import Gemma4AudioAttention as LocalAttention
from gptqmodel_torch.gemma4_media import Gemma4AudioRelPositionalEncoding as LocalPosition


_BASE_CONFIG = {
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_hidden_layers": 1,
    "hidden_act": "silu",
    "subsampling_conv_channels": (8, 4),
    "attention_chunk_size": 6,
    "attention_context_left": 4,
    "attention_context_right": 2,
    "attention_logit_cap": 10.0,
    "attention_invalid_logits_value": -1e9,
    "use_clipped_linears": False,
    "rms_norm_eps": 1e-6,
    "output_proj_dims": 16,
}


def _configs(window=None):
    overrides = {}
    if window is not None:
        chunk, left, right = window
        overrides.update(
            attention_chunk_size=chunk,
            attention_context_left=left,
            attention_context_right=right,
        )
    kwargs = {**_BASE_CONFIG, **overrides}
    return ReferenceConfig(**kwargs), LocalConfig(**kwargs)


@pytest.mark.parametrize(
    "window",
    [(12, 13, 0), (6, 4, 2), (12, 5, 0)],
    ids=["default", "asymmetric", "left-only"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["fp32", "fp16", "bf16"])
@torch.inference_mode()
def test_audio_positional_encoding_matches_reference(window, dtype):
    reference_config, local_config = _configs(window)
    reference = ReferencePosition(reference_config).eval()
    local = LocalPosition(local_config).eval()
    hidden = torch.empty(1, 4, 32, dtype=dtype)

    expected = reference(hidden)
    actual = local(hidden)

    assert actual.dtype == expected.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mask_kind", ["none", "all-valid", "partial"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["fp32", "fp16", "bf16"])
@torch.inference_mode()
def test_audio_attention_matches_reference(mask_kind, dtype):
    torch.manual_seed(23)
    reference_config, local_config = _configs()
    reference = ReferenceAttention(reference_config, 0).eval()
    local = LocalAttention(local_config, 0).eval()
    with torch.no_grad():
        reference.per_dim_scale.copy_(torch.linspace(-0.5, 0.5, reference.head_dim))
        local.q.linear.weight.copy_(reference.q_proj.linear.weight)
        local.k.linear.weight.copy_(reference.k_proj.linear.weight)
        local.v.linear.weight.copy_(reference.v_proj.linear.weight)
        local.post.linear.weight.copy_(reference.post.linear.weight)
        local.relative_k_proj.weight.copy_(reference.relative_k_proj.weight)
        local.per_dim_scale.copy_(reference.per_dim_scale)
        local.softcap.copy_(reference.softcap)

    reference = reference.to(dtype)
    local = local.to(dtype)
    hidden = torch.randn(2, 9, 32, dtype=dtype)
    positions = ReferencePosition(reference_config).to(dtype)(hidden)
    batch, blocks, chunk, context = 2, 2, 6, 11
    valid = torch.ones(batch, 1, blocks, chunk, context, dtype=torch.bool)
    if mask_kind == "partial":
        valid[:, :, :, -1, :] = False
        valid[:, :, -1, :, -2:] = False
    if mask_kind == "none":
        reference_mask = local_mask = None
    else:
        reference_mask = ~valid
        local_mask = valid

    expected, expected_weights = reference(hidden, positions, attention_mask=reference_mask)
    actual, actual_weights = local(hidden, positions, attention_mask=local_mask)

    assert actual.dtype == expected.dtype == dtype
    assert expected_weights.dtype == actual_weights.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual_weights, expected_weights, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["fp32", "fp16", "bf16"])
@torch.inference_mode()
def test_audio_model_matches_reference(dtype):
    torch.manual_seed(31)
    reference_config, local_config = _configs()
    reference = ReferenceAudioModel(reference_config).eval()
    local = LocalAudioModel(local_config).eval()
    state = reference.state_dict()
    mapped = {}
    for name, tensor in state.items():
        for old, new in (
            ("self_attn.q_proj.", "self_attn.q."),
            ("self_attn.k_proj.", "self_attn.k."),
            ("self_attn.v_proj.", "self_attn.v."),
        ):
            if old in name:
                name = name.replace(old, new)
        mapped[name] = tensor
    local.load_state_dict(mapped, strict=True)
    reference = reference.to(dtype)
    local = local.to(dtype)

    torch.manual_seed(5)
    features = torch.randn(2, 17, 8, dtype=dtype)
    mask = torch.ones(2, 17, dtype=torch.bool)
    mask[1, 12:] = False
    expected = reference(features, attention_mask=mask)
    actual = local(features, attention_mask=mask)

    assert actual.last_hidden_state.dtype == expected.last_hidden_state.dtype == dtype
    assert torch.equal(actual.attention_mask, expected.attention_mask)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=1e-4, atol=1e-5)
