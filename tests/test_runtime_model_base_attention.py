# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Model construction resolves and validates the local attention backend."""

import pytest
import torch

from gptqmodel.models.ports.instella import InstellaConfig, InstellaForCausalLM
from gptqmodel.models.ports.native.gemma3.configuration_gemma3 import Gemma3Config
from gptqmodel.models.ports.native.gemma3.modeling_gemma3 import Gemma3ForConditionalGeneration
from gptqmodel.models.ports.pangu_alpha import GPTPanguConfig, GPTPanguForCausalLM


def _config(**kwargs):
    return InstellaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        **kwargs,
    )


def _pangu_config(**kwargs):
    return GPTPanguConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_layers=1,
        num_heads=2,
        max_position_embeddings=16,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("implementation", "match"),
    [
        ("flash_attention_2", "Flash Attention 2"),
        ("paged|flash_attention_2", "Flash Attention 2"),
        ("flex_attention", "flex_attention"),
    ],
)
def test_unsupported_attention_implementations_are_rejected(implementation, match):
    with pytest.raises(ValueError, match=match):
        InstellaForCausalLM(_config(attn_implementation=implementation))


@pytest.mark.parametrize("implementation", ["spda", "paged|spda", "paged|paged|eager"])
def test_unknown_attention_backend_is_rejected(implementation):
    with pytest.raises(ValueError, match="Unknown attention implementation"):
        InstellaForCausalLM(_config(attn_implementation=implementation))


@pytest.mark.parametrize("implementation", ["sdpa", "paged|sdpa"])
def test_unsupported_sdpa_is_rejected_at_construction(implementation):
    assert not GPTPanguForCausalLM._supports_sdpa
    with pytest.raises(ValueError, match="does not support scaled_dot_product_attention"):
        GPTPanguForCausalLM.build(_pangu_config(), attn_implementation=implementation)


def test_set_attn_implementation_rejects_unsupported_sdpa_without_mutating():
    model = GPTPanguForCausalLM(_pangu_config())
    assert model.config._attn_implementation == "eager"

    with pytest.raises(ValueError, match="does not support scaled_dot_product_attention"):
        model.set_attn_implementation("sdpa")

    assert model.config._attn_implementation == "eager"


@pytest.mark.parametrize("parent_implementation", [None, "sdpa"])
def test_constructor_preserves_explicit_submodel_attention_backend(parent_implementation):
    config = Gemma3Config(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 4,
            "patch_size": 2,
        },
    )
    config._attn_implementation = {"": parent_implementation, "text_config": "eager"}

    model = Gemma3ForConditionalGeneration(config)

    assert model.config._attn_implementation == "sdpa"
    assert model.model.language_model.config._attn_implementation == "eager"


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
def test_paged_attention_matches_regular_attention_with_padding(implementation):
    regular = InstellaForCausalLM(_config(attn_implementation=implementation)).eval()
    paged = InstellaForCausalLM(_config(attn_implementation=f"paged|{implementation}")).eval()
    paged.load_state_dict(regular.state_dict())
    input_ids = torch.tensor([[0, 5, 6, 7], [8, 9, 10, 11]])
    attention_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])

    with torch.inference_mode():
        expected = regular(input_ids, attention_mask=attention_mask, use_cache=False).logits
        actual = paged(input_ids, attention_mask=attention_mask, use_cache=False).logits

    torch.testing.assert_close(actual[attention_mask.bool()], expected[attention_mask.bool()])


def test_grouped_query_layout():
    from gptqmodel.models.ports.runtime.attention import pack_gqa
    from gptqmodel.models.ports.runtime.flex_attention import repeat_kv

    keys = torch.arange(8).reshape(1, 2, 1, 4)
    expanded = repeat_kv(keys, kv_groups=3)
    torch.testing.assert_close(expanded, keys.repeat_interleave(3, dim=1))
    torch.testing.assert_close(pack_gqa(expanded, kv_groups=3), keys.expand(1, 2, 3, 4))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("per_head", [False, True])
def test_gqa_decode_broadcast_mask_matches_repeated_heads(device, per_head):
    from gptqmodel.models.ports.runtime.attention import sdpa_attn_forward

    module = torch.nn.Module()
    module.kv_groups = 2
    q = torch.ones(2, 4, 1, 8, device=device)
    k = torch.ones(2, 2, 3, 8, device=device)
    v = torch.arange(k.numel(), device=device, dtype=k.dtype).reshape_as(k)
    mask = torch.tensor([[True, False, False]], device=device)
    if per_head:
        mask = torch.eye(3, device=device)[[0, 1, 2, 0]].unsqueeze(1)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask,
    )
    actual, _ = sdpa_attn_forward(module, q, k, v, mask)
    torch.testing.assert_close(actual, expected.transpose(1, 2))
