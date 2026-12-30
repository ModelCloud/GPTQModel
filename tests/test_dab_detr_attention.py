# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.dab_detr.configuration import DabDetrConfig
from gptqmodel.models.ports.dab_detr.modeling import (
    DabDetrDecoder,
    DabDetrEncoderLayer,
    DabDetrForObjectDetection,
)


def _local_config(attention_dropout=0.5, **kwargs):
    return DabDetrConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        decoder_layers=1,
        decoder_ffn_dim=64,
        decoder_attention_heads=4,
        activation_function="prelu",
        attention_dropout=attention_dropout,
        num_queries=5,
        **kwargs,
    )


def _reference_config(transformers):
    return transformers.DabDetrConfig(
        hidden_size=32,
        encoder_layers=1,
        encoder_ffn_dim=64,
        encoder_attention_heads=4,
        decoder_layers=1,
        decoder_ffn_dim=64,
        decoder_attention_heads=4,
        activation_function="prelu",
        dropout=0.0,
        attention_dropout=0.5,
        activation_dropout=0.0,
        num_queries=5,
        attn_implementation="eager",
    )


def _map_decoder_key(key):
    if key.startswith("self_attn."):
        rest = key[len("self_attn."):]
        subs = {
            "self_attn_query_content_proj.": "q.",
            "self_attn_query_pos_proj.": "query_position.",
            "self_attn_key_content_proj.": "k.",
            "self_attn_key_pos_proj.": "key_position.",
            "self_attn_value_proj.": "v.",
            "self_attn.output_proj.": "out.",
            "self_attn_layer_norm.": "input_layernorm.",
        }
        for src, dst in subs.items():
            if rest.startswith(src):
                if dst == "input_layernorm.":
                    return "input_layernorm." + rest[len(src):]
                return "self_attn." + dst + rest[len(src):]
    elif key.startswith("cross_attn."):
        rest = key[len("cross_attn."):]
        subs = {
            "cross_attn_query_content_proj.": "q.",
            "cross_attn_query_pos_proj.": "query_position.",
            "cross_attn_key_content_proj.": "k.",
            "cross_attn_key_pos_proj.": "key_position.",
            "cross_attn_value_proj.": "v.",
            "cross_attn_query_pos_sine_proj.": "query_sine.",
            "cross_attn.output_proj.": "out.",
            "cross_attn_layer_norm.": "cross_attn_layer_norm.",
        }
        for src, dst in subs.items():
            if rest.startswith(src):
                if dst == "cross_attn_layer_norm.":
                    return "cross_attn_layer_norm." + rest[len(src):]
                return "cross_attn." + dst + rest[len(src):]
    elif key.startswith("mlp."):
        rest = key[len("mlp."):]
        subs = {
            "fc1.": "up.",
            "fc2.": "down.",
            "final_layer_norm.": "pre_mlp_layernorm.",
            "activation_fn.": "act_fn.",
        }
        for src, dst in subs.items():
            if rest.startswith(src):
                if dst == "pre_mlp_layernorm.":
                    return "pre_mlp_layernorm." + rest[len(src):]
                return "mlp." + dst + rest[len(src):]
    raise KeyError(key)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dab_encoder_attention_matches_reference(dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.dab_detr.modeling_dab_detr import DetrAttention

    torch.manual_seed(0)
    local_config = _local_config(attn_implementation="eager")
    reference_config = _reference_config(transformers)
    reference = DetrAttention(reference_config).eval().to(dtype)
    local = DabDetrEncoderLayer(local_config, False).eval().to(dtype).self_attn
    local.load_state_dict({
        key.replace("q_proj", "q").replace("k_proj", "k").replace("v_proj", "v").replace("out_proj", "out"): value
        for key, value in reference.state_dict().items()
    })

    torch.manual_seed(1)
    hidden = torch.randn(2, 13, 32, dtype=dtype)
    positions = torch.randn(2, 13, 32, dtype=dtype)
    mask = torch.zeros(2, 1, 1, 13, dtype=dtype)
    expected, _ = reference(
        hidden, attention_mask=mask, object_queries=positions, output_attentions=True
    )
    actual = local(hidden + positions, hidden + positions, hidden, mask)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_dab_decoder_layer_dropout_and_attention_match_reference(dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.dab_detr.modeling_dab_detr import DabDetrDecoderLayer as ReferenceLayer

    torch.manual_seed(0)
    local_config = _local_config(attn_implementation="eager")
    reference_config = _reference_config(transformers)
    reference = ReferenceLayer(reference_config, is_first=True).train().to(dtype)
    local = DabDetrDecoder(local_config).layers[0].train().to(dtype)
    state = dict(local.state_dict())
    for key, value in reference.state_dict().items():
        state[_map_decoder_key(key)] = value
    local.load_state_dict(state, strict=True)

    torch.manual_seed(1)
    state = torch.randn(2, 5, 32, dtype=dtype)
    query_positions = torch.randn(2, 5, 32, dtype=dtype)
    object_queries = torch.randn(2, 13, 32, dtype=dtype)
    memory = torch.randn(2, 13, 32, dtype=dtype)
    sine = torch.randn(2, 5, 32, dtype=dtype) * 2
    mask = torch.zeros(2, 1, 1, 13, dtype=dtype)

    torch.manual_seed(123)
    expected = reference(
        state,
        attention_mask=None,
        object_queries=object_queries,
        query_position_embeddings=query_positions,
        query_sine_embed=sine,
        encoder_hidden_states=memory,
        encoder_attention_mask=mask,
    )[0]
    torch.manual_seed(123)
    actual = local(state, query_positions, memory, object_queries, sine, mask)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_dab_rejects_sdpa_and_defaults_to_eager():
    config = _local_config(attention_dropout=0.0)
    with torch.device("meta"):
        model = DabDetrForObjectDetection(config)
    assert model.config._attn_implementation == "eager"

    sdpa_config = _local_config(attention_dropout=0.0, attn_implementation="sdpa")
    with torch.device("meta"), pytest.raises(ValueError, match="scaled_dot_product_attention"):
        DabDetrForObjectDetection(sdpa_config)
