# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Partial expert-bank loads must keep checkpoint-owned sibling tensors."""

import json
from pathlib import Path

import pytest
import torch


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ports"

_SENTINELS = {
    "gate_up_proj": 123.456,
    "gate_up_proj_bias": 0.375,
    "down": -789.012,
    "down_proj_bias": -0.625,
}


def _qwen3_moe():
    from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return Qwen3MoeForCausalLM, config, "model.layers.0.mlp.experts.", ("gate_up_proj", "down")


def _qwen2_moe():
    from gptqmodel.models.ports.native.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
    from gptqmodel.models.ports.native.qwen2_moe.modeling_qwen2_moe import Qwen2MoeForCausalLM

    config = Qwen2MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return Qwen2MoeForCausalLM, config, "model.layers.0.mlp.experts.", ("gate_up_proj", "down")


def _hunyuan_v1_moe():
    from gptqmodel.models.ports.native.hunyuan_v1_moe.configuration_hunyuan_v1_moe import (
        HunYuanMoEV1Config,
    )
    from gptqmodel.models.ports.native.hunyuan_v1_moe.modeling_hunyuan_v1_moe import (
        HunYuanMoEV1ForCausalLM,
    )

    payload = json.loads((FIXTURES / "hunyuan_v1_moe" / "released_config.json").read_text())
    payload.update(
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_head_dim=8,
        num_experts=4,
        moe_topk=2,
        moe_intermediate_size=[16, 16],
        num_shared_expert=[1, 1],
        vocab_size=64,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        eod_token_id=3,
        sep_token_id=4,
        max_position_embeddings=128,
    )
    payload.pop("auto_map", None)
    return (
        HunYuanMoEV1ForCausalLM,
        HunYuanMoEV1Config(**payload),
        "model.layers.0.mlp.experts.",
        ("gate_up_proj", "down"),
    )


def _ernie4_5_moe():
    from gptqmodel.models.ports.native.ernie4_5_moe.configuration_ernie4_5_moe import (
        Ernie4_5_MoeConfig,
    )
    from gptqmodel.models.ports.native.ernie4_5_moe.modeling_ernie4_5_moe import (
        Ernie4_5_MoeForCausalLM,
    )

    config = Ernie4_5_MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        moe_intermediate_size=16,
        moe_k=2,
        moe_num_experts=4,
        moe_num_shared_experts=1,
        moe_layer_start_index=1,
        tie_word_embeddings=False,
    )
    return Ernie4_5_MoeForCausalLM, config, "model.layers.1.mlp.experts.", ("gate_up_proj", "down")


def _llama4():
    from gptqmodel.models.ports.native.llama4.configuration_llama4 import Llama4TextConfig
    from gptqmodel.models.ports.native.llama4.modeling_llama4 import Llama4ForCausalLM

    config = Llama4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        intermediate_size_mlp=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        moe_layers=[0, 1],
        attention_chunk_size=4,
        floor_scale=3,
        attn_scale=0.4,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return Llama4ForCausalLM, config, "model.layers.0.mlp.experts.", ("gate_up_proj", "down")


def _gpt_oss():
    from gptqmodel.models.ports.native.gpt_oss.configuration_gpt_oss import GptOssConfig
    from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    config = GptOssConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    return (
        GptOssForCausalLM,
        config,
        "model.layers.0.mlp.experts.",
        ("gate_up_proj", "gate_up_proj_bias", "down", "down_proj_bias"),
    )


_FACTORIES = {
    "qwen3_moe": _qwen3_moe,
    "qwen2_moe": _qwen2_moe,
    "hunyuan_v1_moe": _hunyuan_v1_moe,
    "ernie4_5_moe": _ernie4_5_moe,
    "llama4": _llama4,
    "gpt_oss": _gpt_oss,
}

_PARTIAL_CASES = (
    ("qwen3_moe", "gate_up_proj"),
    ("qwen3_moe", "down"),
    ("qwen2_moe", "gate_up_proj"),
    ("qwen2_moe", "down"),
    ("hunyuan_v1_moe", "gate_up_proj"),
    ("hunyuan_v1_moe", "down"),
    ("ernie4_5_moe", "gate_up_proj"),
    ("ernie4_5_moe", "down"),
    ("llama4", "gate_up_proj"),
    ("llama4", "down"),
    ("gpt_oss", "gate_up_proj"),
    ("gpt_oss", "gate_up_proj_bias"),
    ("gpt_oss", "down"),
    ("gpt_oss", "down_proj_bias"),
)


def _make_model(family):
    cls, config, prefix, fields = _FACTORIES[family]()
    torch.manual_seed(41)
    return cls, cls(config), prefix, fields


def _fill_sentinels(model, prefix, fields):
    state = dict(model.state_dict())
    for field in fields:
        state[prefix + field].fill_(_SENTINELS[field])
    return state


@pytest.mark.parametrize("family", sorted(_FACTORIES))
def test_full_expert_bank_load_preserves_sentinels(family, tmp_path):
    cls, model, prefix, fields = _make_model(family)
    state = _fill_sentinels(model, prefix, fields)
    model.save_pretrained(tmp_path, state_dict=state, save_original_format=False)

    reloaded = cls.from_pretrained(tmp_path)
    loaded = reloaded.state_dict()
    for field in fields:
        assert torch.equal(loaded[prefix + field], state[prefix + field]), field


@pytest.mark.parametrize(("family", "omit"), _PARTIAL_CASES)
def test_partial_expert_bank_load_preserves_siblings(family, omit, tmp_path):
    cls, model, prefix, fields = _make_model(family)
    state = _fill_sentinels(model, prefix, fields)
    expected = {field: state[prefix + field].clone() for field in fields}
    del state[prefix + omit]
    model.save_pretrained(tmp_path, state_dict=state, save_original_format=False)

    reloaded = cls.from_pretrained(tmp_path)
    loaded = reloaded.state_dict()
    for field in fields:
        actual = loaded[prefix + field]
        if field == omit:
            assert torch.isfinite(actual).all()
            if field.endswith("_bias"):
                assert torch.count_nonzero(actual) == 0
            else:
                assert actual.abs().max().item() < 1.0
                assert not torch.equal(actual, expected[field])
        else:
            assert torch.equal(actual, expected[field]), field
