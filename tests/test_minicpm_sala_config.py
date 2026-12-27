# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-SALA configuration, rotary scaling, and checkpoint boundaries."""

import math

import pytest
import torch

from gptqmodel.models.ports.minicpm_sala import (
    MiniCPMSALAConfig,
    MiniCPMSALASparseConfig,
)
from gptqmodel.models.ports.minicpm_sala.checkpoint import (
    checkpoint_key_for_load,
    conversion_map,
)
from gptqmodel.models.ports.minicpm_sala.modeling_minicpm_sala import (
    MiniCPMSALARotaryEmbedding,
)
from gptqmodel.weight_loader.translate import CheckpointTranslator


RELEASED_FULL_LAYERS = (0, 9, 16, 17, 22, 29, 30, 31)


def _tiny_config(**kwargs):
    values = {
        "vocab_size": 53,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "lightning_nh": 4,
        "lightning_nkv": 2,
        "lightning_head_dim": 8,
    }
    values.update(kwargs)
    return MiniCPMSALAConfig(**values)


def test_config_defaults_match_contract():
    config = MiniCPMSALAConfig()
    assert config.vocab_size == 32000
    assert config.hidden_size == 4096
    assert config.intermediate_size == 11008
    assert config.num_hidden_layers == 32
    assert config.num_attention_heads == 32
    assert config.num_key_value_heads == 32
    assert config.head_dim == 128
    assert config.lightning_nh == 32
    assert config.lightning_nkv == 32
    assert config.lightning_head_dim == 128
    assert config.lightning_scale == "1/sqrt(d)"
    assert config.lightning_use_rope is True
    assert config.hidden_act == "silu"
    assert config.initializer_range == 0.02
    assert config.rms_norm_eps == 1e-6
    assert config.max_position_embeddings == 2048
    assert config.rope_theta == 10000
    assert config.bos_token_id == 1
    assert config.eos_token_id == 2
    assert config.pad_token_id is None
    assert config.use_cache is True
    assert config.tie_word_embeddings is True
    assert config.attention_bias is False
    assert config.attention_dropout == 0.0
    assert config.scale_emb == 1
    assert config.scale_depth == 1
    assert config.dim_model_base == 1
    assert config.mup_denominator == 32
    assert config.attn_use_rope is True
    assert config.attn_use_output_gate is False
    assert config.qk_norm is False
    assert config.use_output_norm is False
    assert config.use_output_gate is False
    assert config.pretraining_tp == 1
    assert config.rand_init is False
    assert config.train_mlp is True
    assert config.shift_labels is True
    assert config.sparse_config is None
    assert config.mixer_types == ["minicpm4"] * 32
    assert config.layer_types == ["full_attention"] * 32
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 10000}


def test_release_config_fields_and_hybrid_layer_schedule():
    mixers = ["lightning-attn"] * 32
    for layer in RELEASED_FULL_LAYERS:
        mixers[layer] = "minicpm4"
    config = MiniCPMSALAConfig(
        vocab_size=73448,
        hidden_size=4096,
        intermediate_size=16384,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        lightning_nh=32,
        lightning_nkv=32,
        lightning_head_dim=128,
        initializer_range=0.1,
        max_position_embeddings=524288,
        eos_token_id=[2, 73440],
        pad_token_id=2,
        tie_word_embeddings=False,
        scale_emb=12,
        scale_depth=1.4,
        dim_model_base=256,
        attn_use_rope=False,
        attn_use_output_gate=True,
        qk_norm=True,
        use_output_norm=True,
        use_output_gate=True,
        mixer_types=mixers,
    )
    assert config.layer_types == [
        "full_attention" if index in RELEASED_FULL_LAYERS else "linear_attention"
        for index in range(32)
    ]
    assert config.lightning.attention_heads == 32
    assert config.lightning.key_value_heads == 32
    assert isinstance(config.eos_token_id, list)


def test_lightning_group_flat_roundtrip_and_conflicts():
    config = _tiny_config(
        lightning_nh=6,
        lightning_nkv=2,
        lightning_head_dim=8,
        lightning_scale="1/d",
        lightning_use_rope=False,
        qk_norm=True,
        use_output_norm=True,
        use_output_gate=True,
    )
    lightning = config.lightning
    assert lightning.attention_heads == 6
    assert lightning.key_value_heads == 2
    assert lightning.head_dim == 8
    assert lightning.scale == "1/d"
    assert lightning.use_rope is False
    assert lightning.qk_norm is True
    assert lightning.output_norm is True
    assert lightning.output_gate is True

    payload = config.to_dict()
    assert "lightning" not in payload
    assert payload["lightning_nh"] == 6
    assert payload["lightning_nkv"] == 2
    assert payload["lightning_head_dim"] == 8
    assert payload["lightning_scale"] == "1/d"
    assert payload["lightning_use_rope"] is False
    assert payload["qk_norm"] is True
    assert payload["use_output_norm"] is True
    assert payload["use_output_gate"] is True

    restored = MiniCPMSALAConfig.from_dict(payload)
    assert restored.lightning == lightning

    base = _tiny_config().to_dict()
    for key in (
        "lightning_nh",
        "lightning_nkv",
        "lightning_head_dim",
        "lightning_scale",
        "lightning_use_rope",
        "qk_norm",
        "use_output_norm",
        "use_output_gate",
    ):
        base.pop(key, None)
    nested = MiniCPMSALAConfig(
        **base,
        lightning={
            "attention_heads": 6,
            "key_value_heads": 2,
            "head_dim": 8,
            "scale": "1/d",
            "use_rope": False,
            "qk_norm": True,
            "output_norm": True,
            "output_gate": True,
        },
    )
    assert nested.lightning == lightning

    conflict = _tiny_config().to_dict()
    conflict["lightning_nh"] = 6
    with pytest.raises(ValueError, match="Conflicting"):
        MiniCPMSALAConfig(**conflict, lightning={"attention_heads": 4})


def test_sparse_config_mapping_attribute_and_validation():
    sparse = MiniCPMSALASparseConfig()
    assert sparse.to_dict() == {
        "kernel_size": 32,
        "kernel_stride": 16,
        "init_blocks": 1,
        "block_size": 64,
        "window_size": 2048,
        "topk": 64,
        "dense_len": 8192,
        "use_nope": False,
    }
    assert sparse.kernel_size == 32
    assert sparse["dense_len"] == 8192

    custom = MiniCPMSALASparseConfig(
        kernel_size=4,
        kernel_stride=2,
        block_size=4,
        window_size=8,
        topk=3,
        dense_len=8,
        init_blocks=0,
    )
    config = _tiny_config(sparse_config=custom)
    assert config.sparse_config is custom
    payload = config.to_dict()
    assert payload["sparse_config"] == custom.to_dict()
    restored = MiniCPMSALAConfig.from_dict(payload)
    assert isinstance(restored.sparse_config, MiniCPMSALASparseConfig)
    assert restored.sparse_config == custom

    with pytest.raises(ValueError):
        custom.kernel_stride = 3
    with pytest.raises(AttributeError):
        custom.unknown_field = 1

    invalid = (
        {"kernel_size": 4, "kernel_stride": 5},
        {"kernel_size": 4, "kernel_stride": 3, "block_size": 8},
        {"block_size": 4, "window_size": 6},
        {"init_blocks": 2, "topk": 2},
        {"init_blocks": -1},
        {"use_nope": True},
        {"kernel_size": True},
        {"dense_len": 0},
    )
    for kwargs in invalid:
        with pytest.raises(ValueError):
            MiniCPMSALASparseConfig(**kwargs)


@pytest.mark.parametrize(
    ("mixers", "expected_mixers", "expected_layers"),
    [
        (None, ["minicpm4"] * 4, ["full_attention"] * 4),
        ([], ["minicpm4"] * 4, ["full_attention"] * 4),
        (
            ["minicpm4", "lightning"],
            ["minicpm4", "lightning-attn", "minicpm4", "lightning-attn"],
            ["full_attention", "linear_attention", "full_attention", "linear_attention"],
        ),
        (
            ["lightning_attn"],
            ["lightning-attn"] * 4,
            ["linear_attention"] * 4,
        ),
    ],
)
def test_mixer_aliases_and_cyclic_expansion(mixers, expected_mixers, expected_layers):
    config = _tiny_config(num_hidden_layers=4, mixer_types=mixers)
    assert config.mixer_types == expected_mixers
    assert config.layer_types == expected_layers


def test_mixer_rejects_unknown_and_overlong_sequences():
    with pytest.raises(ValueError):
        _tiny_config(mixer_types=["bogus"])
    with pytest.raises(ValueError):
        _tiny_config(num_hidden_layers=1, mixer_types=["minicpm4", "lightning"])
    with pytest.raises(ValueError):
        _tiny_config(mixer_types="minicpm4")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 0},
        {"vocab_size": True},
        {"hidden_size": 0},
        {"intermediate_size": 0},
        {"num_hidden_layers": 0},
        {"num_attention_heads": 0},
        {"num_key_value_heads": 0},
        {"head_dim": 7},
        {"head_dim": 4},
        {"lightning_head_dim": 6},
        {"lightning_scale": "bad"},
        {"lightning_nh": 5},
        {"num_attention_heads": 3, "hidden_size": 24, "num_key_value_heads": 2},
        {"pretraining_tp": 2},
        {"pretraining_tp": True},
        {"hidden_act": ""},
        {"initializer_range": 0.0},
        {"rms_norm_eps": float("nan")},
        {"rope_theta": 0.0},
        {"scale_emb": 0},
        {"scale_depth": -1},
        {"dim_model_base": 0},
        {"attention_dropout": 1.0},
        {"max_position_embeddings": 0},
        {"mup_denominator": 0},
        {"mixer_types": ["bogus"]},
        {"num_hidden_layers": 1, "mixer_types": ["minicpm4", "lightning"]},
    ],
)
def test_invalid_config_geometry_is_rejected(kwargs):
    with pytest.raises(ValueError):
        _tiny_config(**kwargs)


def test_invalid_attention_heads_rejected_before_inferred_head_dim():
    with pytest.raises(ValueError, match="num_attention_heads"):
        _tiny_config(num_attention_heads=0, head_dim=None)


def test_mixer_schedule_is_resolved_before_loading():
    payload = _tiny_config(mixer_types=["minicpm4", "lightning"]).to_dict()
    assert MiniCPMSALAConfig.from_dict(payload).layer_types == ["full_attention", "linear_attention"]
    with pytest.raises(ValueError, match="layer_types.*mixer_types"):
        MiniCPMSALAConfig.from_dict({**payload, "layer_types": ["full_attention"] * 2})
    with pytest.raises(ValueError, match="layer_types.*mixer_types"):
        MiniCPMSALAConfig.from_dict(payload, layer_types=["full_attention"] * 2)

    overridden = MiniCPMSALAConfig.from_dict(payload, mixer_types=["lightning"])
    assert overridden.layer_types == ["linear_attention"] * 2


def test_rope_parameters_preferred_and_legacy_ingress_normalized():
    config = _tiny_config(
        rope_parameters={"type": "linear", "factor": 2.0},
        rope_scaling={"rope_type": "dynamic", "factor": 4.0},
    )
    assert config.rope_parameters["rope_type"] == "linear"
    assert config.rope_parameters["factor"] == 2.0
    assert "type" not in config.rope_parameters

    legacy = _tiny_config(rope_scaling={"rope_type": "linear", "factor": 2.0})
    assert legacy.rope_parameters["rope_type"] == "linear"
    assert legacy.rope_parameters["rope_theta"] == 10000
    assert "rope_scaling" not in legacy.to_dict()


def test_longrope_attention_factor_defaults_and_validation():
    short = [1.0, 1.0, 1.0, 1.0]
    long = [2.0, 2.0, 2.0, 2.0]
    within = _tiny_config(
        max_position_embeddings=8,
        rope_parameters={
            "rope_type": "longrope",
            "original_max_position_embeddings": 8,
            "short_factor": short,
            "long_factor": long,
        },
    )
    assert within.rope_parameters["attention_factor"] == 1.0

    beyond = _tiny_config(
        max_position_embeddings=16,
        rope_parameters={
            "rope_type": "longrope",
            "original_max_position_embeddings": 8,
            "short_factor": short,
            "long_factor": long,
        },
    )
    expected = math.sqrt(1.0 + math.log(16 / 8) / math.log(8))
    assert beyond.rope_parameters["attention_factor"] == pytest.approx(expected)

    invalid_parameters = (
        {"rope_type": "yarn", "factor": 2.0},
        {"rope_type": "linear", "factor": 1.0},
        {"rope_type": "dynamic", "factor": float("nan")},
        {
            "rope_type": "longrope",
            "original_max_position_embeddings": 1,
            "short_factor": short,
            "long_factor": long,
        },
        {
            "rope_type": "longrope",
            "original_max_position_embeddings": 8,
            "short_factor": [1.0] * 3,
            "long_factor": long,
        },
        {
            "rope_type": "longrope",
            "original_max_position_embeddings": 8,
            "short_factor": short,
            "long_factor": [0.0, 1.0, 1.0, 1.0],
        },
        {
            "rope_type": "longrope",
            "original_max_position_embeddings": 8,
            "short_factor": short,
            "long_factor": long,
            "attention_factor": 0.0,
        },
    )
    for parameters in invalid_parameters:
        with pytest.raises(ValueError):
            _tiny_config(rope_parameters=parameters)


def test_dynamic_rope_requires_width_greater_than_two():
    config = _tiny_config(
        hidden_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        lightning_head_dim=2,
    )
    assert config.head_dim == 2
    with pytest.raises(ValueError):
        _tiny_config(
            hidden_size=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=2,
            lightning_head_dim=2,
            rope_parameters={"rope_type": "dynamic", "factor": 2.0},
        )


def test_rotary_runtime_linear_dynamic_and_longrope_frequencies():
    head_dim = 8
    theta = 10000.0
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    default_inv = 1.0 / (theta**exponents)

    default = MiniCPMSALARotaryEmbedding(_tiny_config())
    torch.testing.assert_close(default.inv_freq, default_inv)
    cos, sin = default(torch.zeros(1, 1, head_dim), torch.tensor([[3]]))
    assert cos.shape == (1, 1, head_dim)
    torch.testing.assert_close(cos[0, 0, :4], torch.cos(3.0 * default_inv))

    linear = MiniCPMSALARotaryEmbedding(
        _tiny_config(rope_parameters={"rope_type": "linear", "factor": 2.0})
    )
    torch.testing.assert_close(linear.inv_freq, default_inv / 2.0)

    dynamic_config = _tiny_config(
        max_position_embeddings=8,
        rope_parameters={"rope_type": "dynamic", "factor": 2.0},
    )
    dynamic = MiniCPMSALARotaryEmbedding(dynamic_config)
    torch.testing.assert_close(dynamic.inv_freq, default_inv)
    dynamic(torch.zeros(1, 1, head_dim), torch.tensor([[9]]))
    length = 10
    base = theta * (2.0 * length / 8 - 2.0 + 1) ** (head_dim / (head_dim - 2))
    expected_dynamic = 1.0 / (base**exponents)
    torch.testing.assert_close(dynamic.inv_freq, expected_dynamic)

    long_config = _tiny_config(
        max_position_embeddings=16,
        rope_parameters={
            "rope_type": "longrope",
            "original_max_position_embeddings": 8,
            "short_factor": [1.0, 2.0, 3.0, 4.0],
            "long_factor": [2.0, 2.0, 2.0, 2.0],
        },
    )
    long = MiniCPMSALARotaryEmbedding(long_config)
    short_inv = 1.0 / (torch.tensor([1.0, 2.0, 3.0, 4.0]) * theta**exponents)
    torch.testing.assert_close(long.inv_freq, short_inv)
    long(torch.zeros(1, 1, head_dim), torch.tensor([[9]]))
    long_inv = 1.0 / (torch.tensor([2.0, 2.0, 2.0, 2.0]) * theta**exponents)
    torch.testing.assert_close(long.inv_freq, long_inv)


def test_released_runtime_key_mapping_is_reversible_and_layer_aware():
    config = _tiny_config(mixer_types=["minicpm4", "lightning-attn"])
    mapping = conversion_map(config.layer_types)
    attention = "model.layers.0.self_attn."
    mlp = "model.layers.0.mlp."
    examples = [
        ("model.token_embedding.weight", "model.embed_tokens.weight"),
        ("model.final_layernorm.weight", "model.norm.weight"),
        ("lm_head.weight", "lm_head.weight"),
        (attention + "q.weight", attention + "q_proj.weight"),
        (attention + "k.weight", attention + "k_proj.weight"),
        (attention + "v.weight", attention + "v_proj.weight"),
        (attention + "out.weight", attention + "o_proj.weight"),
        (attention + "q_norm.weight", attention + "q_norm.weight"),
        ("model.layers.0.self_attn.gate.weight", "model.layers.0.self_attn.o_gate.weight"),
        ("model.layers.1.self_attn.gate.weight", "model.layers.1.self_attn.z_proj.weight"),
        (mlp + "gate.weight", mlp + "gate_proj.weight"),
        (mlp + "up.weight", mlp + "up_proj.weight"),
        (mlp + "down.weight", mlp + "down_proj.weight"),
    ]
    for runtime, released in examples:
        assert CheckpointTranslator.convert_hf_checkpoint_key(runtime, mapping) == released
        assert checkpoint_key_for_load(released) == runtime
