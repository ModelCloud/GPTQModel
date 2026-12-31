# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU qualification for the PLaMo 3 Translate port."""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.plamo3 import Plamo3QModel
from gptqmodel.models.ports.plamo3 import (
    Plamo3Config,
    Plamo3ForCausalLM,
    Plamo3Model,
    Plamo3Tokenizer,
)
from gptqmodel.models.ports.plamo3.checkpoint import (
    CHECKPOINT_MAP,
    checkpoint_key_for_load,
    conversion_map,
)
from gptqmodel.models.ports.runtime import (
    DynamicCache,
    GenerationConfig,
    StaticCache,
)
from gptqmodel.weight_loader.translate import CheckpointTranslator
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf


FIXTURE = Path(__file__).parent / "fixtures" / "cleanroom" / "plamo3"


@pytest.fixture
def work_dir():
    override = os.environ.get("PLAMO3_TEST_OUTPUT_DIR")
    root = (
        Path(override)
        if override
        else Path(__file__).resolve().parents[1] / ".plamo3-test-output"
    )
    path = root / f"{Path(__file__).stem}-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


INPUT = torch.tensor([[1, 9, 7, 4, 11, 8, 12, 3]], dtype=torch.long)
BATCH = torch.tensor([[1, 9, 7, 4, 11, 8, 12, 3], [0, 0, 1, 5, 4, 6, 8, 9]], dtype=torch.long)
BATCH_MASK = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1,1, 1]], dtype=torch.long)
POSITIONS = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.long)

FORWARD_TOL = {"atol": 2e-5, "rtol": 2e-5}
KV_TOL = {"atol": 5e-6, "rtol": 1e-5}
LOSS_TOL = {"atol": 5e-6, "rtol": 5e-6}


def fixture_config(prefix: str) -> Plamo3Config:
    payload = json.loads((FIXTURE / f"{prefix}-config.json").read_text())
    return Plamo3Config(**payload)


def fixture_model(prefix: str):
    config = fixture_config(prefix)
    model = Plamo3ForCausalLM(config)
    state = load_file(FIXTURE / f"{prefix}-weights.safetensors")
    state = {canonicalize_checkpoint_leaf(k): v for k, v in state.items()}
    result = model.load_state_dict(state, strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == []
    return config, model.eval()


def tiny_config(**overrides) -> Plamo3Config:
    values = {
        "vocab_size": 37,
        "hidden_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 72,
        "max_position_embeddings": 128,
        "window_size": 4,
        "sliding_window_pattern": 2,
        "scale_embedding": False,
        "tie_word_embeddings": False,
        "rope_theta": 1_000_000,
        "rope_scaling_factor": 1.0,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "attn_implementation": "eager",
    }
    values.update(overrides)
    return Plamo3Config(**values)


def tiny_model(**overrides):
    torch.manual_seed(7)
    return Plamo3ForCausalLM(tiny_config(**overrides)).eval()


def assert_close(actual, expected, tolerance):
    torch.testing.assert_close(actual, expected, equal_nan=False, **tolerance)


def test_public_registration_and_exports():
    assert MODEL_MAP["plamo3"] is Plamo3QModel
    loader = Plamo3QModel.loader
    assert loader.config_class == "gptqmodel.models.ports.plamo3.Plamo3Config"
    assert loader.model_class == "gptqmodel.models.ports.plamo3.Plamo3ForCausalLM"
    assert loader.tokenizer_class == "gptqmodel.models.ports.plamo3.Plamo3Tokenizer"
    assert Plamo3Tokenizer.__module__ == "tokenicer.compat.tokenization.plamo3"
    assert Plamo3Config.model_type == "plamo3"
    config = Plamo3Config()
    assert config.architectures == ["Plamo3ForCausalLM"]
    assert config.model_type == "plamo3"


def test_configuration_defaults_and_released_values():
    config = Plamo3Config()
    expected = {
        "vocab": 32000,
        "hidden_size": 4096,
        "intermediate_size": 13312,
        "layers_hidden": 32,
        "attn_heads": 32,
        "kv_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 2048,
        "window_size": 2048,
        "sliding_window_pattern": 8,
        "initial_context_length": None,
        "rope_theta": 150000,
        "rope_local_theta": 10000,
        "rope_scaling_factor": 1,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": None,
        "rms_norm_eps": 1e-6,
        "scale_embedding": False,
        "use_cache": True,
        "tokenizer_class": "Plamo3Tokenizer",
        "linear_type": "normal",
        "image_proj_type": "linear",
        "image_token_id": None,
        "image_feature_size": None,
    }
    for name, value in expected.items():
        assert getattr(config, name) == value, name
    assert config.sliding_window == config.window_size == 2048
    assert config.layer_types == [
        "sliding_attention" if (index + 1) % 8 else "full_attention"
        for index in range(32)
    ]
    assert config.interleaved_sliding_window == [
        None if kind == "full_attention" else 2048 for kind in config.layer_types
    ]
    assert config.rope_parameters["sliding_attention"] == {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 1.0,
    }
    assert config.rope_parameters["full_attention"] == {
        "rope_type": "default",
        "rope_theta": 150000.0,
        "partial_rotary_factor": 1.0,
    }
    restored = Plamo3Config.from_dict(config.to_dict())
    assert restored.to_dict() == config.to_dict()


def test_released_configuration_shape_and_rope():
    config = tiny_config(
        rope_theta=1_000_000,
        rope_scaling_factor=256.0,
        initial_context_length=4096,
        pad_token_id=0,
    )
    assert config.layer_types == ["sliding_attention", "full_attention"]
    assert config.interleaved_sliding_window == [4, None]
    assert config.sliding_window == 4
    full = config.rope_parameters["full_attention"]
    assert full["rope_type"] == "yarn"
    assert full["rope_theta"] == 1_000_000.0
    assert full["factor"] == 256.0
    assert full["original_max_position_embeddings"] == 4096
    assert full["beta_fast"] == 32.0 and full["beta_slow"] == 1.0
    assert full["truncate"] is False
    assert full["attention_factor"] == pytest.approx(1.0 + 0.1 * math.log(256.0))
    assert config.rope_parameters["sliding_attention"]["rope_type"] == "default"
    assert config.rope_parameters["sliding_attention"]["rope_theta"] == 10000.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 0},
        {"hidden_size": 0},
        {"intermediate_size": 0},
        {"num_hidden_layers": 0},
        {"num_attention_heads": 0},
        {"max_position_embeddings": 0},
        {"window_size": 0},
        {"sliding_window_pattern": 0},
        {"num_key_value_heads": 0},
        {"initial_context_length": 0},
        {"head_dim": 15},
        {"scale_embedding": 1},
        {"num_attention_heads": 4, "num_key_value_heads": 3},
        {"hidden_size": 48, "num_attention_heads": 5, "head_dim": None},
        {"rope_scaling_factor": 0.5},
        {"rope_theta": 0},
        {"rope_local_theta": -1},
        {"rms_norm_eps": 0},
        {"layer_types": ["sliding_attention"]},
        {"layer_types": ["sliding_attention", "full_attention", "sliding_attention"]},
        {"layer_types": ["sliding_attention", "bogus"]},
        {"rope_parameters": ["not", "mapping"]},
        {"rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 10000,
            "factor": 2,
            "original_max_position_embeddings": 4096,
        }},
        {"rope_scaling": {
            "full_attention": {"rope_type": "default", "rope_theta": 10000}
        }},
        {"rope_parameters": {"bogus": {"rope_type": "default"}}},
        {"rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 10000}, "extra": {}}},
        {"rope_parameters": {"sliding_attention": {"rope_type": "unknown"}}},
        {"rope_parameters": {"sliding_attention": {"rope_type": "default", "bogus": 1}}},
        {"rope_parameters": {"sliding_attention": {"rope_type": "default", "partial_rotary_factor": 0.5}}},
        {"rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 0}}},
        {"rope_parameters": {"sliding_attention": {"rope_type": "yarn"}}},
        {"rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 10000,
                "factor": 0.5,
                "original_max_position_embeddings": 4096,
            }
        }},
        {"rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 10000,
                "factor": 2,
            }
        }},
        {"rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 10000,
                "factor": 2,
                "original_max_position_embeddings": 4096,
                "beta_fast": 1,
                "beta_slow": 2,
            }
        }},
        {"rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 10000,
                "factor": 2,
                "original_max_position_embeddings": 4096,
                "truncate": "yes",
            }
        }},
        {"rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 1,
                "factor": 2,
                "original_max_position_embeddings": 4096,
            }
        }},
        {"rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 10000,
                "factor": 2,
                "original_max_position_embeddings": 4096,
                "attention_factor": 0,
            }
        }},
        {"rope_parameters": {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 1000,
                "factor": 2,
            }
        }},
        {"rope_parameters": {}, "rope_scaling": {"rope_type": "default", "rope_theta": 1000}},
        {"rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": "1000"}}},
        {"head_dim": 4, "rope_parameters": {
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 10000,
                "factor": 2,
                "original_max_position_embeddings": 4096,
            }
        }},
    ],
)
def test_configuration_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        tiny_config(**kwargs)


def test_configuration_explicit_nulls_and_layer_types():
    config = tiny_config(
        num_key_value_heads=None,
        head_dim=None,
        layer_types=["full_attention", "sliding_attention"],
    )
    assert config.kv_heads == 4
    assert config.head_dim == 12
    assert config.layer_types == ["full_attention", "sliding_attention"]
    assert config.interleaved_sliding_window == [None, 4]

    with pytest.raises(ValueError):
        tiny_config(num_attention_heads=4, head_dim=None, hidden_size=47)


def test_configuration_rope_overrides_and_yarn_math():
    # Explicit YaRN without initial_context_length, but with original length.
    config = tiny_config(
        rope_scaling_factor=256.0,
        initial_context_length=None,
        rope_parameters={
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 1_000_000,
                "factor": 16.0,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "truncate": True,
                "attention_factor": 1.25,
            }
        },
    )
    assert config.rope_parameters["full_attention"]["rope_theta"] == 1_000_000.0
    assert config.rope_parameters["full_attention"]["attention_factor"] == 1.25
    assert config.rope_parameters["sliding_attention"]["rope_theta"] == 10000.0

    # Explicit default entry overrides the scalar-derived YaRN.
    config = tiny_config(
        rope_scaling_factor=256.0,
        initial_context_length=4096,
        rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 5000}},
    )
    assert config.rope_parameters == {
        "sliding_attention": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
        },
        "full_attention": {
            "rope_type": "default",
            "rope_theta": 5000.0,
            "partial_rotary_factor": 1.0,
        },
    }

    # Explicit factor at one stays ordinary rotary; an explicit factor above
    # one turns an ordinary entry into YaRN with the initial context.
    config = tiny_config(
        initial_context_length=4096,
        rope_parameters={"full_attention": {"factor": 1}},
    )
    assert config.rope_parameters["full_attention"]["rope_type"] == "default"
    config = tiny_config(
        initial_context_length=4096,
        rope_parameters={"full_attention": {"factor": 2}},
    )
    full = config.rope_parameters["full_attention"]
    assert full["rope_type"] == "yarn"
    assert full["factor"] == 2.0
    assert full["original_max_position_embeddings"] == 4096
    assert full["attention_factor"] == pytest.approx(1.0 + 0.1 * math.log(2.0))

    # An explicit factor of one overrides a scalar YaRN factor and stays
    # ordinary rotary.
    config = tiny_config(
        rope_scaling_factor=256.0,
        initial_context_length=4096,
        rope_parameters={"full_attention": {"factor": 1}},
    )
    assert config.rope_parameters["full_attention"] == {
        "rope_type": "default",
        "rope_theta": 1_000_000.0,
        "partial_rotary_factor": 1.0,
    }

    # mscale ratio and explicit attention factor precedence.
    factor = 4.0
    config = tiny_config(
        initial_context_length=4096,
        rope_parameters={
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 1000000,
                "factor": factor,
                "original_max_position_embeddings": 4096,
                "mscale": 2.0,
                "mscale_all_dim": 4.0,
            }
        },
    )
    full = config.rope_parameters["full_attention"]
    expected_ratio = (
        (1.0 + 0.1 * 2.0 * math.log(factor))
        / (1.0 + 0.1 * 4.0 * math.log(factor))
    )
    assert full["attention_factor"] == pytest.approx(expected_ratio)
    assert full["mscale"] == 2.0 and full["mscale_all_dim"] == 4.0

    config = tiny_config(
        initial_context_length=4096,
        rope_parameters={
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 1000000,
                "factor": factor,
                "original_max_position_embeddings": 4096,
                "mscale": 2.0,
                "mscale_all_dim": 4.0,
                "attention_factor": 1.75,
            }
        },
    )
    assert config.rope_parameters["full_attention"]["attention_factor"] == 1.75

    # Legacy rope_scaling spelling is rejected by this port.
    with pytest.raises(ValueError):
        tiny_config(rope_scaling={"rope_type": "default", "rope_theta": 1000})


def test_checkpoint_mapping_and_reverse_translation():
    top_level = {
        "model.embed_tokens.weight": "model.token_embedding.weight",
        "model.norm.weight": "model.final_layernorm.weight",
        "lm_head.weight": "lm_head.weight",
        "unrelated.key": "unrelated.key",
    }
    layer_components = {
        "mixer.qkv_proj.weight": "self_attn.fused_qkv.weight",
        "mixer.o_proj.weight": "self_attn.out.weight",
        "mixer.q_norm.weight": "self_attn.q_norm.weight",
        "mixer.k_norm.weight": "self_attn.k_norm.weight",
        "pre_mixer_norm.weight": "input_layernorm.weight",
        "post_mixer_norm.weight": "post_attn_layernorm.weight",
        "pre_mlp_norm.weight": "pre_feedforward_layernorm.weight",
        "post_mlp_norm.weight": "post_feedforward_layernorm.weight",
        "mlp.gate_up_proj.weight": "mlp.fused_gate_up.weight",
        "mlp.down_proj.weight": "mlp.down.weight",
    }
    pairs = dict(top_level)
    for layer_index in (0, 7):
        for released, runtime in layer_components.items():
            pairs[f"model.layers.layers.{layer_index}.{released}"] = (
                f"model.layers.{layer_index}.{runtime}"
            )
    for released, runtime in pairs.items():
        assert checkpoint_key_for_load(released) == runtime
        assert CheckpointTranslator.convert_checkpoint_key(
            runtime, CHECKPOINT_MAP
        ) == released
    assert checkpoint_key_for_load("model.layers.layers.0.unknown.weight") == (
        "model.layers.0.unknown.weight"
    )
    assert checkpoint_key_for_load("model.embed_tokens.bias") == (
        "model.token_embedding.bias"
    )
    assert checkpoint_key_for_load(123) == 123
    assert conversion_map["model.embed_tokens"] == "model.token_embedding"
    assert conversion_map["model.layers.layers"] == "model.layers"
    assert conversion_map["mlp.gate_up_proj"] == "mlp.fused_gate_up"
    assert Plamo3QModel.checkpoint_key_for_save("model.layers.0.mlp.down.weight") == (
        "model.layers.0.mlp.down.weight"
    )


@pytest.mark.parametrize("prefix", ["1", "2"])
def test_fixture_replay_numerics_and_cache(prefix):
    config, model = fixture_model(prefix)
    inputs = load_file(FIXTURE / f"{prefix}-inputs.safetensors")
    expected = load_file(FIXTURE / f"{prefix}-expected.safetensors")
    ids = inputs["ids"]

    with torch.no_grad():
        output = model(ids, use_cache=False)
        assert_close(output.logits, expected["logits"], FORWARD_TOL)
        assert_close(
            model.model(ids, use_cache=False).last_hidden_state,
            expected["hidden"],
            FORWARD_TOL,
        )

        loss = model(ids, labels=ids, use_cache=False).loss
        assert_close(loss, expected["loss"], LOSS_TOL)

        padded = model(
            inputs["batch"], attention_mask=inputs["mask"], use_cache=False
        ).logits
        assert_close(padded, expected["padded"], FORWARD_TOL)

        packed = model(ids, position_ids=inputs["positions"], use_cache=False).logits
        assert_close(packed, expected["packed"], FORWARD_TOL)

        embeddings = model.get_input_embeddings()(ids)
        tail = model(inputs_embeds=embeddings, use_cache=False).logits[:, -2:]
        assert_close(tail, expected["tail"], FORWARD_TOL)

        cache = DynamicCache(config=config)
        chunks = [(0, 3, 3), (3, 6, 6), (6, 7, 7), (7, 8, 8)]
        for start, end, length in chunks:
            result = model(ids[:, start:end], cache=cache, use_cache=True)
            assert_close(result.logits, expected[f"step{length}"], FORWARD_TOL)
            assert result.cache is cache
            for layer_idx in range(config.layers_hidden):
                layer = cache.layers[layer_idx]
                assert layer.get_seq_length() == int(expected[f"{length}.{layer_idx}.seen"])
                assert_close(layer.keys, expected[f"{length}.{layer_idx}.keys"], KV_TOL)
                assert_close(layer.values, expected[f"{length}.{layer_idx}.values"], KV_TOL)


@pytest.mark.parametrize("prefix", ["1", "2"])
def test_fixture_generation_beam_and_cache_modes(prefix):
    _config, model = fixture_model(prefix)
    expected = load_file(FIXTURE / f"{prefix}-expected.safetensors")
    prompt = INPUT[:, :5]
    for beams in (1, 2):
        for use_cache in (False, True):
            with torch.no_grad():
                generated = model.generate(
                    prompt,
                    max_new_tokens=4,
                    do_sample=False,
                    num_beams=beams,
                    use_cache=use_cache,
                )
            expected_key = f"gen{beams}.{use_cache}"
            assert generated.dtype == torch.int64
            assert torch.equal(generated, expected[expected_key]), expected_key


def test_forward_input_contract_and_cache_types():
    config, model = fixture_model("1")
    with pytest.raises(ValueError, match="exactly one"):
        model(use_cache=False)
    with pytest.raises(ValueError, match="exactly one"):
        model(INPUT, inputs_embeds=torch.zeros(1, 8, 48))

    cache = DynamicCache(config=config)
    with torch.no_grad():
        output = model(INPUT, use_cache=True, cache=cache)
    assert output.cache is cache
    assert len(cache.layers) == config.layers_hidden

    bare = DynamicCache()
    with torch.no_grad():
        output = model(INPUT, use_cache=True, cache=bare)
    assert output.cache is bare
    assert len(bare.layers) == config.layers_hidden

    with torch.no_grad():
        no_cache = model(INPUT, use_cache=False, cache=DynamicCache(config=config))
    assert no_cache.cache is None

    with pytest.raises(TypeError):
        model(INPUT, use_cache=True, cache=object())
    with pytest.raises(TypeError):
        model(INPUT, use_cache=True, cache=StaticCache(config=config, max_cache_len=16))


def test_masks_packed_and_fully_hidden_rows():
    config, model = fixture_model("1")
    ids = INPUT
    with torch.no_grad():
        base = model(ids, use_cache=False).logits

        # A 4D boolean mask allowing only key zero on the first query, and all
        # previous keys for the others.
        query, key = ids.shape[1], ids.shape[1]
        bool_mask = torch.tril(torch.ones(1, 1, query, key, dtype=torch.bool))
        bool_mask[:, :, 0, :] = False
        bool_mask[:, :, 0, 0] = True
        masked = model(ids, attention_mask=bool_mask, use_cache=False, output_attentions=True)
        assert torch.isfinite(masked.logits).all()
        assert not torch.allclose(masked.logits, base)

        additive = torch.full((1, 1, query, key), torch.finfo(torch.float32).min)
        additive = torch.where(bool_mask, torch.zeros_like(additive), additive)
        additive_out = model(ids, attention_mask=additive, use_cache=False, output_attentions=True)
        assert_close(additive_out.logits, masked.logits, FORWARD_TOL)
        assert torch.equal(masked.attentions[0], additive_out.attentions[0])

        # A fully hidden row keeps finite output and zero probabilities.
        hidden_mask = torch.tril(torch.ones(1, 1, query, key, dtype=torch.bool))
        hidden_mask[:, :, 2, :] = False
        hidden_out = model(
            ids, attention_mask=hidden_mask, use_cache=False, output_attentions=True
        )
        assert torch.isfinite(hidden_out.logits).all()
        for weights in hidden_out.attentions:
            assert torch.equal(
                weights[..., 2, :], torch.zeros_like(weights[..., 2, :])
            )

        # Masks keyed by layer type are forwarded to the matching layers.
        causal = torch.tril(torch.ones(1, 1, query, key, dtype=torch.bool))
        distances = torch.arange(query)[:, None] - torch.arange(key)[None, :]
        sliding = causal & (distances < config.window_size)
        per_layer = {
            "sliding_attention": sliding,
            "full_attention": causal,
        }
        dict_out = model(ids, attention_mask=per_layer, use_cache=False)
        assert_close(dict_out.logits, base, FORWARD_TOL)

        # Packed position resets isolate document blocks.
        positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]])
        packed_a = model(ids, position_ids=positions, use_cache=False).logits
        packed_cached = model(ids, position_ids=positions).logits
        packed_b = model(ids, position_ids=positions, use_cache=False).logits
        assert torch.equal(packed_a, packed_b)
        assert_close(packed_cached, packed_a, FORWARD_TOL)
        plain = model(ids, use_cache=False).logits
        assert not torch.allclose(packed_a, plain)


def test_logits_to_keep_loss_output_capture_and_attention_weights():
    config, model = fixture_model("1")
    ids = INPUT
    with torch.no_grad():
        full = model(ids, use_cache=False).logits
        suffix = model(ids, use_cache=False, logits_to_keep=3).logits
        assert_close(suffix, full[:, -3:], FORWARD_TOL)
        indices = torch.tensor([0, 3, 7])
        selected = model(ids, use_cache=False, logits_to_keep=indices).logits
        assert_close(selected, full[:, indices], FORWARD_TOL)

        labels = ids.clone()
        labels[:, 2] = -100
        output = model(ids, labels=labels, use_cache=False, logits_to_keep=0)
        shift_logits = full[:, :-1].contiguous().view(-1, config.vocab)
        shift_labels = labels[:, 1:].contiguous().view(-1)
        expected_loss = torch.nn.functional.cross_entropy(
            shift_logits, shift_labels, ignore_index=-100
        )
        assert_close(output.loss, expected_loss, LOSS_TOL)

        captured = model(
            ids,
            use_cache=False,
            output_hidden_states=True,
            output_attentions=True,
        )
        assert len(captured.hidden_states) == config.layers_hidden + 1
        assert len(captured.attentions) == config.layers_hidden
        for weights in captured.attentions:
            assert weights.shape == (1, config.attn_heads, 8, 8)
            assert torch.isfinite(weights).all()


def test_generation_config_eos_and_gradient_checkpointing():
    config = Plamo3Config(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        window_size=4,
        sliding_window_pattern=1,
        rope_scaling_factor=1.0,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Plamo3ForCausalLM(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.model.token_embedding.weight.fill_(1.0)
        model.lm_head.weight[16].fill_(1.0)
    model.eval()
    ids = torch.tensor([[1, 3, 4]])
    generation = GenerationConfig(
        bos_token_id=1,
        eos_token_id=[1, 16],
        pad_token_id=0,
        max_new_tokens=4,
        do_sample=False,
        use_cache=True,
    )
    with torch.no_grad():
    # Stop at token 16, distinct from the config EOS 2.
        stopped = model.generate(ids, generation_config=generation)
    assert stopped.tolist()[-1][-1] == 16
    assert stopped.shape[1] == ids.shape[1] + 1

    with torch.no_grad():
    # Without the generation EOS list, token 16 is not a stop condition.
        continued = model.generate(ids, max_new_tokens=4, do_sample=False, use_cache=True)
    assert continued.shape[1] == ids.shape[1] + 4
    assert torch.all(continued[:, -4:] == 16)

    config2, model2 = fixture_model("1")
    model2.train()
    model2.gradient_checkpointing_enable()
    ids2 = INPUT.requires_grad_(False)
    out = model2(ids2, use_cache=True)
    assert out.cache is None
    loss = out.logits.float().sum()
    loss.backward()
    assert model2.model.token_embedding.weight.grad is not None
    model2.gradient_checkpointing_disable()


def test_node_metadata_accessors_and_replacements():
    config, model = fixture_model("2")
    assert config.tie_word_embeddings is True
    assert model.lm_head.weight is model.model.token_embedding.weight

    assert model.node_name == "model" and model.node_path == "."
    layer = model.model.layers[0]
    assert layer.node_path == ".text.layer.0"
    assert layer.self_attn.node_path == ".text.layer.0.self_attn"
    assert model.lm_head.node_path == ".text.lm_head"

    old_input = model.get_input_embeddings()
    replacement = nn.Embedding(config.vocab, config.hidden_size, padding_idx=config.pad_token_id)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert replacement.node_path == old_input.node_path

    old_output = model.get_output_embeddings()
    new_output = nn.Linear(config.hidden_size, max(config.vocab, config.hidden_size), bias=False)
    model.set_output_embeddings(new_output)
    assert model.get_output_embeddings() is new_output
    assert new_output.node_path == old_output.node_path
    assert model.lm_head is new_output

    assert model.get_decoder() is model.model
    fresh = Plamo3Model(config)
    model.set_decoder(fresh)
    assert model.get_decoder() is fresh
    assert fresh.node_path == ".text"

    # Backbone accessors also retain node identity.
    backbone = Plamo3Model(config)
    old_embedding = backbone.get_input_embeddings()
    new_embedding = nn.Embedding(config.vocab, config.hidden_size)
    backbone.set_input_embeddings(new_embedding)
    assert backbone.get_input_embeddings() is new_embedding
    assert new_embedding.node_path == old_embedding.node_path


def test_calibration_replay_uses_captured_rotary_inputs():
    config, model = fixture_model("1")
    layer = model.model.layers[0]
    captured = {}
    layer_outputs = []

    def pre_hook(module, args, kwargs):
        captured["args"] = tuple(args)
        captured["kwargs"] = dict(kwargs)

    def out_hook(module, args, output):
        layer_outputs.append(output.detach().clone())

    pre_handle = layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
    out_handle = layer.register_forward_hook(out_hook)
    try:
        with torch.no_grad():
            model(INPUT, use_cache=False)
    finally:
        pre_handle.remove()
        out_handle.remove()
    assert captured and layer_outputs
    assert "position_embeddings" in captured["kwargs"]
    hidden = captured["args"][0]
    kwargs = dict(captured["kwargs"])

    class _ForbiddenRotary(nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("rotary buffer read during replay")

    saved_rotary = model.model.rotary_emb
    model.model.rotary_emb = _ForbiddenRotary()
    try:
        with torch.no_grad():
            replayed = layer(hidden, **kwargs)
    finally:
        model.model.rotary_emb = saved_rotary
    torch.testing.assert_close(replayed, layer_outputs[0], atol=1e-6, rtol=1e-6)

    # A full forward call computes its rotary inputs once and passes them to
    # every layer, so replacing the root module during a layer call is safe.
    assert torch.equal(
        model(INPUT, use_cache=False).logits,
        model(INPUT, use_cache=False).logits,
    )


def _released_weights(state):
    top = {
        "model.token_embedding": "model.embed_tokens",
        "model.final_layernorm": "model.norm",
    }
    layer = {
        "self_attn.fused_qkv": "mixer.qkv_proj",
        "self_attn.out": "mixer.o_proj",
        "self_attn.q_norm": "mixer.q_norm",
        "self_attn.k_norm": "mixer.k_norm",
        "input_layernorm": "pre_mixer_norm",
        "post_attn_layernorm": "post_mixer_norm",
        "pre_feedforward_layernorm": "pre_mlp_norm",
        "post_feedforward_layernorm": "post_mlp_norm",
        "mlp.fused_gate_up": "mlp.gate_up_proj",
        "mlp.down": "mlp.down_proj",
    }
    released = {}
    for key, value in state.items():
        if key.startswith("model.layers."):
            remainder = key[len("model.layers.") :]
            index, _, tail = remainder.partition(".")
            for source, target in layer.items():
                if tail.startswith(source + "."):
                    tail = target + tail[len(source) :]
                    break
                if tail == source:
                    tail = target
                    break
            released[f"model.layers.layers.{index}.{tail}"] = value
            continue
        for source, target in top.items():
            if key == source or key.startswith(source + "."):
                key = target + key[len(source) :]
                break
        released[key] = value
    return released


def _fixture_source(work_dir, prefix="1"):
    source = work_dir / f"source-{prefix}"
    source.mkdir()
    config = fixture_config(prefix)
    (source / "config.json").write_text(
        json.dumps(
            {
                **config.to_dict(),
                "model_type": "plamo3",
                "architectures": ["Plamo3ForCausalLM"],
            },
            indent=2,
        )
    )
    weights = load_file(FIXTURE / f"{prefix}-weights.safetensors")
    weights = {canonicalize_checkpoint_leaf(k): v for k, v in weights.items()}
    save_file(_released_weights(weights), source / "model.safetensors")
    tokenizer = Plamo3Tokenizer.load(FIXTURE)
    tokenizer.save(source)
    return source, config


def test_local_loader_released_checkpoint_save_reload_and_gptqmodel_load(work_dir):
    source, _config = _fixture_source(work_dir)
    expected = load_file(FIXTURE / "1-expected.safetensors")

    loaded = Plamo3QModel.loader.load(
        source, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        assert_close(loaded(INPUT, use_cache=False).logits, expected["logits"], FORWARD_TOL)

    direct = Plamo3ForCausalLM.load(
        source, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        assert_close(direct(INPUT, use_cache=False).logits, expected["logits"], FORWARD_TOL)

    saved = work_dir / "saved"
    loaded.save(saved)
    saved_tensors = load_file(saved / "model.safetensors")
    assert set(saved_tensors) == set(loaded.state_dict())
    assert "model.token_embedding.weight" in saved_tensors
    assert "model.final_layernorm.weight" in saved_tensors
    assert "model.layers.0.self_attn.fused_qkv.weight" in saved_tensors
    for key in saved_tensors:
        assert not key.startswith("model.embed_tokens.")
        assert not key.startswith("model.norm.")
        assert "layers.layers" not in key
        assert ".mixer." not in key
        assert ".pre_mixer_norm." not in key
        assert ".post_mixer_norm." not in key
        assert ".pre_mlp_norm." not in key
        assert ".post_mlp_norm." not in key
        assert "gate_up_proj" not in key and "down_proj" not in key

    reloaded = Plamo3QModel.loader.load(
        saved, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[name], value, atol=0, rtol=0)
    with torch.no_grad():
        assert_close(reloaded(INPUT, use_cache=False).logits, expected["logits"], FORWARD_TOL)

    wrapper = GPTQModel.load(
        str(source),
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
        attn=EagerAttn(),
    )
    assert isinstance(wrapper.model, Plamo3ForCausalLM)
    assert isinstance(wrapper.tokenizer, Plamo3Tokenizer)
    with torch.no_grad():
        assert_close(wrapper.model(INPUT, use_cache=False).logits, expected["logits"], FORWARD_TOL)


def _quantization_source(work_dir):
    source = work_dir / "quant-source"
    source.mkdir()
    config = Plamo3Config(
        vocab_size=37,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        window_size=4,
        sliding_window_pattern=2,
        rope_scaling_factor=1.0,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    (source / "config.json").write_text(
        json.dumps(
            {
                **config.to_dict(),
                "model_type": "plamo3",
                "architectures": ["Plamo3ForCausalLM"],
            },
            indent=2,
        )
    )
    torch.manual_seed(13)
    model = Plamo3ForCausalLM(config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 1:
                parameter.normal_(0.0, 0.1)
    save_file(
        {key: value.contiguous() for key, value in model.state_dict().items()},
        source / "model.safetensors",
    )
    tokenizer = Plamo3Tokenizer.load(FIXTURE)
    tokenizer.save(source)
    return source


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_tiny_quantization_cpu_roundtrip(work_dir, monkeypatch, method):
    """CPU settings: 4-bit, group 16, float16 storage, deterministic calibration."""
    from gptqmodel.looper import awq_processor
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear

    source = _quantization_source(work_dir)
    if method == "gptq":
        config = GPTQConfig(
            bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), desc_act=False
        )
        backend = BACKEND.GPTQ_TORCH
        expected_type = TorchLinear
    else:
        config = AWQConfig(
            bits=4, group_size=16, sym=True, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False)
        )
        backend = BACKEND.AWQ_TORCH
        expected_type = AwqTorchLinear

    applied_scales = []
    if method == "awq":
        original_apply_scale = awq_processor.apply_scale

        def record_apply_scale(module, scales_list, *args, **kwargs):
            applied_scales.extend(scales_list)
            return original_apply_scale(module, scales_list, *args, **kwargs)

        monkeypatch.setattr(awq_processor, "apply_scale", record_apply_scale)

    wrapper = GPTQModel.load(
        str(source),
        quantization=config,
        dtypes=DtypeConfig(compute=torch.float16),
        backend=backend,
        attn=EagerAttn(),
    )
    calibration = CalibrationConfig(
        dataset=[
            {
                "input_ids": [1, 3, 4, 5, 6, 7, 8, 9],
                "attention_mask": [1] * 8,
            }
        ],
        min_length=1,
        batch_size=1,
        sort=None,
    )
    wrapper.quantize(calibration, backend=backend)
    if method == "awq":
        assert applied_scales == []
        assert wrapper.awq_fold_declarations(wrapper.model.model.layers[0]) == []

    packed = {
        name
        for name, module in wrapper.model.named_modules()
        if isinstance(module, expected_type)
    }
    expected_packed = {
        f"model.layers.{layer}.{suffix}"
        for layer in range(2)
        for suffix in (
            "self_attn.fused_qkv",
            "self_attn.out",
            "mlp.fused_gate_up",
            "mlp.down",
        )
    }
    assert packed == expected_packed

    destination = work_dir / f"{method}-packed"
    wrapper.save(str(destination))
    saved_tensors = {}
    for shard in destination.glob("*.safetensors"):
        saved_tensors.update(load_file(shard))
    assert saved_tensors
    assert any(
        key.startswith("model.layers.0.self_attn.fused_qkv.") for key in saved_tensors
    )
    for key in saved_tensors:
        assert "layers.layers" not in key
        assert ".mixer." not in key
        assert "model.embed_tokens" not in key
        assert "model.norm." not in key
        assert "gate_up_proj" not in key and "down_proj" not in key

    reloaded = GPTQModel.load(
        str(destination),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    packed_reloaded = {
        name
        for name, module in reloaded.model.named_modules()
        if isinstance(module, expected_type)
    }
    assert packed_reloaded == expected_packed
    ids = torch.tensor([[1, 3, 4, 5, 6]])
    with torch.no_grad():
        before = wrapper.model(ids, use_cache=False).logits
        after = reloaded.model(ids, use_cache=False).logits
        assert torch.isfinite(before).all()
        assert torch.isfinite(after).all()
        torch.testing.assert_close(after, before, atol=2e-3, rtol=2e-3)
        generated = reloaded.generate(
            inputs=ids, max_new_tokens=2, do_sample=False, use_cache=True
        )
    assert generated.shape[0] == 1
    assert ids.shape[1] <= generated.shape[1] <= ids.shape[1] + 2
    assert torch.equal(generated[:, : ids.shape[1]], ids)


def test_sdpa_additive_mask_matches_eager_and_hidden_rows():
    config, eager = fixture_model("1")
    config._attn_implementation = "sdpa"
    sdpa = Plamo3ForCausalLM(config).eval()
    weights = load_file(FIXTURE / "1-weights.safetensors")
    sdpa.load_state_dict({canonicalize_checkpoint_leaf(k): v for k, v in weights.items()}, strict=True)

    query = key = INPUT.shape[1]
    mask = torch.full((1, 1, query, key), torch.finfo(torch.float32).min)
    torch.manual_seed(19)
    bias = torch.randn(1, 1, query, key) * 0.25
    causal = torch.tril(torch.ones(1, 1, query, key, dtype=torch.bool))
    mask = torch.where(causal, bias, mask)
    mask[:, :, 2, :] = torch.finfo(torch.float32).min

    with torch.no_grad():
        eager_out = eager(INPUT, attention_mask=mask, use_cache=False).logits
        sdpa_out = sdpa(INPUT, attention_mask=mask, use_cache=False).logits
        plain_eager = eager(INPUT, use_cache=False).logits
        plain_sdpa = sdpa(INPUT, use_cache=False).logits
    assert torch.isfinite(eager_out).all()
    assert torch.isfinite(sdpa_out).all()
    assert_close(sdpa_out, eager_out, FORWARD_TOL)
    assert_close(plain_sdpa, plain_eager, FORWARD_TOL)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA attention backends unavailable",
)
@pytest.mark.parametrize("implementation", ["flash_attention_2", "flex_attention"])
def test_optional_cuda_attention_backends_match_eager(implementation):
    from gptqmodel.models.ports.runtime import is_torch_flex_attn_available

    if implementation == "flash_attention_2":
        pytest.importorskip("flash_attn")
    elif not is_torch_flex_attn_available():
        pytest.skip("PyTorch flex attention unavailable")
    # 16:1 GQA exercises flex decode with the sparse 128-token block mask.
    overrides = {
        "hidden_size": 1024,
        "vocab_size": 128,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 64,
    }
    eager = tiny_model(attn_implementation="eager", **overrides).to(device="cuda", dtype=torch.bfloat16)
    backend = tiny_model(attn_implementation=implementation, **overrides).to(device="cuda", dtype=torch.bfloat16)
    backend.load_state_dict(eager.state_dict())
    ids = torch.tensor([[1, 5, 7, 3, 9, 2, 11, 4, 6, 8, 10, 12]], device="cuda")
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        expected = eager(ids, attention_mask=mask, use_cache=False).logits
        actual = backend(ids, attention_mask=mask, use_cache=False).logits
        expected_generation = eager.generate(
            ids, attention_mask=mask, do_sample=False, max_new_tokens=4
        )
        actual_generation = backend.generate(
            ids, attention_mask=mask, do_sample=False, max_new_tokens=4
        )
    assert actual.isfinite().all()
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    assert torch.equal(actual_generation, expected_generation)
    torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.1)


def test_explicit_cache_is_consumed_when_cache_output_is_disabled():
    model = tiny_model()
    with torch.no_grad():
        full = model(INPUT, use_cache=False).logits
        cache = model(INPUT[:, :-1], use_cache=True).cache
        continuation = model(INPUT[:, -1:], cache=cache, use_cache=False)
    assert continuation.cache is None
    assert cache.get_seq_length() == INPUT.size(1)
    assert_close(continuation.logits, full[:, -1:], FORWARD_TOL)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_precomputed_attention_mask_keeps_broadcast_queries_and_key_prefix(backend):
    model = tiny_model(attn_implementation=backend)
    # All queries may attend only to key zero. The last columns are placeholders
    # for future keys outside the current model input.
    visible = torch.zeros(1, 1, 1, INPUT.size(1) + 3, dtype=torch.bool)
    visible[..., 0] = True
    explicit = visible[..., :INPUT.size(1)].expand(-1, -1, INPUT.size(1), -1)
    with torch.no_grad():
        actual = model(INPUT, attention_mask=visible, use_cache=False).logits
        expected = model(INPUT, attention_mask=explicit, use_cache=False).logits
    assert_close(actual, expected, FORWARD_TOL)


def test_partial_mask_mapping_requires_every_attention_pattern():
    model = tiny_model()
    mask = torch.ones(1, 1, INPUT.size(1), INPUT.size(1), dtype=torch.bool).tril()
    cache = DynamicCache(config=model.config)
    with pytest.raises(KeyError, match="full_attention"):
        model(INPUT, attention_mask={"sliding_attention": mask}, cache=cache, use_cache=True)
    assert cache.get_seq_length() == 0


def test_direct_loader_preserves_existing_padded_lm_head(work_dir):
    config = tiny_config(hidden_size=32)
    model = Plamo3ForCausalLM(config)
    head_weight = torch.arange(48 * config.hidden_size, dtype=torch.float32).reshape(48, -1) / 1000
    checkpoint = {**model.state_dict(), "lm_head.weight": head_weight}
    config.save(work_dir)
    save_file(checkpoint, work_dir / "model.safetensors")

    restored = Plamo3ForCausalLM.load(work_dir, dtype=torch.float32)
    torch.testing.assert_close(restored.lm_head.weight, head_weight)
    assert restored(INPUT).logits.shape[-1] == 37


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_precomputed_mask_uses_absolute_rows_with_sliding_cache(backend):
    model = tiny_model(attn_implementation=backend)
    positions = torch.arange(INPUT.size(1) + 2)
    distance = positions[:, None] - positions[None, :]
    masks = {
        "sliding_attention": ((distance >= 0) & (distance < 4))[None, None],
        "full_attention": (distance >= 0)[None, None],
    }
    with torch.no_grad():
        full = model(INPUT, use_cache=False).logits
        cache = model(INPUT[:, :5], use_cache=True).cache
        result = model(INPUT[:, 5:], attention_mask=masks, cache=cache, use_cache=True)
    assert_close(result.logits, full[:, 5:], FORWARD_TOL)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two accelerators required for split placement")
def test_cached_forward_with_split_layer_placement(work_dir):
    from gptqmodel.weight_loader import Placement

    source, _ = _fixture_source(work_dir)
    expected = load_file(FIXTURE / "1-expected.safetensors")["logits"]
    model = GPTQModel.load(
        str(source),
        placement=PlacementConfig(plan=Placement({"": "accel:0", "model.layers.[1:]": "accel:1"})),
        dtypes=DtypeConfig(compute=torch.float32),
        attn=EagerAttn(),
    ).model
    assert model.model.rotary_emb.full_attention_inv_freq.device == torch.device("cuda:0")
    assert model.model.layers[1].self_attn.fused_qkv.weight.device == torch.device("cuda:1")
    with torch.inference_mode():
        actual = model(INPUT, use_cache=False).logits
        prefix = model(INPUT[:, :5], use_cache=True)
        suffix = model(INPUT[:, 5:], cache=prefix.cache, use_cache=True)
    assert_close(actual.cpu(), expected, FORWARD_TOL)
    assert_close(torch.cat((prefix.logits.cpu(), suffix.logits.cpu()), dim=1), expected, FORWARD_TOL)
