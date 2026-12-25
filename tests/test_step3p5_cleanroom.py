# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/step3p5/SPEC.md; see NOTICE.
"""Behavioral checks for the Step-3.5-Flash clean-room port.

Frozen fixtures live in ``tests/fixtures/cleanroom/step3p5`` and use the
per-case tolerances from its README.  The tests load through the public
``MODEL_MAP`` loader and compare against the frozen observations.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.step3p5 import Step3p5QModel
from gptqmodel.models.ports.runtime import (
    DynamicCache,
    GradientCheckpointingLayer,
    StaticCache,
)
from gptqmodel.models.ports.step3p5 import (
    Step3p5Config,
    Step3p5ForCausalLM,
    Step3p5Model,
)
from gptqmodel.models.ports.step3p5.modeling_step3p5 import (
    Step3p5Attention,
    Step3p5DecoderLayer,
    Step3p5Experts,
    Step3p5MLP,
    Step3p5MoE,
    Step3p5RMSNorm,
    Step3p5Router,
)
from gptqmodel_torch import defusing


ROOT = Path(__file__).parent / "fixtures" / "cleanroom" / "step3p5"
CASES = ("dense", "hybrid", "softmax")

ATTN_TOL = {"atol": 2e-6, "rtol": 1e-5}
CACHE_TOL = {"atol": 5e-6, "rtol": 2e-5}
LOGIT_TOL = {"atol": 2e-5, "rtol": 2e-5}
LOSS_TOL = {"atol": 2e-6, "rtol": 2e-6}

_TINY = {
    "vocab_size": 16,
    "hidden_size": 8,
    "intermediate_size": 8,
    "moe_intermediate_size": 4,
    "share_expert_dim": 4,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_attention_groups": 1,
    "head_dim": 4,
    "moe_num_experts": 4,
    "moe_top_k": 2,
    "layer_types": ["full_attention", "full_attention"],
    "moe_layers_enum": "0,1",
}


def _tiny(**overrides):
    return {**_TINY, **overrides}


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _payload(case: str, **overrides):
    payload = json.loads((ROOT / f"{case}.json").read_text())
    payload["model_type"] = "step3p5"
    payload["architectures"] = ["Step3p5ForCausalLM"]
    payload.update(overrides)
    return payload


def _write_checkpoint(
    directory: Path,
    case: str = "hybrid",
    *,
    layout: str = "weights",
    payload=None,
    state=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    payload = _payload(case) if payload is None else payload
    (directory / "config.json").write_text(json.dumps(payload))
    if state is None:
        shutil.copyfile(ROOT / f"{case}.{layout}.safetensors", directory / "model.safetensors")
    else:
        save_file(state, str(directory / "model.safetensors"))
    return directory


def _load(directory: Path, *, dtype=torch.float32, attn_implementation="eager"):
    loader = MODEL_MAP["step3p5"].loader
    return loader.from_pretrained(
        directory, dtype=dtype, attn_implementation=attn_implementation
    ).eval()


def _close(actual, expected, *, tol, label):
    assert isinstance(actual, torch.Tensor), label
    assert actual.shape == expected.shape, f"{label}: {actual.shape} vs {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: {actual.dtype} vs {expected.dtype}"
    assert torch.isfinite(actual).all(), f"{label}: nonfinite output"
    torch.testing.assert_close(actual, expected, **tol, equal_nan=False, msg=label)


# ---------------------------------------------------------------------------
# Configuration contract


def test_config_defaults_and_runtime_properties():
    config = Step3p5Config()
    assert config.model_type == "step3p5"
    assert config.vocab_size == 128815
    assert config.hidden_size == 4096
    assert config.intermediate_size == 11264
    assert config.num_hidden_layers == 45
    assert config.num_nextn_predict_layers == 0
    assert config.max_position_embeddings == config.max_seq_len == 128000
    assert config.num_attention_heads == 64
    assert config.num_attention_groups == config.num_key_value_heads == 8
    assert config.head_dim == 128
    assert config.attention_other_setting == {
        "num_attention_heads": 64,
        "num_attention_groups": 8,
        "head_dim": 128,
    }
    assert config.layer_types is None
    assert config.sliding_window is None
    assert config.moe_num_experts == config.experts == 288
    assert config.moe_top_k == config.experts_per_token == 8
    assert config.moe_intermediate_size == 1280
    assert config.share_expert_dim == config.share_expert_dims == 1280
    assert config.moe_router_activation == "sigmoid"
    assert config.moe_router_scaling_factor == 1.0
    assert config.pad_token_id is None
    assert config.bos_token_id is None
    assert config.eos_token_id is None
    assert config.rope_theta == 10000.0
    assert config.partial_rotary_factor == config.partial_rotary_factors == 1.0
    assert config.rope_parameters == {
        "full_attention": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "head_dim": 128,
        }
    }
    assert config.yarn_only_types is None
    assert config.rms_norm_eps == 1e-5
    assert config.initializer_range == 0.02
    assert config.attention_dropout == 0.0
    assert config.use_cache is True
    assert config.use_moe is True
    assert config.use_qk_norm is True
    assert config.use_head_wise_attn_gate is True
    assert config.use_moe_router_bias is True
    assert config.need_fp32_gate is True
    assert config.norm_expert_weight is True
    assert config.zero_centered is True
    assert config.sink is False
    assert config.tie_word_embeddings is False
    assert config.moe_layer_offset == 0
    assert config.moe_every_n_layer == 1
    assert config.swiglu_limits == 0.0
    assert config.swiglu_limits_shared == 0.0
    assert config.use_rope_layers == []
    assert config.vocab == 128815
    assert config.layers_hidden == 45
    assert config.attention_heads == 64
    assert config.key_value_heads == 8
    assert config.moe_layers == list(range(3, 45))
    assert config.sliding_attention_heads == 64
    assert config.sliding_attention_key_value_heads == 8
    assert config.sliding_attention_head_dim == 128


def test_config_released_layout_and_rope_normalization():
    layer_types = [
        "full_attention" if index % 4 == 0 else "sliding_attention"
        for index in range(48)
    ]
    theta = [
        5_000_000.0 if kind == "full_attention" else 10_000.0
        for kind in layer_types
    ]
    factors = [
        0.5 if kind == "full_attention" else 1.0 for kind in layer_types
    ]
    limits = [0.0] * 48
    limits[43] = limits[44] = 7.0
    shared_limits = [0.0] * 48
    shared_limits[44] = 16.0
    config = Step3p5Config(
        vocab_size=128896,
        hidden_size=4096,
        intermediate_size=11264,
        num_hidden_layers=45,
        num_nextn_predict_layers=3,
        max_position_embeddings=262144,
        max_seq_len=262144,
        num_attention_heads=64,
        num_attention_groups=8,
        head_dim=128,
        attention_other_setting={
            "attention_type": "sliding_attention",
            "num_attention_heads": 96,
            "num_attention_groups": 8,
            "head_dim": 128,
            "true_head_dim": 128,
        },
        layer_types=layer_types,
        sliding_window=512,
        moe_num_experts=288,
        moe_top_k=8,
        moe_intermediate_size=1280,
        share_expert_dim=1280,
        moe_router_activation="sigmoid",
        moe_router_scaling_factor=3.0,
        bos_token_id=0,
        eos_token_id=[1, 2, 128007],
        rope_theta=theta,
        partial_rotary_factors=factors,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 2.0,
            "original_max_position_embeddings": 131072,
            "low_freq_factor": 1.0,
            "high_freq_factor": 32.0,
        },
        yarn_only_types=["full_attention"],
        swiglu_limits=limits,
        swiglu_limits_shared=shared_limits,
    )
    assert config.vocab == 128896
    assert config.layers_hidden == 45
    assert config.num_nextn_predict_layers == 3
    assert config.max_position_embeddings == config.max_seq_len == 262144
    assert config.attention_heads == 64
    assert config.key_value_heads == 8
    assert config.sliding_attention_heads == 96
    assert config.sliding_attention_key_value_heads == 8
    assert config.sliding_attention_head_dim == 128
    assert config.moe_router_scaling_factor == 3.0
    assert config.bos_token_id == 0
    assert config.eos_token_id == [1, 2, 128007]
    assert config.sliding_window == 512
    assert config.moe_layers == list(range(3, 45))
    assert config.yarn_only_types == ["full_attention"]
    full = config.rope_parameters["full_attention"]
    sliding = config.rope_parameters["sliding_attention"]
    assert full["rope_type"] == "llama3"
    assert full["rope_theta"] == 5_000_000.0
    assert full["partial_rotary_factor"] == 0.5
    assert full["head_dim"] == 128
    assert full["factor"] == 2.0
    assert full["original_max_position_embeddings"] == 131072
    assert full["low_freq_factor"] == 1.0
    assert full["high_freq_factor"] == 32.0
    assert sliding == {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 1.0,
        "head_dim": 128,
    }
    assert len(config.rope_theta) == 48
    assert len(config.partial_rotary_factors) == 48
    assert config.swiglu_limits[43] == config.swiglu_limits[44] == 7.0
    assert config.swiglu_limits_shared[44] == 16.0
    assert all(value == 0.0 for index, value in enumerate(config.swiglu_limits_shared) if index != 44)
    with torch.device("meta"):
        model = Step3p5ForCausalLM(config)
    assert model.model.layers[0].self_attn.q.weight.shape == (8192, 4096)
    assert model.model.layers[1].self_attn.q.weight.shape == (12288, 4096)
    assert model.model.layers[1].self_attn.k.weight.shape == (1024, 4096)


def test_config_accepts_backbone_only_rope_schedules_with_mtp():
    config = Step3p5Config(
        **_tiny(
            layer_types=["full_attention", "sliding_attention", "sliding_attention"],
            num_nextn_predict_layers=1,
            sliding_window=4,
            rope_theta=[50000.0, 10000.0],
            partial_rotary_factors=[0.5, 1.0],
        )
    )
    model = Step3p5ForCausalLM(config)
    assert len(model.model.layers) == 2
    assert model.model.rotary_emb.full_attention_inv_freq.numel() == 1
    assert model.model.rotary_emb.sliding_attention_inv_freq.numel() == 2
    assert config.rope_theta == [50000.0, 10000.0, 10000.0]


def test_longrope_defaults_to_full_head_width():
    config = Step3p5Config(
        **_tiny(
            use_moe=False,
            max_position_embeddings=32,
            rope_parameters={
                "rope_type": "longrope",
                "original_max_position_embeddings": 4,
                "short_factor": [1.0, 1.0],
                "long_factor": [2.0, 3.0],
            },
        )
    )
    model = Step3p5ForCausalLM(config).eval()
    rotary = model.model.rotary_emb
    torch.testing.assert_close(rotary.full_attention_inv_freq, torch.tensor([1.0, 0.01]))
    with torch.inference_mode():
        assert torch.isfinite(model(torch.tensor([[1, 2, 3, 4, 5]]), use_cache=False).logits).all()
    torch.testing.assert_close(rotary.full_attention_inv_freq, torch.tensor([0.5, 0.01 / 3]))


def test_config_roundtrip_preserves_schedules_and_rope(tmp_path):
    payload = json.loads((ROOT / "hybrid.json").read_text())
    config = Step3p5Config(**payload)
    serialized = config.to_dict()
    assert serialized["model_type"] == "step3p5"
    assert serialized["layer_types"] == payload["layer_types"]
    restored = Step3p5Config.from_dict(serialized)
    for name in (
        "layer_types",
        "rope_parameters",
        "rope_theta",
        "partial_rotary_factors",
        "partial_rotary_factor",
        "swiglu_limits",
        "swiglu_limits_shared",
        "use_rope_layers",
        "attention_other_setting",
        "moe_layers_enum",
        "yarn_only_types",
    ):
        assert getattr(restored, name) == getattr(config, name), name
    assert restored.moe_layers == [1, 2, 3]
    directory = tmp_path / "config"
    config.save_pretrained(directory)
    loaded = MODEL_MAP["step3p5"].loader.load_config(directory)
    assert loaded.rope_parameters == config.rope_parameters
    assert loaded.layer_types == config.layer_types
    assert loaded.swiglu_limits == config.swiglu_limits
    assert loaded.swiglu_limits_shared == config.swiglu_limits_shared
    assert loaded.yarn_only_types == config.yarn_only_types


def test_config_per_kind_rope_parameters_and_legacy_inputs():
    config = Step3p5Config(
        num_hidden_layers=2,
        layer_types=["full_attention", "sliding_attention"],
        rope_theta=[20000.0, 10000.0],
        partial_rotary_factors=[0.5, 1.0],
        rope_parameters={
            "full_attention": {
                "rope_type": "linear",
                "factor": 2.0,
                "rope_theta": 20000.0,
                "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {"rope_type": "default"},
        },
    )
    full = config.rope_parameters["full_attention"]
    sliding = config.rope_parameters["sliding_attention"]
    assert full["rope_type"] == "linear"
    assert full["factor"] == 2.0
    assert full["rope_theta"] == 20000.0
    assert full["partial_rotary_factor"] == 0.5
    assert sliding["rope_type"] == "default"
    assert sliding["rope_theta"] == 10000.0
    assert sliding["partial_rotary_factor"] == 1.0
    legacy = Step3p5Config(
        num_hidden_layers=1,
        layer_types=["full_attention"],
        rope_scaling={"type": "linear", "factor": 2.0},
    )
    assert legacy.rope_parameters["full_attention"]["rope_type"] == "linear"
    assert legacy.rope_parameters["full_attention"]["factor"] == 2.0


def test_config_alias_equal_values_and_conflicts():
    config = Step3p5Config(
        max_position_embeddings=4096,
        max_seq_len=4096,
        num_attention_groups=4,
        num_key_value_heads=4,
        moe_num_experts=8,
        experts=8,
        moe_top_k=2,
        experts_per_token=2,
        share_expert_dim=16,
        share_expert_dims=16,
        partial_rotary_factor=0.5,
        partial_rotary_factors=0.5,
    )
    assert config.max_position_embeddings == config.max_seq_len == 4096
    assert config.num_attention_groups == config.num_key_value_heads == 4
    assert config.moe_num_experts == config.experts == 8
    assert config.moe_top_k == config.experts_per_token == 2
    assert config.share_expert_dim == config.share_expert_dims == 16
    assert config.partial_rotary_factor == config.partial_rotary_factors == 0.5

    for kwargs in (
        {"max_position_embeddings": 2048, "max_seq_len": 4096},
        {"num_attention_groups": 4, "num_key_value_heads": 8},
        {"moe_num_experts": 8, "experts": 4},
        {"moe_top_k": 2, "experts_per_token": 4},
        {"share_expert_dim": 16, "share_expert_dims": 8},
        {"partial_rotary_factor": 0.5, "partial_rotary_factors": 1.0},
    ):
        with pytest.raises(ValueError):
            Step3p5Config(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 0},
        {"hidden_size": -1},
        {"num_hidden_layers": 0},
        {"num_nextn_predict_layers": -1},
        {"moe_layer_offset": -1},
        {"moe_every_n_layer": 0},
        {"rms_norm_eps": 0.0},
        {"initializer_range": 0.0},
        {"attention_dropout": -0.1},
        {"num_attention_heads": 5, "num_attention_groups": 2},
        {
            "attention_other_setting": {
                "num_attention_heads": 5,
                "num_attention_groups": 2,
                "head_dim": 4,
            }
        },
        {
            "attention_other_setting": {
                "num_attention_groups": 4,
                "num_key_value_heads": 8,
            }
        },
        {"attention_other_setting": {"unknown": 1}},
        {"moe_top_k": 289},
        {"moe_num_experts": 0},
        {"moe_router_activation": "gelu"},
        {"moe_router_scaling_factor": 0.0},
        {"moe_layers_enum": "1,1"},
        {"moe_layers_enum": "0,45"},
        {"moe_layers_enum": "1,,2"},
        {"moe_layers_enum": "abc"},
        {"moe_layers_enum": 1},
        {"swiglu_limits": -1.0},
        {"swiglu_limits_shared": [-1.0, 0.0]},
        {"sliding_window": 0},
        {"layer_types": ["full_attention"]},
        {"layer_types": ["full_attention", "conv"]},
        {"rope_theta": 0.0},
        {"rope_scaling": {"rope_type": "unknown"}},
        {"rope_scaling": {"type": "linear", "rope_type": "dynamic", "factor": 2.0}},
        {"rope_scaling": {"rope_type": "linear", "factor": 2.0, "extra": 1}},
        {"rope_scaling": {"rope_type": "linear", "factor": 0.0}},
        {"rope_scaling": {"rope_type": "llama3", "factor": 2.0}},
        {"rope_scaling": {"unknown_kind": {"rope_type": "linear", "factor": 2.0}}},
        {
            "num_hidden_layers": 2,
            "layer_types": ["full_attention", "full_attention"],
            "rope_theta": [10000.0, 20000.0],
        },
        {
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "partial_rotary_factor": 0.0,
        },
        {
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "head_dim": 8,
            "partial_rotary_factor": 0.125,
        },
        {"use_rope_layers": 2},
        {"num_hidden_layers": 2, "layer_types": ["full_attention", "full_attention"], "use_rope_layers": [0, 2]},
        {"num_hidden_layers": 2, "layer_types": ["full_attention", "full_attention"], "use_rope_layers": [0]},
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        Step3p5Config(**kwargs)


def test_config_schedule_lengths_and_moe_layer_selection():
    layer_types = [
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ]
    config = Step3p5Config(
        **_tiny(
            num_hidden_layers=4,
            num_nextn_predict_layers=2,
            layer_types=layer_types,
            sliding_window=4,
            rope_theta=[10000.0] * 6,
            partial_rotary_factors=[0.5] * 6,
            swiglu_limits=[0.0, 7.0, 7.0, 7.0, 0.0, 0.0],
            swiglu_limits_shared=[0.0, 0.0, 0.0, 16.0, 0.0, 0.0],
            use_rope_layers=[True, True, False, True, False, False],
            moe_layers_enum=[3, 1, 2],
        )
    )
    assert config.moe_layers == [1, 2, 3]
    model = Step3p5ForCausalLM(config)
    assert len(model.model.layers) == 4
    assert model.model.rotary_emb.layer_types == layer_types
    assert not any("layers.4" in key or "layers.5" in key for key in model.state_dict())

    empty = Step3p5Config(**_tiny(moe_layers_enum=""))
    assert empty.moe_layers == []
    dense = Step3p5Config(**_tiny(use_moe=False))
    assert dense.moe_layers == []
    sorted_indices = Step3p5Config(**_tiny(moe_layers_enum=[1, 0]))
    assert sorted_indices.moe_layers == [0, 1]


def test_model_construction_requirements():
    missing_layer_types = Step3p5Config(**_tiny(layer_types=None))
    with pytest.raises(ValueError, match="layer_types"):
        Step3p5ForCausalLM(missing_layer_types)
    sliding_without_window = Step3p5Config(
        **{**_TINY, "layer_types": ["full_attention", "sliding_attention"]},
        sliding_window=None,
    )
    with pytest.raises(ValueError, match="sliding_window"):
        Step3p5Model(sliding_without_window)
    valid = Step3p5Config(
        **{**_TINY, "layer_types": ["full_attention", "sliding_attention"]},
        sliding_window=4,
    )
    model = Step3p5ForCausalLM(valid)
    assert len(model.model.layers) == 2
    assert isinstance(model.model.layers[0].self_attn, Step3p5Attention)
    assert model.get_input_embeddings() is model.model.token_embedding
    assert model.get_output_embeddings() is model.lm_head


def test_unsupported_attention_sink_fails_before_forward():
    config = Step3p5Config(**_tiny(sink=True))
    with pytest.raises(NotImplementedError, match="sink"):
        Step3p5ForCausalLM(config)


# ---------------------------------------------------------------------------
# Frozen fixture replay


@pytest.mark.parametrize("layout", ["weights", "released"])
@pytest.mark.parametrize("case", CASES)
@torch.inference_mode()
def test_fixture_replay(tmp_path, case, layout):
    directory = _write_checkpoint(tmp_path / f"{case}-{layout}", case, layout=layout)
    model = _load(directory)
    inputs = load_file(str(ROOT / f"{case}.inputs.safetensors"))
    expected = load_file(str(ROOT / f"{case}.expected.safetensors"))
    ids = inputs["ids"]

    full = model(
        input_ids=ids,
        labels=ids,
        use_cache=False,
        output_hidden_states=True,
        output_attentions=True,
        output_router_logits=True,
    )
    _close(full.logits, expected["full"], tol=LOGIT_TOL, label=f"{case}.{layout}.logits")
    _close(full.loss, expected["loss"], tol=LOSS_TOL, label=f"{case}.{layout}.loss")
    assert len(full.hidden_states) == model.config.num_hidden_layers + 1
    _close(
        full.hidden_states[-1],
        expected["hidden"],
        tol=LOGIT_TOL,
        label=f"{case}.{layout}.hidden",
    )
    assert len(full.attentions) == model.config.num_hidden_layers
    for index in range(2):
        _close(
            full.attentions[index],
            expected[f"attention{index}"],
            tol=ATTN_TOL,
            label=f"{case}.{layout}.attention{index}",
        )
    router_keys = sorted(key for key in expected if key.startswith("router"))
    assert len(full.router_logits) == len(router_keys)
    for index, key in enumerate(router_keys):
        _close(
            full.router_logits[index],
            expected[key],
            tol=CACHE_TOL,
            label=f"{case}.{layout}.{key}",
        )

    padded = model(
        input_ids=inputs["padded"],
        attention_mask=inputs["mask"],
        position_ids=inputs["positions"],
        use_cache=False,
    )
    _close(
        padded.logits,
        expected["padded"],
        tol=LOGIT_TOL,
        label=f"{case}.{layout}.padded",
    )

    cache = None
    offset = 0
    for count, total in ((3, 3), (3, 6), (1, 7)):
        step = model(
            input_ids=ids[:, offset : offset + count],
            past_key_values=cache,
            use_cache=True,
        )
        cache = step.cache
        offset += count
        assert isinstance(cache, DynamicCache)
        assert int(cache.get_seq_length(0)) == int(expected[f"step{total}.length"].item())
        _close(
            step.logits,
            expected[f"step{total}.logits"],
            tol=LOGIT_TOL,
            label=f"{case}.{layout}.step{total}.logits",
        )
        assert len(cache.layers) == model.config.num_hidden_layers
        for layer_index, layer in enumerate(cache.layers):
            _close(
                layer.keys,
                expected[f"step{total}.{layer_index}.k"],
                tol=CACHE_TOL,
                label=f"{case}.{layout}/step{total}/{layer_index}.k",
            )
            _close(
                layer.values,
                expected[f"step{total}.{layer_index}.v"],
                tol=CACHE_TOL,
                label=f"{case}.{layout}/step{total}/{layer_index}.v",
            )
        if total in (6, 7):
            assert cache.layers[1].keys.shape[-2] == 3
            assert cache.layers[2].keys.shape[-2] == 3

    payload = _payload(case)
    prompt = ids[:, :5]
    prompt_mask = torch.ones_like(prompt)
    for use_cache in (False, True):
        for sample in (False, True):
            torch.manual_seed(549)
            kwargs = {
                "input_ids": prompt,
                "attention_mask": prompt_mask,
                "max_new_tokens": 4,
                "do_sample": sample,
                "use_cache": use_cache,
                "eos_token_id": payload["eos_token_id"],
                "pad_token_id": payload["pad_token_id"],
            }
            if sample:
                kwargs.update(temperature=0.8, top_k=5)
            generated = model.generate(**kwargs)
            key = ("sample" if sample else "greedy") + (
                "True" if use_cache else "False"
            )
            reference = expected[key]
            assert generated.shape == reference.shape, key
            assert generated.dtype == reference.dtype, key
            assert torch.equal(generated, reference), key


# ---------------------------------------------------------------------------
# Checkpoint contract and strict loading


def test_checkpoint_keys_shapes_and_values(tmp_path):
    weights = load_file(str(ROOT / "hybrid.weights.safetensors"))
    model = _load(_write_checkpoint(tmp_path / "hybrid", "hybrid"))
    state = model.state_dict()
    assert set(state) == set(weights)
    for key, value in weights.items():
        assert state[key].shape == value.shape, key
        assert state[key].dtype == torch.float32, key
        assert torch.equal(state[key], value), key
    assert weights["model.layers.1.mlp.router_bias"].shape == (4,)
    assert weights["model.layers.1.mlp.experts.gate"].shape == (4, 16, 16)
    assert weights["model.layers.1.mlp.experts.up"].shape == (4, 16, 16)
    assert weights["model.layers.1.mlp.experts.down"].shape == (4, 16, 16)
    assert weights["model.layers.1.mlp.shared_experts.gate.weight"].shape == (16, 16)
    assert "model.layers.0.mlp.router.weight" not in weights
    assert "model.layers.0.mlp.router_bias" not in weights


def test_strict_loading_reports_missing_and_rejects_duplicate_targets(tmp_path, caplog):
    weights = load_file(str(ROOT / "hybrid.weights.safetensors"))

    missing = dict(weights)
    missing.pop("lm_head.weight")
    missing_dir = _write_checkpoint(tmp_path / "missing", "hybrid", state=missing)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        loaded = _load(missing_dir)
    assert "MISSING (model keys absent from the checkpoint):" in caplog.text
    assert "lm_head.weight" in caplog.text
    assert torch.isfinite(loaded.lm_head.weight).all()

    unexpected = dict(weights)
    unexpected["model.layers.0.unexpected.weight"] = torch.zeros(1)
    unexpected_dir = _write_checkpoint(tmp_path / "unexpected", "hybrid", state=unexpected)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _load(unexpected_dir)
    assert "UNEXPECTED (checkpoint keys absent from the model):" in caplog.text
    assert "model.layers.0.unexpected.weight" in caplog.text

    duplicate = dict(weights)
    duplicate["model.layers.0.mlp.gate_proj.weight"] = weights[
        "model.layers.0.mlp.gate.weight"
    ].clone()
    duplicate_dir = _write_checkpoint(tmp_path / "duplicate", "hybrid", state=duplicate)
    with pytest.raises(ValueError, match="Conflicting checkpoint keys"):
        _load(duplicate_dir)


def test_save_pretrained_roundtrip(tmp_path):
    model = _load(_write_checkpoint(tmp_path / "source", "hybrid"))
    destination = tmp_path / "saved"
    model.save_pretrained(destination)
    files = list(destination.iterdir())
    assert (destination / "config.json").is_file()
    assert any(path.suffix == ".safetensors" for path in files)
    assert not any(path.suffix in {".bin", ".pt"} for path in files)
    assert not any(path.suffix == ".py" for path in destination.rglob("*"))
    saved = {}
    for shard in destination.glob("*.safetensors"):
        saved.update(load_file(str(shard)))
    assert set(saved) == set(model.state_dict())
    assert "model.token_embedding.weight" in saved
    assert "model.embed_tokens.weight" not in saved
    reloaded = _load(destination)
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    assert reloaded.config.rope_parameters == model.config.rope_parameters
    assert reloaded.config.layer_types == model.config.layer_types


# ---------------------------------------------------------------------------
# Public behavior


@torch.inference_mode()
def test_input_contract_embeddings_and_accessors(tmp_path):
    model = _load(_write_checkpoint(tmp_path / "model", "hybrid"))
    ids = load_file(str(ROOT / "hybrid.inputs.safetensors"))["ids"]
    embedding = model.get_input_embeddings()
    embeds = embedding(ids)

    with pytest.raises(ValueError):
        model()
    with pytest.raises(ValueError):
        model(input_ids=ids, inputs_embeds=embeds)
    with pytest.raises(ValueError):
        model(input_ids=ids.float())
    with pytest.raises(ValueError):
        model(input_ids=ids[0])
    with pytest.raises(ValueError):
        model(inputs_embeds=torch.zeros(2, 7, 15))
    with pytest.raises(ValueError):
        model(inputs_embeds=torch.zeros(2, 7))
    with pytest.raises(ValueError):
        model(inputs_embeds=torch.zeros(2, 7, 16, dtype=torch.long))

    base = model(input_ids=ids, use_cache=False).logits
    from_embeds = model(inputs_embeds=embeds, use_cache=False).logits
    assert torch.equal(base, from_embeds)

    old_embedding = model.model.token_embedding
    replacement = torch.nn.Embedding(
        old_embedding.num_embeddings, old_embedding.embedding_dim
    )
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert replacement.node_name == old_embedding.node_name
    assert replacement.node_path == old_embedding.node_path

    old_head = model.lm_head
    replacement_head = torch.nn.Linear(
        old_head.in_features, old_head.out_features, bias=False
    )
    model.set_output_embeddings(replacement_head)
    assert model.get_output_embeddings() is replacement_head
    assert replacement_head.node_name == old_head.node_name
    assert replacement_head.node_path == old_head.node_path


@torch.inference_mode()
def test_positions_prepared_masks_and_static_cache(tmp_path):
    model = _load(_write_checkpoint(tmp_path / "model", "hybrid"))
    ids = load_file(str(ROOT / "hybrid.inputs.safetensors"))["ids"]
    batch, length = ids.shape
    window = model.config.sliding_window
    base = model(input_ids=ids, use_cache=False).logits

    causal = torch.tril(torch.ones(length, length, dtype=torch.bool))
    query = torch.arange(length)[:, None]
    key = torch.arange(length)[None, :]
    sliding = (key <= query) & (key > query - window)
    full_mask = causal.expand(batch, 1, length, length)
    sliding_mask = sliding.expand(batch, 1, length, length)
    prepared = {
        "full_attention": full_mask,
        "sliding_attention": sliding_mask,
    }
    out_bool = model(input_ids=ids, attention_mask=prepared, use_cache=False)
    torch.testing.assert_close(
        out_bool.logits, base, atol=2e-7, rtol=1e-6
    )
    minimum = torch.finfo(torch.float32).min
    additive = {
        "full_attention": torch.where(full_mask, 0.0, minimum),
        "sliding_attention": torch.where(sliding_mask, 0.0, minimum),
    }
    out_float = model(input_ids=ids, attention_mask=additive, use_cache=False)
    torch.testing.assert_close(
        out_float.logits, base, atol=2e-7, rtol=1e-6
    )
    ones = torch.ones_like(ids)
    out_2d = model(
        input_ids=ids,
        attention_mask={"full_attention": ones, "sliding_attention": ones},
        use_cache=False,
    )
    torch.testing.assert_close(
        out_2d.logits, base, atol=2e-7, rtol=1e-6
    )

    with pytest.raises(ValueError):
        model(
            input_ids=ids,
            attention_mask=torch.ones(2, 6, dtype=torch.long),
            use_cache=False,
        )
    with pytest.raises(ValueError):
        model(
            input_ids=ids,
            attention_mask={"full_attention": full_mask},
            use_cache=False,
        )

    cache_a = model(input_ids=ids[:, :3], use_cache=True).cache
    default_step = model(input_ids=ids[:, 3:6], cache=cache_a, use_cache=True)
    cache_b = model(input_ids=ids[:, :3], use_cache=True).cache
    explicit_step = model(
        input_ids=ids[:, 3:6],
        cache=cache_b,
        position_ids=torch.arange(3, 6).unsqueeze(0),
        use_cache=True,
    )
    torch.testing.assert_close(
        explicit_step.logits, default_step.logits, atol=2e-7, rtol=1e-6
    )
    cache_c = model(input_ids=ids[:, :3], use_cache=True).cache
    batched_step = model(
        input_ids=ids[:, 3:6],
        cache=cache_c,
        position_ids=torch.arange(3, 6).expand(batch, -1),
        use_cache=True,
    )
    torch.testing.assert_close(
        batched_step.logits, default_step.logits, atol=2e-7, rtol=1e-6
    )

    static = StaticCache(config=model.config, max_cache_len=12)
    static_out = model(input_ids=ids, cache=static, use_cache=True)
    torch.testing.assert_close(
        static_out.logits, base, atol=2e-5, rtol=2e-5
    )
    assert int(static.get_seq_length(0)) == length

    chunked = StaticCache(config=model.config, max_cache_len=12)
    chunks = []
    for start, end in ((0, 3), (3, 7)):
        step = model(
            input_ids=ids[:, start:end], cache=chunked, use_cache=True
        )
        chunks.append(step.logits)
    torch.testing.assert_close(
        torch.cat(chunks, dim=1), base, atol=2e-5, rtol=2e-5
    )


@torch.inference_mode()
def test_outputs_labels_logits_to_keep_and_cache_aliases(tmp_path):
    model = _load(_write_checkpoint(tmp_path / "model", "hybrid"))
    ids = load_file(str(ROOT / "hybrid.inputs.safetensors"))["ids"]
    full = model(input_ids=ids, use_cache=False)
    assert full.hidden_states is None
    assert full.attentions is None
    assert full.router_logits is None

    flags = model(
        input_ids=ids,
        use_cache=False,
        output_hidden_states=True,
        output_attentions=True,
        output_router_logits=True,
    )
    assert len(flags.hidden_states) == model.config.num_hidden_layers + 1
    assert len(flags.attentions) == model.config.num_hidden_layers
    assert len(flags.router_logits) == len(model.config.moe_layers)
    assert flags.attentions[0].shape == (2, 4, 7, 7)
    assert flags.attentions[1].shape == (2, 6, 7, 7)
    assert flags.router_logits[0].shape == (14, 4)
    assert flags.router_logits[0].dtype == torch.float32

    assert torch.equal(
        model(input_ids=ids, use_cache=False, logits_to_keep=0).logits,
        full.logits,
    )
    kept = model(input_ids=ids, use_cache=False, logits_to_keep=2).logits
    torch.testing.assert_close(kept, full.logits[:, -2:], atol=1e-6, rtol=1e-6)
    indices = torch.tensor([0, 3, 6])
    indexed = model(
        input_ids=ids, use_cache=False, logits_to_keep=indices
    ).logits
    torch.testing.assert_close(
        indexed, full.logits[:, indices], atol=1e-6, rtol=1e-6
    )
    for invalid in (-1, True):
        with pytest.raises(ValueError):
            model(input_ids=ids, use_cache=False, logits_to_keep=invalid)

    labels = ids.clone()
    labels[0, 0] = -100
    labels[1, 2] = -100
    with_labels = model(input_ids=ids, labels=labels, use_cache=False)
    shifted_logits = full.logits[:, :-1, :].reshape(-1, full.logits.shape[-1])
    shifted_labels = labels[:, 1:].reshape(-1)
    valid = shifted_labels != -100
    manual_loss = torch.nn.functional.cross_entropy(
        shifted_logits[valid], shifted_labels[valid]
    )
    torch.testing.assert_close(
        with_labels.loss, manual_loss, atol=2e-6, rtol=2e-6
    )
    batch_items = valid.sum() * 2
    scaled = model(input_ids=ids, labels=labels, num_items_in_batch=batch_items, use_cache=False)
    torch.testing.assert_close(scaled.loss, manual_loss / 2, atol=2e-6, rtol=2e-6)
    kept_labels = model(
        input_ids=ids,
        labels=labels,
        logits_to_keep=2,
        use_cache=False,
    )
    assert kept_labels.logits.shape == (2, 2, 48)
    torch.testing.assert_close(
        kept_labels.loss, with_labels.loss, atol=0.0, rtol=0.0
    )

    default = model(input_ids=ids)
    assert isinstance(default.cache, DynamicCache)
    assert default.past_key_values is default.cache
    tuple_out = model(input_ids=ids, return_dict=False)
    assert isinstance(tuple_out, tuple)
    assert torch.equal(tuple_out[0], default.logits)
    assert isinstance(tuple_out[1], DynamicCache)

    empty = DynamicCache(config=model.config)
    explicit = model(input_ids=ids, cache=empty, use_cache=True)
    assert explicit.cache is empty
    assert len(empty.layers) == model.config.num_hidden_layers
    assert torch.equal(explicit.logits, default.logits)
    alias = model(input_ids=ids, past_key_values=DynamicCache(config=model.config))
    assert isinstance(alias.cache, DynamicCache)
    assert torch.equal(alias.logits, default.logits)


@torch.inference_mode()
def test_generation_eos_forms_and_static_cache(tmp_path):
    model = _load(_write_checkpoint(tmp_path / "model", "hybrid"))
    ids = load_file(str(ROOT / "hybrid.inputs.safetensors"))["ids"]
    expected = load_file(str(ROOT / "hybrid.expected.safetensors"))
    prompt = ids[:, :5]
    prompt_mask = torch.ones_like(prompt)

    torch.manual_seed(549)
    single = model.generate(
        input_ids=prompt,
        attention_mask=prompt_mask,
        max_new_tokens=2,
        do_sample=False,
        use_cache=True,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(549)
    multiple = model.generate(
        input_ids=prompt,
        attention_mask=prompt_mask,
        max_new_tokens=2,
        do_sample=False,
        use_cache=True,
        eos_token_id=[2, 33],
        pad_token_id=0,
    )
    assert single.shape == multiple.shape == (2, 7)
    assert single.dtype == multiple.dtype == torch.int64

    torch.manual_seed(549)
    static = model.generate(
        input_ids=prompt,
        attention_mask=prompt_mask,
        max_new_tokens=4,
        do_sample=False,
        use_cache=True,
        cache_implementation="static",
        eos_token_id=2,
        pad_token_id=0,
    )
    assert torch.equal(static, expected["greedyFalse"])


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@torch.inference_mode()
def test_left_padded_generation_beyond_sliding_window(tmp_path, attn_implementation):
    model = _load(_write_checkpoint(tmp_path / "model", "hybrid"), attn_implementation=attn_implementation)
    prompt = load_file(str(ROOT / "hybrid.inputs.safetensors"))["ids"].clone()
    prompt[0, :2] = 0
    mask = torch.ones_like(prompt)
    mask[0, :2] = 0
    assert mask.sum(dim=-1).min() > model.config.sliding_window
    kwargs = {
        "input_ids": prompt,
        "attention_mask": mask,
        "min_new_tokens": 3,
        "max_new_tokens": 3,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    dense = model.generate(**kwargs, use_cache=False)
    for implementation in ("dynamic", "static"):
        cached = model.generate(**kwargs, use_cache=True, cache_implementation=implementation)
        assert torch.equal(cached.sequences, dense.sequences)
        assert len(cached.logits) == len(dense.logits) == 3
        torch.testing.assert_close(cached.logits, dense.logits, **LOGIT_TOL)


@pytest.mark.parametrize("attn_implementation", [None, "sdpa", "flex_attention"])
@torch.inference_mode()
def test_accelerated_attention_matches_frozen_logits(tmp_path, attn_implementation):
    payload = _payload("hybrid", attention_dropout=0.25)
    source = _write_checkpoint(tmp_path / "model", payload=payload)
    model = _load(source, attn_implementation=attn_implementation)
    assert model.config._attn_implementation == (attn_implementation or "sdpa")
    inputs = load_file(str(ROOT / "hybrid.inputs.safetensors"))
    expected = load_file(str(ROOT / "hybrid.expected.safetensors"))

    ids = inputs["ids"]
    torch.testing.assert_close(model(ids, use_cache=False).logits, expected["full"], **LOGIT_TOL)
    padded = model(
        input_ids=inputs["padded"],
        attention_mask=inputs["mask"],
        position_ids=inputs["positions"],
        use_cache=False,
    )
    valid = inputs["mask"].bool()
    torch.testing.assert_close(padded.logits[valid], expected["padded"][valid], **LOGIT_TOL)

    cache = DynamicCache(config=model.config)
    for start, end in ((0, 3), (3, 6), (6, 7)):
        step = model(ids[:, start:end], cache=cache, use_cache=True)
        torch.testing.assert_close(step.logits, expected[f"step{end}.logits"], **LOGIT_TOL)


# ---------------------------------------------------------------------------
# Module contracts


def test_gradient_checkpointing_enabled_and_trains(tmp_path):
    model = _load(_write_checkpoint(tmp_path / "model", "hybrid"))
    assert model.supports_gradient_checkpointing is True
    assert model.model.supports_gradient_checkpointing is True
    assert issubclass(Step3p5DecoderLayer, GradientCheckpointingLayer)
    assert all(
        isinstance(layer, GradientCheckpointingLayer)
        for layer in model.model.layers
    )
    model.train()
    model.gradient_checkpointing_enable()
    assert model.is_gradient_checkpointing
    assert all(layer.gradient_checkpointing for layer in model.model.layers)
    ids = load_file(str(ROOT / "hybrid.inputs.safetensors"))["ids"][:1, :3]
    output = model(input_ids=ids, use_cache=False)
    loss = output.logits.square().mean()
    loss.backward()
    grads = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)
    model.gradient_checkpointing_disable()
    assert not model.is_gradient_checkpointing


def test_padding_embedding_excludes_only_configured_row_from_gradients():
    model = Step3p5ForCausalLM(Step3p5Config(**_tiny(pad_token_id=3)))
    embedding = model.get_input_embeddings()
    embedding(torch.tensor([[0, 3]])).sum().backward()
    assert embedding.weight.grad[3].count_nonzero() == 0
    assert torch.equal(embedding.weight.grad[0], torch.ones_like(embedding.weight[0]))
    assert embedding.weight[3].count_nonzero() == 0


def test_disabled_components_and_initialization():
    config = Step3p5Config(
        **_TINY,
        use_qk_norm=False,
        use_head_wise_attn_gate=False,
        use_moe_router_bias=False,
        zero_centered=True,
    )
    model = Step3p5ForCausalLM(config)
    keys = set(model.state_dict())
    assert not any(".self_attn.gate." in key for key in keys)
    assert not any(".q_norm." in key or ".k_norm." in key for key in keys)
    assert not any("router_bias" in key for key in keys)
    assert "model.layers.1.mlp.router.weight" in keys
    assert "model.layers.1.mlp.experts.gate" in keys
    assert "model.layers.1.mlp.shared_experts.gate.weight" in keys
    for norm in (
        model.model.norm,
        model.model.layers[0].input_layernorm,
        model.model.layers[1].post_attention_layernorm,
    ):
        assert torch.equal(norm.weight, torch.zeros_like(norm.weight))

    config_bias = Step3p5Config(
        **_TINY, zero_centered=False, initializer_range=0.02
    )
    model_bias = Step3p5ForCausalLM(config_bias)
    assert torch.equal(
        model_bias.model.layers[1].mlp.router_bias, torch.zeros(4)
    )
    assert model_bias.model.layers[1].mlp.router_bias.requires_grad is False
    for norm in (
        model_bias.model.norm,
        model_bias.model.layers[0].input_layernorm,
        model_bias.model.layers[1].post_attention_layernorm,
    ):
        assert torch.equal(norm.weight, torch.ones_like(norm.weight))
    for key in (
        "model.token_embedding.weight",
        "lm_head.weight",
        "model.layers.0.self_attn.q.weight",
        "model.layers.1.mlp.experts.gate",
    ):
        tensor = model_bias.state_dict()[key]
        assert torch.isfinite(tensor).all(), key
        assert tensor.abs().sum() > 0, key
    assert not torch.equal(
        model_bias.lm_head.weight,
        model_bias.model.token_embedding.weight,
    )


def test_routing_ties_activation_bias_and_norm_flag():
    base = {**_TINY, "moe_router_scaling_factor": 3.0}
    logits = torch.zeros(3, 4)

    sigmoid = Step3p5MoE(
        Step3p5Config(
            **base,
            moe_router_activation="sigmoid",
            use_moe_router_bias=True,
        ),
        0,
    )
    index, weights = sigmoid._route(logits)
    assert index.tolist() == [[0, 1], [0, 1], [0, 1]]
    torch.testing.assert_close(
        weights, torch.full((3, 2), 1.5), atol=1e-6, rtol=0.0
    )
    sigmoid.router_bias.data.copy_(torch.tensor([0.0, 0.0, 0.0, 1.0]))
    index, weights = sigmoid._route(logits)
    assert index.tolist() == [[3, 0], [3, 0], [3, 0]]
    torch.testing.assert_close(
        weights, torch.full((3, 2), 1.5), atol=1e-6, rtol=0.0
    )

    softmax = Step3p5MoE(
        Step3p5Config(
            **base,
            moe_router_activation="softmax",
            use_moe_router_bias=False,
        ),
        0,
    )
    index, weights = softmax._route(logits)
    assert index.tolist() == [[0, 1], [0, 1], [0, 1]]
    torch.testing.assert_close(
        weights, torch.full((3, 2), 0.75), atol=1e-6, rtol=0.0
    )

    softmax_bias = Step3p5MoE(
        Step3p5Config(
            **base,
            moe_router_activation="softmax",
            use_moe_router_bias=True,
        ),
        0,
    )
    index, weights = softmax_bias._route(logits)
    assert index.tolist() == [[0, 1], [0, 1], [0, 1]]
    torch.testing.assert_close(
        weights, torch.full((3, 2), 1.5), atol=1e-5, rtol=0.0
    )

    random_logits = torch.tensor(
        [
            [0.1, -0.2, 0.3, -0.4],
            [1.0, 0.0, -1.0, 0.5],
            [-0.3, 0.2, 0.1, -0.1],
        ]
    )
    true_moe = Step3p5MoE(
        Step3p5Config(**{**base, "norm_expert_weight": True}), 0
    )
    false_moe = Step3p5MoE(
        Step3p5Config(**{**base, "norm_expert_weight": False}), 0
    )
    true_index, true_weights = true_moe._route(random_logits)
    false_index, false_weights = false_moe._route(random_logits)
    assert torch.equal(true_index, false_index)
    assert torch.equal(true_weights, false_weights)

    hidden = torch.randn(2, 8, dtype=torch.float16)
    for need_fp32_gate in (True, False):
        router = Step3p5Router(
            Step3p5Config(**_TINY, need_fp32_gate=need_fp32_gate)
        )
        router.half()
        output = router(hidden)
        assert output.dtype == torch.float32
        assert torch.isfinite(output).all()


@torch.inference_mode()
def test_fp32_router_preserves_near_ties_under_autocast():
    router = Step3p5Router(Step3p5Config(**_tiny(need_fp32_gate=True)))
    router.weight.zero_()
    router.weight[:2, 0] = 1
    router.weight[1, 1] = 1
    hidden = torch.zeros(1, 8)
    hidden[0, :2] = torch.tensor([1.0, 2**-10])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = router(hidden)
    torch.testing.assert_close(logits, torch.tensor([[1.0, 1.0 + 2**-10, 0.0, 0.0]]))
    assert logits.argmax().item() == 1


def test_rmsnorm_swiglu_and_expert_limits():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, dtype=torch.float16)
    normalized = x.float() * torch.rsqrt(
        x.float().square().mean(dim=-1, keepdim=True) + 1e-5
    )

    norm = Step3p5RMSNorm(8, eps=1e-5, zero_centered=True)
    norm.weight.data.zero_()
    output = norm(x)
    assert output.dtype == torch.float16
    torch.testing.assert_close(
        output, normalized.half(), atol=1e-4, rtol=1e-4
    )
    norm.weight.data.fill_(0.5)
    torch.testing.assert_close(
        norm(x), (normalized * 1.5).half(), atol=1e-4, rtol=1e-4
    )
    plain = Step3p5RMSNorm(8, eps=1e-5, zero_centered=False)
    plain.weight.data.fill_(1.0)
    torch.testing.assert_close(
        plain(x), normalized.half(), atol=1e-4, rtol=1e-4
    )
    plain.weight.data.zero_()
    assert torch.equal(plain(x), torch.zeros_like(x))

    torch.manual_seed(1)
    limited_config = Step3p5Config(
        **_tiny(
            num_hidden_layers=1,
            layer_types=["full_attention"],
            swiglu_limits_shared=2.0,
            moe_layers_enum="0",
        )
    )
    limited = Step3p5MLP(limited_config, 0, width=8)
    with torch.no_grad():
        for parameter in limited.parameters():
            parameter.normal_()
    hidden = torch.randn(2, 3, 8)
    gate = torch.nn.functional.linear(hidden, limited.gate.weight)
    up = torch.nn.functional.linear(hidden, limited.up.weight)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(gate).clamp(max=2.0) * up.clamp(-2.0, 2.0),
        limited.down.weight,
    )
    torch.testing.assert_close(limited(hidden), expected, atol=1e-6, rtol=1e-6)

    unlimited_config = Step3p5Config(
        **_tiny(
            num_hidden_layers=1,
            layer_types=["full_attention"],
            swiglu_limits_shared=0.0,
            moe_layers_enum="0",
        )
    )
    unlimited = Step3p5MLP(unlimited_config, 0, width=8)
    unlimited.load_state_dict(limited.state_dict())
    unbounded = torch.nn.functional.silu(gate) * up
    expected_unbounded = torch.nn.functional.linear(
        unbounded, unlimited.down.weight
    )
    torch.testing.assert_close(
        unlimited(hidden), expected_unbounded, atol=1e-6, rtol=1e-6
    )

    torch.manual_seed(2)
    experts = Step3p5Experts(
        Step3p5Config(**_TINY, swiglu_limits=2.0), 0
    )
    with torch.no_grad():
        experts.gate.normal_()
        experts.up.normal_()
        experts.down.normal_()
    hidden = torch.randn(3, 8)
    top_k_index = torch.tensor([[0, 1], [2, 3], [1, 0]])
    top_k_weights = torch.rand(3, 2)
    actual = experts(hidden, top_k_index, top_k_weights)
    expected = torch.zeros(3, 8)
    for token in range(3):
        for slot in range(2):
            expert = int(top_k_index[token, slot])
            gate = torch.nn.functional.linear(
                hidden[token], experts.gate[expert]
            )
            up = torch.nn.functional.linear(hidden[token], experts.up[expert])
            activated = (
                torch.nn.functional.silu(gate).clamp(max=2.0)
                * up.clamp(min=-2.0, max=2.0)
            )
            value = torch.nn.functional.linear(
                activated, experts.down[expert]
            )
            expected[token] += top_k_weights[token, slot] * value
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    zero = experts(hidden, top_k_index, torch.zeros_like(top_k_weights))
    assert torch.equal(zero, torch.zeros_like(zero))
    assert experts.is_transposed is False
    assert experts.has_gate is True
    assert experts.is_concatenated is True
    assert experts.has_bias is False


@torch.inference_mode()
def test_defuser_preserves_numerics_and_linear_names(tmp_path):
    model = _load(_write_checkpoint(tmp_path / "model", "hybrid"))
    ids = load_file(str(ROOT / "hybrid.inputs.safetensors"))["ids"]
    before = model(input_ids=ids, use_cache=False).logits
    assert defusing.convert_model(model, cleanup_original=False) is True
    for layer_index in (1, 2, 3):
        experts = model.model.layers[layer_index].mlp.experts
        assert isinstance(experts, Step3p5Experts)
        for expert in range(4):
            for name in ("gate", "up", "down"):
                linear = experts.get_submodule(f"{expert}.{name}")
                assert isinstance(linear, torch.nn.Linear)
    after = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(after, before, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_defused_experts_preserve_fractional_routing_weights(dtype):
    model = Step3p5ForCausalLM(Step3p5Config(**_tiny())).to(dtype=dtype)
    experts = model.model.layers[0].mlp.experts
    for weight in (experts.gate, experts.up, experts.down):
        weight.zero_()
    for expert_idx in (1, 3):
        experts.gate[expert_idx, 0, 0] = 1
        experts.up[expert_idx, 0, 0] = 2
    experts.down[1, 0, 0] = 1
    experts.down[3, 0, 0] = -1

    hidden = torch.ones(3, 8, dtype=dtype)
    indices = torch.tensor([[3, 1], [1, 3], [1, 3]])
    fraction = 2**-12
    weights = torch.tensor([[1.0, 1.0 + fraction], [1.0, 1.0 + fraction], [0.5, 0.25]])
    value = (torch.nn.functional.silu(torch.tensor(1.0, dtype=dtype)) * 2).float()
    expected = torch.zeros_like(hidden)
    expected[:, 0] = (value * torch.tensor([fraction, -fraction, 0.25])).to(dtype)
    assert (expected[:, 0] != 0).all()

    torch.testing.assert_close(experts(hidden, indices, weights), expected, atol=0, rtol=0)
    assert defusing.convert_model(model, cleanup_original=False) is True
    torch.testing.assert_close(experts(hidden, indices, weights), expected, atol=0, rtol=0)


@torch.inference_mode()
def test_packed_expert_workspace_scales_with_activations():
    hidden_size, expert_width, tokens, top_k = 64, 32, 48, 2
    model = Step3p5ForCausalLM(
        Step3p5Config(**_tiny(hidden_size=hidden_size, moe_intermediate_size=expert_width))
    )
    experts = model.model.layers[0].mlp.experts
    hidden = torch.ones(tokens, hidden_size)
    indices = torch.tensor([[3, 1]]).expand(tokens, top_k)
    weights = torch.tensor([[0.25, 0.75]]).expand_as(indices)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        output = experts(hidden, indices, weights)
    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    # A per-token copy of even one projection dwarfs all routed activations.
    route_weight_bytes = indices.numel() * hidden_size * expert_width * hidden.element_size()
    peak_allocation = max(event.self_cpu_memory_usage for event in profile.events())
    assert peak_allocation < route_weight_bytes


def test_router_bias_is_frozen_fp32_after_half_precision_load(tmp_path):
    model = _load(_write_checkpoint(tmp_path / "model", "hybrid"), dtype=torch.float16)
    weights = load_file(str(ROOT / "hybrid.weights.safetensors"))
    for layer_index in (1, 2, 3):
        bias = model.model.layers[layer_index].mlp.router_bias
        assert bias.dtype == torch.float32
        assert bias.requires_grad is False
        assert torch.equal(
            bias, weights[f"model.layers.{layer_index}.mlp.router_bias"]
        )
    assert model.lm_head.weight.dtype == torch.float16
    assert model.model.layers[1].mlp.router.weight.dtype == torch.float16
    assert model.model.layers[1].mlp.experts.gate.dtype == torch.float16


def test_module_plan_and_awq_policy():
    definition = MODEL_MAP["step3p5"]
    assert definition is Step3p5QModel
    assert definition.dynamic_expert_index == "experts"
    assert definition.layer_modules_strict is False
    assert definition.awq_fold_declarations(object(), None) == []

    config = Step3p5Config(**json.loads((ROOT / "hybrid.json").read_text()))
    quantize_config = SimpleNamespace(dynamic=None)
    simple = [
        name
        for block in definition.simple_layer_modules(config, quantize_config)
        for name in block
    ]
    assert not any(name.startswith("mlp.router") for name in simple)
    assert "mlp.experts.0.gate" in simple
    assert "mlp.experts.0.up" in simple
    assert "mlp.experts.0.down" in simple
    assert "mlp.shared_experts.gate" in simple
    assert "mlp.shared_experts.up" in simple
    assert "mlp.shared_experts.down" in simple

    full = [
        name
        for block in definition.full_layer_modules(config)
        for name in block
    ]
    assert "mlp.router:!" in full
    assert "mlp.router_bias:!" in full
    assert "self_attn.q_norm:!" in full
    assert "self_attn.k_norm:!" in full
    assert "self_attn.q" in full
    assert "mlp.experts.0.gate" in full
