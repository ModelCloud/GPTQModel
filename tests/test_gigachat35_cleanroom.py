# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel.models.ports.gigachat35 import (
    GigaChat35Config,
    GigaChat35ForCausalLM,
)
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf


FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures/cleanroom/gigachat35"


def _case_values(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def _tiny_values():
    return _case_values("direct")


def _fixture_weights(name):
    state = load_file(str(FIXTURES / f"{name}.weights.safetensors"))
    return {canonicalize_checkpoint_leaf(key): value for key, value in state.items()}


def _load_case(name):
    model = GigaChat35ForCausalLM(GigaChat35Config(**_case_values(name))).eval()
    result = model.load_state_dict(_fixture_weights(name), strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    return model


def _assert_close(actual, expected, *, atol, rtol):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, equal_nan=False)


def test_defaults_match_public_manifest():
    defaults = json.loads((FIXTURES / "defaults.json").read_text())
    config = GigaChat35Config()
    derived = {
        "qk_head_dim",
        "head_dim",
        "layer_types",
        "full_attention_layers",
        "rope_parameters",
    }
    for field, expected in defaults.items():
        if field in derived:
            continue
        assert getattr(config, field) == expected, field

    assert config.qk_head_dim == 192
    assert config.head_dim == 64
    assert config.full_attention_layers == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    assert config.layer_types == [
        "full_attention" if index in config.full_attention_layers else "linear_attention"
        for index in range(40)
    ]
    assert config.rope_parameters == {
        "rope_type": "yarn",
        "rope_theta": 100000.0,
        "factor": 8.0,
        "original_max_position_embeddings": 32768,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "partial_rotary_factor": 1.0,
    }
    assert "rope_scaling" not in config.to_dict()


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("num_hidden_layers", 0, "num_hidden_layers"),
        ("num_attention_heads", 0, "num_attention_heads"),
        ("num_nextn_predict_layers", -1, "num_nextn_predict_layers"),
        ("first_k_dense_replace", -1, "first_k_dense_replace"),
        ("first_k_dense_replace", 5, "first_k_dense_replace"),
        ("layernorm_type", "middle", "layernorm_type"),
        ("norm_type", "UnknownNorm", "norm_type"),
        ("linear_gating_type", "unknown", "linear_gating_type"),
        ("linear_attention_type", "UnknownDelta", "linear_attention_type"),
        ("hidden_act", "gelu", "hidden_act"),
        ("linear_num_key_heads", 0, "linear_num_key_heads"),
        ("linear_num_value_heads", 3, "linear_num_value_heads"),
        ("linear_key_head_dim", 0, "linear_key_head_dim"),
        ("linear_value_head_dim", 0, "linear_value_head_dim"),
        ("linear_conv_kernel_dim", 0, "linear_conv_kernel_dim"),
        ("partial_rotary_factor", -0.1, "partial_rotary_factor"),
        ("partial_rotary_factor", 1.5, "partial_rotary_factor"),
        ("qk_rope_head_dim", 0, "qk_rope_head_dim"),
        ("qk_rope_head_dim", 3, "qk_rope_head_dim"),
        ("qk_nope_head_dim", -1, "qk_nope_head_dim"),
        ("v_head_dim", 0, "v_head_dim"),
        ("qk_head_dim", 17, "qk_head_dim"),
        ("num_key_value_heads", 2, "num_key_value_heads"),
        ("kv_lora_rank", None, "kv_lora_rank"),
        ("kv_lora_rank", 0, "kv_lora_rank"),
        ("q_lora_rank", 0, "q_lora_rank"),
        ("n_group", 3, "n_group"),
        ("n_group", 2, "n_group"),
        ("topk_group", 0, "topk_group"),
        ("topk_group", 3, "topk_group"),
        ("num_experts_per_tok", 3, "num_experts_per_tok"),
        ("full_attention_layers", [4], "full_attention_layers"),
        ("full_attention_layers", [1, 1, 3], "full_attention_layers"),
        (
            "layer_types",
            ["linear_attention"] * 4,
            "layer_types",
        ),
    ],
)
def test_config_validation(field, value, message):
    values = _tiny_values()
    if field == "n_group" and value == 2:
        values["n_routed_experts"] = 2
        values["num_experts_per_tok"] = 1
        values["topk_group"] = 1
    values[field] = value
    with pytest.raises(ValueError, match=message):
        GigaChat35Config(**values)


def test_config_derived_modes_and_explicit_layer_types():
    values = _tiny_values()
    explicit = dict(values)
    explicit["layer_types"] = [
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
    ]
    config = GigaChat35Config(**explicit)
    assert config.layer_types == explicit["layer_types"]

    full_only = dict(values)
    full_only["linear_attention_type"] = None
    full_only["linear_value_head_dim"] = 0
    config = GigaChat35Config(**full_only)
    assert config.full_attention_layers == [0, 1, 2, 3]
    assert config.layer_types == ["full_attention"] * 4

    linear_only = dict(values)
    linear_only["full_attention_layers"] = []
    linear_only["v_head_dim"] = 0
    config = GigaChat35Config(**linear_only)
    assert config.full_attention_layers == []
    assert config.layer_types == ["linear_attention"] * 4


@pytest.mark.parametrize(
    "rope_width,factor,pairs",
    [
        (3, 0.5, 1),
        (44, 0.75, 17),
    ],
)
def test_partial_rotary_rounds_to_complete_pairs(rope_width, factor, pairs):
    values = _tiny_values()
    values.update(
        qk_rope_head_dim=rope_width,
        partial_rotary_factor=factor,
        qk_nope_head_dim=8,
        v_head_dim=8,
    )
    config = GigaChat35Config(**values)
    model = GigaChat35ForCausalLM(config).eval()
    assert model.model.rotary_emb.inv_freq.numel() == pairs
    with torch.inference_mode():
        assert torch.isfinite(model(torch.tensor([[1, 5, 7]]), use_cache=False).logits).all()


@pytest.mark.parametrize("factor", [0.0, 0.5])
def test_saved_rope_parameters_override_top_level_default(factor):
    values = _tiny_values()
    values.update(qk_rope_head_dim=8, partial_rotary_factor=1.0)
    values["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": 100.0,
        "partial_rotary_factor": factor,
    }
    saved = GigaChat35Config(**values).to_dict()
    config = GigaChat35Config.from_dict(saved)
    model = GigaChat35ForCausalLM(config).eval()
    expected = torch.tensor([] if factor == 0.0 else [1.0, 0.1])
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, expected)
    with torch.inference_mode():
        assert torch.isfinite(model(torch.tensor([[1, 5, 7]]), use_cache=False).logits).all()


@pytest.mark.parametrize("case", ["direct", "hybrid"])
def test_frozen_fixture_replay(case):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = _load_case(case)
    expected = load_file(str(FIXTURES / f"{case}.expected.safetensors"))
    inputs = load_file(str(FIXTURES / "inputs.safetensors"))
    ids, mask, positions = inputs["ids"], inputs["mask"], inputs["positions"]

    with torch.inference_mode():
        outputs = model(
            ids,
            attention_mask=mask,
            position_ids=positions,
            labels=ids,
            output_hidden_states=True,
            use_cache=True,
        )
        _assert_close(outputs.logits, expected["logits"], atol=2e-6, rtol=2e-5)
        _assert_close(outputs.hidden_states[-1], expected["hidden"], atol=2e-5, rtol=2e-5)
        _assert_close(outputs.loss, expected["loss"], atol=2e-6, rtol=2e-6)

        cache = None
        previous = 0
        for end in (1, 5, 6):
            chunk = model(
                ids[:, previous:end],
                attention_mask=mask[:, :end],
                position_ids=positions[:, previous:end],
                use_cache=True,
                cache=cache,
            )
            cache = chunk.cache
            assert cache.get_seq_length() == end
            _assert_close(chunk.logits, expected[f"chunk{end}"], atol=2e-6, rtol=2e-5)

            for layer_idx in (0, 2):
                layer = cache.layers[layer_idx]
                _assert_close(
                    layer.conv_states[0],
                    expected[f"step{end}.{layer_idx}.conv"],
                    atol=2e-6,
                    rtol=1e-5,
                )
                _assert_close(
                    layer.recurrent_states[0],
                    expected[f"step{end}.{layer_idx}.recurrent"],
                    atol=5e-6,
                    rtol=3e-5,
                )
                cumulative = layer.cumulative_length_linear
                assert cumulative.dtype == torch.int64
                assert torch.equal(
                    cumulative, expected[f"step{end}.{layer_idx}.cumulative_length_linear"]
                )
            for layer_idx in (1, 3):
                layer = cache.layers[layer_idx]
                _assert_close(
                    layer.keys,
                    expected[f"step{end}.{layer_idx}.keys"],
                    atol=3e-6,
                    rtol=2e-5,
                )
                _assert_close(
                    layer.values,
                    expected[f"step{end}.{layer_idx}.values"],
                    atol=3e-6,
                    rtol=2e-5,
                )
            previous = end

        prompt = ids[:, :4]
        prompt_mask = mask[:, :4]
        generated = model.generate(
            prompt, attention_mask=prompt_mask, max_new_tokens=4, do_sample=False
        )
        assert torch.equal(generated, expected["generationTrue"])
        uncached = model.generate(
            prompt,
            attention_mask=prompt_mask,
            max_new_tokens=4,
            do_sample=False,
            use_cache=False,
        )
        assert torch.equal(uncached, expected["generationFalse"])

        torch.manual_seed(900 if case == "direct" else 901)
        sampled = model.generate(
            prompt,
            attention_mask=prompt_mask,
            max_new_tokens=4,
            do_sample=True,
            top_k=5,
        )
        assert torch.equal(sampled, expected["sample"])


def test_router_ties_are_positional_and_zero_can_outrank_negative_scores():
    model = GigaChat35ForCausalLM(GigaChat35Config(**_tiny_values())).eval()
    router = model.model.layers[1].mlp.router
    states = torch.randn(2, 3, 32)

    with torch.no_grad():
        router.weight.zero_()
        router.e_score_correction_bias.zero_()
        indices, weights = router(states)
        assert torch.equal(
            indices,
            torch.tensor([[0, 1]]).expand_as(indices),
        )
        _assert_close(
            weights,
            torch.full_like(weights, 1.25),
            atol=0,
            rtol=0,
        )

        router.e_score_correction_bias.copy_(
            torch.tensor([-1.0, -0.9, -1.5, -1.5])
        )
        indices, weights = router(states)
        assert torch.equal(
            indices,
            torch.tensor([[2, 3]]).expand_as(indices),
        )
        _assert_close(
            weights,
            torch.full_like(weights, 1.25),
            atol=0,
            rtol=0,
        )


def test_legacy_rope_scaling_is_copied_not_mutated():
    values = _tiny_values()
    original = dict(values["rope_scaling"])
    config = GigaChat35Config(**values)
    assert values["rope_scaling"] == original
    assert "type" not in config.rope_parameters
    assert config.rope_parameters["rope_type"] == "yarn"
    assert "rope_scaling" not in config.to_dict()


def test_forward_input_contract_and_logits_to_keep():
    torch.set_num_threads(1)
    model = _load_case("direct")
    ids = torch.tensor([[1, 5, 7, 9]])
    with torch.inference_mode():
        full = model(ids, use_cache=False).logits
        embeds = model.get_input_embeddings()(ids)
        from_embeds = model(inputs_embeds=embeds, use_cache=False).logits
        _assert_close(from_embeds, full, atol=0, rtol=0)

        all_positions = model(ids, use_cache=False, logits_to_keep=0).logits
        _assert_close(all_positions, full, atol=0, rtol=0)
        suffix = model(ids, use_cache=False, logits_to_keep=2).logits
        _assert_close(suffix, full[:, -2:], atol=2e-6, rtol=2e-5)
        selected = torch.tensor([0, 2])
        picked = model(ids, use_cache=False, logits_to_keep=selected).logits
        _assert_close(picked, full[:, selected], atol=2e-6, rtol=2e-5)

        with pytest.raises(ValueError):
            model(use_cache=False)
        with pytest.raises(ValueError):
            model(input_ids=ids, inputs_embeds=embeds, use_cache=False)


@pytest.mark.parametrize("mask_format", ["additive", "boolean", "extra_key_columns"])
def test_layer_type_mask_mapping_and_attention_outputs(mask_format):
    torch.set_num_threads(1)
    values = _case_values("direct")
    values["attn_implementation"] = "eager"
    model = GigaChat35ForCausalLM(GigaChat35Config(**values)).eval()
    model.load_state_dict(_fixture_weights("direct"), strict=True)

    ids = torch.tensor([[1, 5, 7, 8], [9, 10, 11, 12]])
    padding = torch.ones_like(ids)
    padding[0, 0] = 0
    length = ids.shape[1]
    allowed = torch.tril(torch.ones(length, length, dtype=torch.bool))
    allowed = allowed.unsqueeze(0) & padding[:, None, :].bool()
    causal = torch.where(
        allowed[:, None, :, :],
        torch.zeros(2, 1, length, length),
        torch.full((2, 1, length, length), float("-inf")),
    )
    if mask_format == "boolean":
        causal = allowed[:, None, :, :]
    elif mask_format == "extra_key_columns":
        causal = torch.nn.functional.pad(causal, (0, 2), value=float("-inf"))
    with torch.inference_mode():
        base = model(ids, attention_mask=padding, use_cache=False).logits
        mapped = model(
            ids,
            attention_mask={
                "linear_attention": padding,
                "full_attention": causal,
            },
            use_cache=False,
            output_attentions=True,
        )
        _assert_close(mapped.logits, base, atol=1e-5, rtol=1e-4)
        assert len(mapped.attentions) == 2
        for weights in mapped.attentions:
            assert weights.shape == (2, 4, length, length)
            assert torch.count_nonzero(weights.masked_select(~allowed[:, None])) == 0


@pytest.mark.parametrize(
    "options",
    [
        {
            "gated_attention": False,
            "use_mla_scaling_factor": False,
            "rope_interleave": False,
            "norm_type": "GatedNorm",
            "linear_gating_type": "gated_rmsnorm",
            "layernorm_type": "post",
        },
        {
            "norm_type": "ZeroCenteredRMSNorm",
            "linear_gating_type": "gated_rmsnorm_sigmoid",
            "layernorm_type": "pre",
            "q_lora_rank": None,
        },
        {
            "linear_attention_type": None,
            "linear_value_head_dim": 0,
            "v_head_dim": 8,
            "q_lora_rank": 16,
        },
        {
            "full_attention_layers": [],
            "v_head_dim": 0,
            "linear_gating_type": "gated_rmsnorm_sigmoid",
        },
        {
            "first_k_dense_replace": 4,
            "swiglu_limit": 0.0,
            "norm_topk_prob": False,
        },
    ],
)
def test_alternate_configuration_modes_forward(options):
    values = _tiny_values()
    values.update(options)
    model = GigaChat35ForCausalLM(GigaChat35Config(**values)).eval()
    with torch.inference_mode():
        logits = model(torch.tensor([[1, 5, 7]]), use_cache=False).logits
    assert torch.isfinite(logits).all()


def test_post_norm_loads_previous_checkpoint_without_applying_pre_norms():
    values = _tiny_values()
    values.update(layernorm_type="post", norm_type="GatedNorm")
    model = GigaChat35ForCausalLM(GigaChat35Config(**values)).eval()
    ids = torch.tensor([[1, 5, 7]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        state = model.state_dict()
        # Previous post-only exports included two plain RMSNorm weights per layer.
        for index in range(values["num_hidden_layers"]):
            for name in ("input_layernorm", "post_attn_layernorm"):
                key = f"model.layers.{index}.{name}.weight"
                state[key] = torch.full((values["hidden_size"],), 7.0)
        model.load_state_dict(state, strict=True)
        actual = model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
