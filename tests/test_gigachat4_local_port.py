# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import copy
import json
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.gigachat4 import GigaChat4QModel
from gptqmodel.models.ports.gigachat4 import (
    GigaChat4Config,
    GigaChat4DynamicCache,
    GigaChat4ForCausalLM,
    GigaChat4MTPLayer,
)
from gptqmodel.models.ports.runtime import TokenizersBackend


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cleanroom" / "gigachat4"


def tiny_values(**kwargs):
    values = {
        "model_type": "gigachat4",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "n_routed_experts": 2,
        "n_shared_experts": 1,
        "num_experts_per_tok": 1,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "full_attention_layers": [1],
        "index_n_heads": 2,
        "index_head_dim": 8,
        "index_topk": 4,
        "max_position_embeddings": 128,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "swiglu_limit": 10.0,
    }
    values.update(kwargs)
    return values


def tiny_model(**kwargs):
    torch.manual_seed(271)
    return GigaChat4ForCausalLM(GigaChat4Config(**tiny_values(**kwargs))).eval()


@contextlib.contextmanager
def deterministic_cpu():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def write_tokenizer(path):
    tokenizer = Tokenizer(
        WordLevel(
            {
                "<pad>": 0,
                "<s>": 1,
                "</s>": 2,
                "<unk>": 3,
                **{f"w{i}": i for i in range(4, 64)},
            },
            unk_token="<unk>",
        )
    )
    TokenizersBackend(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    ).save(dst=path)


def disable_checkpoint_offload(source, target):
    shutil.copytree(source, target)
    quantize_config = target / "quantize_config.json"
    if quantize_config.is_file():
        payload = json.loads(quantize_config.read_text())
        payload["offload_to_disk"] = False
        quantize_config.write_text(json.dumps(payload))
    config_path = target / "config.json"
    if config_path.is_file():
        payload = json.loads(config_path.read_text())
        quantization_config = payload.get("quantization_config")
        if isinstance(quantization_config, dict):
            quantization_config["offload_to_disk"] = False
            config_path.write_text(json.dumps(payload))


def _fixture_config(layout, **overrides):
    raw = json.loads((FIXTURES / layout / "config.json").read_text())
    raw.update(overrides)
    config = GigaChat4Config.from_dict(raw)
    config._attn_implementation = "eager"
    return config


def _fixture_weights(layout):
    from safetensors.torch import load_file

    loaded = load_file(FIXTURES / layout / "weights.safetensors")
    return {
        GigaChat4QModel.checkpoint_key_for_load(key): value
        for key, value in loaded.items()
    }


def _fixture_model(layout, **overrides):
    config = _fixture_config(layout, **overrides)
    model = GigaChat4ForCausalLM(config)
    model.load_state_dict(_fixture_weights(layout), strict=True)
    return model.eval()


def _assert_tensor(name, actual, expected, atol, rtol):
    assert actual.shape == expected.shape, f"{name}: {actual.shape} != {expected.shape}"
    assert torch.isfinite(actual).all(), f"{name}: non-finite actual"
    assert torch.isfinite(expected).all(), f"{name}: non-finite expected"
    assert torch.allclose(actual, expected, atol=atol, rtol=rtol), (
        f"{name}: max abs diff {(actual - expected).abs().max().item()}"
    )


def expected_quantized_modules(config):
    modules = set()
    for index, layer_type in enumerate(config.layer_types):
        prefix = f"model.layers.{index}"
        if layer_type == "full_attention":
            names = ["q"] if config.q_lora_rank is None else ["q_a_proj", "q_b_proj"]
            names += ["kv_a_proj_with_mqa", "kv_b_proj", "out"]
        else:
            names = ["in_proj_qkvz", "out"]
        modules.update(f"{prefix}.self_attn.{name}" for name in names)
        if index >= config.first_k_dense_replace:
            for expert in range(config.n_routed_experts):
                modules.update(
                    f"{prefix}.mlp.experts.{expert}.{name}"
                    for name in ("gate", "up", "down")
                )
            modules.update(
                f"{prefix}.mlp.shared_experts.{name}"
                for name in ("gate", "up", "down")
            )
        else:
            modules.update(
                f"{prefix}.mlp.{name}" for name in ("gate", "up", "down")
            )
    return modules


@pytest.mark.parametrize("layout", ["hybrid", "dense"])
def test_frozen_fixture_replay(layout):
    from safetensors.torch import load_file

    with deterministic_cpu(), torch.inference_mode():
        config = _fixture_config(layout)
        model = _fixture_model(layout)
        inputs = load_file(FIXTURES / layout / "inputs.safetensors")
        expected = load_file(FIXTURES / layout / "expected.safetensors")
        ids = inputs["ids"]
        mask = inputs["mask"]
        padded = inputs["padded"]
        positions = inputs["positions"]

        output = model(ids, use_cache=False, output_hidden_states=True)
        _assert_tensor("hidden", output.hidden_states[-1], expected["hidden"], 2e-5, 2e-5)
        _assert_tensor("full", output.logits, expected["full"], 2e-5, 2e-5)
        embeddings = model.model.token_embedding(ids)
        embedded_output = model(inputs_embeds=embeddings, use_cache=False)
        _assert_tensor("embeds", embedded_output.logits, expected["embeds"], 2e-5, 2e-5)
        loss = model(ids, labels=ids, use_cache=False).loss
        _assert_tensor("loss", loss, expected["loss"], 5e-6, 5e-6)
        offset = model(ids, position_ids=positions, logits_to_keep=2, use_cache=False).logits
        _assert_tensor("offset", offset, expected["offset"], 2e-5, 2e-5)
        padded_logits = model(padded, attention_mask=mask, use_cache=False).logits
        _assert_tensor(
            "padded",
            padded_logits[mask.bool()],
            expected["padded"],
            2e-5,
            2e-5,
        )

        cache = GigaChat4DynamicCache(config=config)
        for start, end in ((0, 4), (4, 5), (5, 7)):
            cumulative_mask = torch.ones((ids.shape[0], end), dtype=torch.long)
            cached = model(
                ids[:, start:end],
                attention_mask=cumulative_mask,
                cache=cache,
                use_cache=True,
            )
            _assert_tensor(f"logits{end}", cached.logits, expected[f"logits{end}"], 2e-5, 2e-5)
            assert cache.get_seq_length() == end
            linear = cache.layers[0]
            full = cache.layers[1]
            _assert_tensor(
                f"conv_states0_{end}",
                linear.conv_states[0],
                expected[f"conv_states0_{end}"],
                1e-5,
                1e-5,
            )
            _assert_tensor(
                f"recurrent_states0_{end}",
                linear.recurrent_states[0],
                expected[f"recurrent_states0_{end}"],
                2e-5,
                2e-5,
            )
            _assert_tensor(
                f"key_cache1_{end}",
                full.keys,
                expected[f"key_cache1_{end}"],
                1e-5,
                1e-5,
            )
            _assert_tensor(
                f"value_cache1_{end}",
                full.values,
                expected[f"value_cache1_{end}"],
                1e-5,
                1e-5,
            )
            if layout == "hybrid":
                _assert_tensor(
                    f"index_key_cache1_{end}",
                    full.index_keys,
                    expected[f"index_key_cache1_{end}"],
                    1e-5,
                    1e-5,
                )

        prompt = ids[:, :4]
        prompt_mask = torch.ones((ids.shape[0], 4), dtype=torch.long)
        for name, use_cache, do_sample in (
            ("gen00", False, False),
            ("gen01", False, True),
            ("gen10", True, False),
            ("gen11", True, True),
        ):
            torch.manual_seed(992)
            kwargs = {
                "max_new_tokens": 4,
                "num_beams": 1,
                "use_cache": use_cache,
                "do_sample": do_sample,
                "pad_token_id": config.pad_token_id,
                "eos_token_id": config.eos_token_id,
            }
            if do_sample:
                kwargs.update(temperature=0.7, top_k=5)
            generated = model.generate(prompt, attention_mask=prompt_mask, **kwargs)
            assert torch.equal(generated, expected[name]), name


@pytest.mark.parametrize("layout", ["hybrid", "dense"])
def test_fully_masked_rows_have_finite_zero_attention_contribution(layout):
    with deterministic_cpu(), torch.inference_mode():
        model = _fixture_model(layout)
        ids = torch.tensor([[1, 5, 7, 9], [2, 6, 8, 10]])
        mask = torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]])
        captured = []

        def record(module, args, output):
            del module, args
            captured.append(output[0] if isinstance(output, tuple) else output)

        hooks = [
            layer.self_attn.register_forward_hook(record)
            for layer in model.model.layers
        ]
        try:
            output = model(ids, attention_mask=mask, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        assert torch.isfinite(output.logits).all()
        assert captured
        for tensor in captured:
            assert torch.count_nonzero(tensor[1]) == 0

        half_model = _fixture_model(layout).to(torch.float16)
        half_output = half_model(ids, attention_mask=mask, use_cache=False)
        assert torch.isfinite(half_output.logits).all()


@pytest.mark.parametrize("layout", ["hybrid", "dense"])
def test_sdpa_fully_masked_rows_have_finite_zero_attention_contribution(layout):
    with deterministic_cpu(), torch.inference_mode():
        config = _fixture_config(layout)
        config._attn_implementation = "sdpa"
        model = GigaChat4ForCausalLM(config)
        model.load_state_dict(_fixture_weights(layout), strict=True)
        model.eval()
        ids = torch.tensor([[1, 5, 7, 9], [2, 6, 8, 10]])
        mask = torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]])
        captured = []

        def record(module, args, output):
            del module, args
            captured.append(output[0] if isinstance(output, tuple) else output)

        hooks = [
            layer.self_attn.register_forward_hook(record)
            for layer in model.model.layers
        ]
        try:
            output = model(ids, attention_mask=mask, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        assert torch.isfinite(output.logits).all()
        assert captured
        for tensor in captured:
            assert torch.count_nonzero(tensor[1]) == 0


def test_block_fp8_layout_oracle():
    from safetensors.torch import load_file

    inputs = load_file(FIXTURES / "block.safetensors")
    expected = load_file(FIXTURES / "block_expected.safetensors")["output"]
    weight = inputs["model.layers.3.self_attn.kv_a_proj_with_mqa.weight"]
    scale = inputs["model.layers.3.self_attn.kv_a_proj_with_mqa.weight_scale_inv"]
    rows, cols = weight.shape
    assert scale.shape == ((rows + 127) // 128, (cols + 127) // 128)
    expanded = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    decoded = weight.to(torch.float32) * expanded[:rows, :cols]
    output = inputs["input"] @ decoded.T
    assert torch.equal(output, expected)


@pytest.mark.parametrize("layout", ["hybrid", "dense"])
def test_sdpa_matches_frozen_fixture(layout):
    from safetensors.torch import load_file

    with deterministic_cpu(), torch.inference_mode():
        config = _fixture_config(layout)
        config._attn_implementation = "sdpa"
        model = GigaChat4ForCausalLM(config)
        model.load_state_dict(_fixture_weights(layout), strict=True)
        model.eval()
        inputs = load_file(FIXTURES / layout / "inputs.safetensors")
        expected = load_file(FIXTURES / layout / "expected.safetensors")
        full = model(inputs["ids"], use_cache=False).logits
        _assert_tensor("sdpa_full", full, expected["full"], 2e-5, 2e-5)
        padded = model(
            inputs["padded"],
            attention_mask=inputs["mask"],
            use_cache=False,
        ).logits
        _assert_tensor(
            "sdpa_padded",
            padded[inputs["mask"].bool()],
            expected["padded"],
            2e-5,
            2e-5,
        )


def test_dsa_rejects_incompatible_backend():
    with deterministic_cpu(), torch.inference_mode():
        model = _fixture_model("hybrid")
        model.config._attn_implementation = "flex_attention"
        with pytest.raises(ValueError, match="eager or sdpa"):
            model(torch.tensor([[1, 5, 7]]), use_cache=False)

        config = _fixture_config("hybrid")
        config._attn_implementation = "flash_attention_2"
        with pytest.raises(ValueError, match="Flash Attention"):
            GigaChat4ForCausalLM(config)


def test_config_defaults_release_and_validation():
    defaults = GigaChat4Config()
    assert defaults.model_type == "gigachat4"
    assert (defaults.vocab_size, defaults.hidden_size, defaults.num_hidden_layers) == (
        128256,
        7168,
        64,
    )
    assert (
        defaults.intermediate_size,
        defaults.moe_intermediate_size,
        defaults.first_k_dense_replace,
    ) == (18432, 2048, 3)
    assert (
        defaults.n_routed_experts,
        defaults.n_shared_experts,
        defaults.num_experts_per_tok,
    ) == (256, 1, 8)
    assert defaults.full_attention_layers == []
    assert defaults.layer_types == ["linear_attention"] * 64
    assert defaults.attention_type == "LlamaLatentAttention"
    assert defaults.dense_attention_layers == []
    assert defaults.indexer_rotate_activation_enabled is None
    assert defaults.initializer_range == 0.02
    assert defaults.final_logit_softcapping is None
    assert defaults.swiglu_limit == 0
    assert defaults.architectures == ["GigaChat4ForCausalLM"]

    release = GigaChat4Config(
        hidden_size=2560,
        num_hidden_layers=32,
        intermediate_size=8192,
        moe_intermediate_size=768,
        first_k_dense_replace=1,
        n_routed_experts=192,
        num_attention_heads=32,
        num_key_value_heads=32,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        full_attention_layers=[3 + 4 * j for j in range(8)],
        index_n_heads=64,
        index_head_dim=128,
        index_topk=2048,
        swiglu_limit=10,
        final_logit_softcapping=30,
        initializer_range=0.006,
        num_nextn_predict_layers=1,
    )
    assert release.layer_types.count("full_attention") == 8
    assert release.attention_type == "LlamaLatentSparseAttention"
    assert release.is_dsa_attn_layer(3)
    assert not release.is_dsa_attn_layer(4)

    values = tiny_values(
        rope_scaling={
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        }
    )
    copied = copy.deepcopy(values)
    config = GigaChat4Config(**copied)
    assert copied == values
    assert "rope_scaling" not in config.to_dict()
    assert config.rope_parameters["rope_type"] == "yarn"
    exported = config.to_dict()
    exported["rope_scaling"] = {**values["rope_scaling"], "factor": 8.0}
    assert GigaChat4Config.from_dict(exported).rope_parameters == config.rope_parameters

    dense_exception = GigaChat4Config(
        **tiny_values(
            full_attention_layers=[0, 1],
            dense_attention_layers=[1],
            qk_rope_head_dim=8,
            partial_rotary_factor=0.5,
            index_head_dim=4,
        )
    )
    assert not dense_exception.is_dsa_attn_layer(1)
    assert dense_exception.attention_type == "LlamaLatentSparseAttention"
    assert GigaChat4Config(**tiny_values(qk_nope_head_dim=0)).qk_head_dim == 8

    preserved = GigaChat4Config.from_dict(
        {"model_type": "gigachat4", "architectures": ["CustomGigaChat4"]}
    )
    assert preserved.model_type == "gigachat4"
    assert preserved.architectures == ["CustomGigaChat4"]


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"layernorm_type": "middle"}, "layernorm_type"),
        ({"norm_type": "Unknown"}, "norm_type"),
        ({"indexer_norm_type": "Unknown"}, "indexer_norm_type"),
        ({"linear_gating_type": "unknown"}, "linear_gating_type"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"linear_attention_type": "Other"}, "linear_attention_type"),
        ({"linear_use_short_conv": False}, "linear_use_short_conv"),
        ({"nextn_is_sparse": True}, "draft"),
        ({"nextn_is_linear": True}, "draft"),
        ({"num_hidden_layers": 0}, "num_hidden_layers"),
        ({"hidden_size": 0}, "hidden_size"),
        ({"vocab_size": 0}, "vocab_size"),
        ({"first_k_dense_replace": -1}, "first_k_dense_replace"),
        ({"first_k_dense_replace": 3}, "first_k_dense_replace"),
        ({"rms_norm_eps": 0.0}, "rms_norm_eps"),
        ({"indexer_norm_eps": 0.0}, "indexer_norm_eps"),
        ({"linear_attn_o_norm_eps": -1.0}, "linear_attn_o_norm_eps"),
        ({"full_attention_layers": [1, 1]}, "duplicate"),
        ({"full_attention_layers": [2]}, "out-of-range"),
        ({"full_attention_layers": [True]}, "integers"),
        ({"dense_attention_layers": [0]}, "subset"),
        ({"layer_types": ["linear_attention", "linear_attention"]}, "layer_types"),
        ({"num_key_value_heads": 2}, "num_key_value_heads"),
        ({"qk_rope_head_dim": 0}, "qk_rope_head_dim"),
        ({"qk_rope_head_dim": 3}, "Rotary widths"),
        ({"partial_rotary_factor": 1.5}, "partial_rotary_factor"),
        ({"qk_nope_head_dim": -1}, "qk_nope_head_dim"),
        ({"qk_nope_head_dim": True}, "qk_nope_head_dim"),
        ({"v_head_dim": 0}, "v_head_dim"),
        ({"kv_lora_rank": None}, "kv_lora_rank"),
        ({"q_lora_rank": 0}, "q_lora_rank"),
        ({"num_krope_heads": 2}, "num_krope_heads"),
        ({"qk_head_dim": 99}, "qk_head_dim"),
        ({"head_dim": 99}, "head_dim"),
        ({"linear_num_value_heads": 3}, "linear_num_value_heads"),
        ({"linear_key_head_dim": 0}, "linear_key_head_dim"),
        ({"linear_value_head_dim": 0}, "linear_value_head_dim"),
        ({"linear_conv_kernel_dim": 0}, "linear_conv_kernel_dim"),
        ({"index_n_heads": 0}, "index_n_heads"),
        ({"index_head_dim": 0}, "index_head_dim"),
        ({"index_topk": 0}, "index_topk"),
        ({"index_head_dim": 4}, "index_head_dim"),
        ({"swiglu_limit": -1.0}, "swiglu_limit"),
        ({"final_logit_softcapping": 0.0}, "final_logit_softcapping"),
        ({"n_group": 0}, "n_group"),
        ({"n_group": 3}, "n_group"),
        ({"n_routed_experts": 4, "n_group": 4}, "Each expert group"),
        ({"topk_group": 0}, "topk_group"),
        ({"topk_group": 2}, "topk_group"),
        ({"num_experts_per_tok": 0}, "num_experts_per_tok"),
        ({"num_experts_per_tok": 5}, "num_experts_per_tok"),
        ({"n_shared_experts": 0}, "n_shared_experts"),
        ({"moe_intermediate_size": 0}, "moe_intermediate_size"),
        ({"intermediate_size": 0}, "intermediate_size"),
        (
            {
                "full_attention_layers": [1],
                "dense_attention_layers": [1],
                "index_n_heads": None,
                "index_head_dim": None,
                "index_topk": None,
            },
            "index_n_heads",
        ),
    ],
)
def test_invalid_configuration_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        GigaChat4Config(**tiny_values(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"linear_attention_type": None, "linear_value_head_dim": 0},
        {"full_attention_layers": [], "v_head_dim": 0},
        {"qk_nope_head_dim": 0, "partial_rotary_factor": 0.5},
        {"qk_rope_head_dim": 5, "partial_rotary_factor": 0.8},
        {"swiglu_limit": 0},
        {
            "full_attention_layers": [0, 1],
            "dense_attention_layers": [1],
            "index_n_heads": 2,
            "index_head_dim": 4,
            "index_topk": 4,
            "partial_rotary_factor": 0.5,
        },
    ],
)
def test_valid_edge_configurations(overrides):
    config = GigaChat4Config(**tiny_values(**overrides))
    assert config.layer_types


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_norm_rounding_and_zero_centered_fp32_gating(dtype):
    from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import (
        GigaChat4GatedNorm,
        GigaChat4RMSNorm,
        GigaChat4ZeroCenteredGatedNorm,
        GigaChat4ZeroCenteredRMSNorm,
    )

    torch.manual_seed(1234)
    x = torch.randn(4, 64, dtype=dtype)
    x32 = x.float()
    normalized = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)
    rms = GigaChat4RMSNorm(64, eps=1e-6).to(dtype)
    rms.weight.data.copy_(torch.randn(64, dtype=dtype))
    expected_rms = rms.weight * normalized.to(dtype)
    assert torch.equal(rms(x), expected_rms)

    centered_rms = GigaChat4ZeroCenteredRMSNorm(64, eps=1e-6).to(dtype)
    centered_rms.weight.data.copy_(torch.randn(64, dtype=dtype))
    expected_centered_rms = (
        normalized * (1.0 + centered_rms.weight.float())
    ).to(dtype)
    assert torch.equal(centered_rms(x), expected_centered_rms)

    gated = GigaChat4GatedNorm(64, eps=1e-6, layernorm_gating_weight=2.0).to(dtype)
    gated.weight.data.copy_(torch.randn(64, dtype=dtype))
    gated.gate_up_projection.weight.data.copy_(
        torch.randn(16, 64, dtype=dtype)
    )
    gated.gate_down_projection.weight.data.copy_(
        torch.randn(64, 16, dtype=dtype)
    )
    scaled = gated.weight * normalized.to(dtype)
    up = F.linear(scaled.float(), gated.gate_up_projection.weight.float()).to(dtype)
    up = F.silu(up.float()).to(dtype)
    gate = F.linear(up.float(), gated.gate_down_projection.weight.float()).to(dtype)
    gate = torch.sigmoid(gate.float()).to(dtype)
    expected_gated = (scaled.float() * 2.0 * gate.float()).to(dtype)
    assert torch.equal(gated(x), expected_gated)

    centered = GigaChat4ZeroCenteredGatedNorm(64, eps=1e-6, layernorm_gating_weight=2.0).to(dtype)
    centered.weight.data.copy_(torch.randn(64, dtype=dtype))
    centered.gate_up_projection.weight.data.copy_(
        torch.randn(16, 64, dtype=dtype)
    )
    centered.gate_down_projection.weight.data.copy_(
        torch.randn(64, 16, dtype=dtype)
    )
    scaled_centered = normalized * (1.0 + centered.weight.float())
    gate_centered = centered.gate_down_projection(
        F.silu(centered.gate_up_projection(scaled_centered))
    )
    expected_centered = (
        scaled_centered * 2.0 * torch.sigmoid(gate_centered)
    ).to(dtype)
    assert torch.equal(centered(x), expected_centered)


def test_cache_continuation_chunked_generation_and_identity():
    with deterministic_cpu(), torch.inference_mode():
        model = tiny_model(attn_implementation="eager")
        ids = torch.tensor(
            [[1, 5, 7, 8, 9, 10, 11, 12], [1, 6, 4, 3, 10, 11, 12, 13]]
        )
        expected = model(ids, use_cache=False).logits
        first = model(ids[:, :3], use_cache=True)
        cache = first.cache
        assert isinstance(cache, GigaChat4DynamicCache)
        assert cache.get_seq_length() == 3
        second = model(ids[:, 3:5], cache=cache, use_cache=True)
        assert second.cache is cache
        assert cache.get_seq_length() == 5
        third = model(ids[:, 5:], cache=cache, use_cache=True)
        assert third.cache is cache
        assert cache.get_seq_length() == ids.shape[1]
        for start, end, logits in (
            (0, 3, first.logits),
            (3, 5, second.logits),
            (5, 8, third.logits),
        ):
            _assert_tensor(
                f"cached_{start}_{end}",
                logits,
                expected[:, start:end],
                1e-4,
                1e-4,
            )

        changed = ids.clone()
        changed[:, -1] = 17
        torch.testing.assert_close(
            model(changed, use_cache=False).logits[:, :-1],
            expected[:, :-1],
            atol=1e-6,
            rtol=1e-5,
        )

        greedy = model.generate(
            ids[:, :3], max_new_tokens=3, do_sample=False, eos_token_id=None
        )
        replay = ids[:, :3].clone()
        for _ in range(3):
            next_token = model(replay, use_cache=False).logits[:, -1].argmax(
                -1, keepdim=True
            )
            replay = torch.cat((replay, next_token), -1)
        assert torch.equal(greedy, replay)

        cached_beams = model.generate(
            ids[:, :3],
            max_new_tokens=3,
            num_beams=3,
            do_sample=False,
            eos_token_id=None,
        )
        uncached_beams = model.generate(
            ids[:, :3],
            max_new_tokens=3,
            num_beams=3,
            do_sample=False,
            eos_token_id=None,
            use_cache=False,
        )
        assert torch.equal(cached_beams, uncached_beams)

        with pytest.raises(TypeError, match="GigaChat4DynamicCache"):
            model(ids[:, :1], cache=object(), use_cache=True)

        cache.reset()
        assert cache.get_seq_length() == 0
        restarted = model(ids, cache=cache, use_cache=True)
        torch.testing.assert_close(restarted.logits, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("use_cache", [True, False])
def test_generation_eos_terminates_and_pads_only_finished_row(use_cache):
    with deterministic_cpu(), torch.inference_mode():
        model = tiny_model(attn_implementation="eager")
        pad = model.config.pad_token_id
        first_row = torch.tensor([1, 5, 7, 8])
        selected = None
        for candidate in range(4, model.config.vocab):
            ids = torch.stack((first_row, torch.tensor([2, 6, 9, candidate])))
            first_tokens = model(ids, use_cache=False).logits[:, -1].argmax(-1)
            if (
                int(first_tokens[0]) != int(first_tokens[1])
                and int(first_tokens[0]) != pad
                and int(first_tokens[1]) != pad
            ):
                selected = (ids, first_tokens)
                break
        assert selected is not None, "no distinct non-padding first-token pair"
        ids, first_tokens = selected
        eos = int(first_tokens[0])
        generated = model.generate(
            ids,
            max_new_tokens=3,
            do_sample=False,
            use_cache=use_cache,
            eos_token_id=eos,
            pad_token_id=pad,
        )
        assert generated.shape == (2, ids.shape[1] + 3)
        assert int(generated[0, ids.shape[1]]) == eos
        assert (generated[0, ids.shape[1] + 1 :] == pad).all()
        assert int(generated[1, ids.shape[1]]) == int(first_tokens[1])


def test_disabled_cache_does_not_mutate_supplied_state():
    with deterministic_cpu(), torch.inference_mode():
        model = tiny_model(attn_implementation="eager")
        ids = torch.tensor([[1, 5, 7, 9], [2, 6, 8, 10]])
        cache = model(ids[:, :2], use_cache=True).cache
        before_length = cache.get_seq_length()
        linear = cache.layers[0]
        full = cache.layers[1]
        linear_entry, full_entry = cache
        assert linear_entry == (None, None, None)
        assert full_entry[0] is full.keys and full_entry[1] is full.values
        before = {
            "conv": linear.conv_states[0].clone(),
            "recurrent": linear.recurrent_states[0].clone(),
            "keys": full.keys.clone(),
            "values": full.values.clone(),
            "index": full.index_keys.clone(),
        }
        model(ids[:, 2:], cache=cache, use_cache=False)
        assert cache.get_seq_length() == before_length
        assert torch.equal(linear.conv_states[0], before["conv"])
        assert torch.equal(linear.recurrent_states[0], before["recurrent"])
        assert torch.equal(full.keys, before["keys"])
        assert torch.equal(full.values, before["values"])
        assert torch.equal(full.index_keys, before["index"])


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_four_dimensional_boolean_and_additive_masks(backend):
    with deterministic_cpu(), torch.inference_mode():
        model = tiny_model(attn_implementation=backend)
        ids = torch.tensor([[1, 5, 7, 9], [2, 6, 8, 10]])
        expected = model(ids, use_cache=False).logits
        length = ids.shape[1]
        causal = torch.tril(torch.ones(length, length, dtype=torch.bool))[
            None, None
        ].expand(ids.shape[0], 1, length, length)
        boolean_mask = causal.clone()
        actual = model(ids, attention_mask=boolean_mask, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        additive = torch.zeros((ids.shape[0], 1, length, length))
        additive.masked_fill_(~causal, torch.finfo(torch.float32).min)
        actual = model(ids, attention_mask=additive, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

        # A constant shift on visible keys cancels in softmax, even after sparse selection.
        shifted = additive.masked_fill(causal, -0.75)
        actual = model(ids, attention_mask=shifted, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_dense_attention_preserves_additive_bias_and_zeroes_fully_masked_weights():
    model = _fixture_model("dense")
    ids = torch.tensor([[1, 5, 7]])
    causal = torch.ones(3, 3, dtype=torch.bool).tril()
    mask = torch.zeros(1, 1, 3, 3).masked_fill(~causal, -torch.inf)
    biased = mask.clone()
    biased[..., 0, :] = -torch.inf
    bias = torch.tensor([-0.75, 0.5, 0.0])
    biased[..., 2, :] = bias

    with torch.inference_mode():
        reference, = model(ids, attention_mask=mask, output_attentions=True).attentions
        actual, = model(ids, attention_mask=biased, output_attentions=True).attentions

    assert torch.equal(actual[..., 0, :], torch.zeros_like(actual[..., 0, :]))
    adjusted = reference[..., 2, :] * bias.exp()
    expected = adjusted / adjusted.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(actual[..., 2, :], expected)


def test_sparse_indexer_bounds_query_blocks_during_prefill(monkeypatch):
    from safetensors.torch import load_file

    from gptqmodel.models.ports.gigachat4 import modeling_gigachat4 as modeling

    fixture = FIXTURES / "hybrid"
    ids = load_file(fixture / "inputs.safetensors")["ids"]
    expected = load_file(fixture / "expected.safetensors")["full"]
    model = _fixture_model("hybrid")
    indexer = model.model.layers[1].self_attn.indexer
    monkeypatch.setattr(indexer, "_QUERY_BLOCK_SIZE", 2, raising=False)
    dot_shapes = []
    score = modeling.scaled_index_scores

    def record_score(dot, weights, head_dim):
        dot_shapes.append(dot.shape[-2:])
        return score(dot, weights, head_dim)

    monkeypatch.setattr(modeling, "scaled_index_scores", record_score)
    with torch.inference_mode():
        actual = model(ids).logits

    assert dot_shapes == [(2, 7), (2, 7), (2, 7), (1, 7)]
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


def test_cache_reorder_repeat_select_crop_and_reset():
    with deterministic_cpu(), torch.inference_mode():
        model = tiny_model(attn_implementation="eager")
        ids = torch.tensor([[1, 5, 7, 9], [2, 6, 8, 10], [3, 4, 11, 12]])
        cache = GigaChat4DynamicCache(model.config)
        assert model(ids, cache=cache, use_cache=True).cache is cache
        assert not cache.is_croppable
        linear = cache.layers[0]
        full = cache.layers[1]
        assert linear.conv_states[0].shape[0] == 3
        assert linear.recurrent_states[0].shape[0] == 3
        assert full.keys.shape[0] == 3
        assert full.values.shape[0] == 3
        assert full.index_keys.shape[0] == 3

        cache.batch_repeat_interleave(2)
        assert linear.conv_states[0].shape[0] == 6
        assert linear.recurrent_states[0].shape[0] == 6
        assert full.keys.shape[0] == 6
        assert full.values.shape[0] == 6
        assert full.index_keys.shape[0] == 6
        assert torch.equal(
            full.index_keys[0::2], full.index_keys[1::2]
        )
        assert torch.equal(
            linear.recurrent_states[0][0::2], linear.recurrent_states[0][1::2]
        )

        order = torch.tensor([5, 2, 4, 0, 3, 1])
        expected_index = full.index_keys[order].clone()
        expected_conv = linear.conv_states[0][order].clone()
        expected_recurrent = linear.recurrent_states[0][order].clone()
        cache.batch_select_indices(order)
        assert torch.equal(full.index_keys, expected_index)
        assert torch.equal(linear.conv_states[0], expected_conv)
        assert torch.equal(linear.recurrent_states[0], expected_recurrent)

        beam = torch.tensor([2, 0, 4, 1, 5, 3])
        expected_index = full.index_keys[beam].clone()
        expected_keys = full.keys[beam].clone()
        cache.reorder_cache(beam)
        assert torch.equal(full.index_keys, expected_index)
        assert torch.equal(full.keys, expected_keys)

        cache.reset()
        assert cache.get_seq_length() == 0
        assert full.keys is None and full.values is None and full.index_keys is None
        assert torch.count_nonzero(linear.conv_states[0]) == 0
        assert torch.count_nonzero(linear.recurrent_states[0]) == 0

        attention_only = tiny_model(
            linear_attention_type=None,
            full_attention_layers=None,
            q_lora_rank=16,
            attn_implementation="eager",
        )
        ids2 = torch.tensor([[1, 5, 7, 9, 11, 12], [2, 6, 8, 10, 13, 14]])
        full_cache = attention_only(ids2, use_cache=True).cache
        assert full_cache.get_seq_length() == 6
        full_cache.crop(0)
        assert full_cache.get_seq_length() == 6
        full_cache.crop(-2)
        assert full_cache.get_seq_length() == 4
        for layer in full_cache.layers:
            assert layer.keys.shape[-2] == 4
            assert layer.values.shape[-2] == 4
            assert layer.index_keys.shape[1] == 4
        full_cache.activate_past_recording()

        hybrid_cache = model(ids, use_cache=True).cache
        with pytest.raises(ValueError, match="cannot roll back linear-attention"):
            hybrid_cache.crop(-1)
        with pytest.raises(ValueError, match="does not record past states"):
            hybrid_cache.activate_past_recording()


def test_draft_fixture_replay_and_state_keys():
    from safetensors.torch import load_file

    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    with deterministic_cpu(), torch.inference_mode():
        config = GigaChat4Config.from_dict(
            json.loads((FIXTURES / "hybrid" / "config.json").read_text())
        )
        draft = GigaChat4MTPLayer(config).eval()
        weights = load_file(FIXTURES / "hybrid" / "draft_weights.safetensors")
        assert len(weights) == 43
        assert len(draft.state_dict()) == 43
        draft.load_state_dict({canonicalize_checkpoint_leaf(k): v for k, v in weights.items()}, strict=True)
        inputs = load_file(FIXTURES / "hybrid" / "draft_inputs.safetensors")
        expected = load_file(FIXTURES / "hybrid" / "draft_expected.safetensors")
        hidden = draft(inputs["ids"], inputs["previous_hidden"])
        _assert_tensor("draft_hidden", hidden, expected["hidden"], 2e-5, 2e-5)
        logits = draft.project_logits(hidden)
        _assert_tensor("draft_logits", logits, expected["logits"], 2e-5, 2e-5)


@pytest.mark.parametrize("layernorm_type", ["pre", "post"])
def test_dense_draft_without_indexer_respects_layernorm_mode(layernorm_type):
    config = GigaChat4Config.from_dict(
        tiny_values(
            full_attention_layers=[],
            index_n_heads=None,
            index_head_dim=None,
            index_topk=None,
            num_nextn_predict_layers=1,
            layernorm_type=layernorm_type,
        )
    )
    config._attn_implementation = "eager"
    draft = GigaChat4MTPLayer(config).eval()
    assert not any(name.startswith("self_attn.indexer.") for name in draft.state_dict())
    norm_names = (
        "input_layernorm",
        "post_self_attn_layernorm",
        "post_attn_layernorm",
        "post_feedforward_layernorm",
    )
    observed = []

    def record_norm(name):
        def record(*_):
            observed.append(name)

        return record

    for name in norm_names:
        draft.get_submodule(name).register_forward_hook(record_norm(name))

    with torch.inference_mode():
        hidden_states = draft(torch.tensor([[1, 5]]), torch.ones(1, 2, config.hidden_size))
    assert hidden_states.shape == (1, 2, config.hidden_size)
    assert torch.isfinite(hidden_states).all()
    assert observed == list(norm_names[::2] if layernorm_type == "pre" else norm_names[1::2])


@pytest.mark.parametrize("trust,bypass", [(False, None), (True, "1")])
def test_package_selection_ignores_checkpoint_python(
    tmp_path, monkeypatch, trust, bypass
):
    from gptqmodel.utils.loading import build_shell_model, load_model_config

    if bypass is None:
        monkeypatch.delenv("GPTQ_BYPASS_SAFETY_CHECKS", raising=False)
    else:
        monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", bypass)
    values = tiny_values(
        auto_map={
            "AutoConfig": "hostile.EvilConfig",
            "AutoModelForCausalLM": "hostile.EvilModel",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(values))
    (tmp_path / "hostile.py").write_text(
        "raise AssertionError('checkpoint Python executed')\n"
    )
    config = load_model_config(tmp_path, trust_remote_code=trust)
    shell = build_shell_model(
        GigaChat4QModel.loader,
        config=config,
        trust_remote_code=trust,
        _fast_init=True,
    )
    model = GigaChat4QModel.loader.build(config, trust_remote_code=trust)
    assert type(config).__module__.startswith("gptqmodel.models.ports.gigachat4.")
    assert type(model).__module__.startswith("gptqmodel.models.ports.gigachat4.")
    assert type(shell) is type(model)
    with torch.inference_mode():
        assert model(torch.tensor([[1, 7, 9]]), use_cache=False).logits.shape == (1, 3, 64)


def test_native_tokenizer_preserves_raw_text_and_special_tokens(tmp_path):
    text = "  héllo \n world  "
    tokenizer = Tokenizer(
        WordLevel(
            {
                "<pad>": 0,
                "<s>": 1,
                "</s>": 2,
                "<unk>": 3,
                text: 4,
                "hi": 5,
            },
            unk_token="<unk>",
        )
    )
    fast = TokenizersBackend(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    fast.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    fast.save(dst=tmp_path)
    loaded = GigaChat4QModel.loader.load_tokenizer(str(tmp_path))
    assert loaded.encode(text, add_special_tokens=False) == [4]
    assert loaded.decode([4]) == text
    assert loaded.encode(text) == [4]
    assert (loaded.bos_token_id, loaded.eos_token_id, loaded.pad_token_id) == (1, 2, 0)
    assert loaded.chat_template == fast.chat_template
    messages = [{"role": "user", "content": "hi"}]
    assert loaded.apply_chat_template(messages, tokenize=False) == "hi"
    assert loaded.apply_chat_template(messages, tokenize=True)["input_ids"] == [5]


def test_embedding_access_and_replacement_identity():
    with deterministic_cpu(), torch.inference_mode():
        model = tiny_model(attn_implementation="eager")
        original = model.get_input_embeddings()
        assert model.model.get_input_embeddings() is original
        assert model.get_output_embeddings() is model.lm_head
        assert original.node_name == "token_embedding"
        assert original.node_path == ".text.token_embedding"

        replacement = torch.nn.Embedding.from_pretrained(
            torch.ones_like(original.weight)
        )
        model.set_input_embeddings(replacement)
        assert model.get_input_embeddings() is replacement
        assert model.model.get_input_embeddings() is replacement
        calls = []
        hooks = [
            table.register_forward_hook(
                lambda module, args, output: calls.append(module)
            )
            for table in (original, replacement)
        ]
        try:
            model(torch.tensor([[1, 5, 7]]), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        assert calls == [replacement]
        assert replacement.node_name == original.node_name
        assert replacement.node_path == original.node_path

        new_head = torch.nn.Linear(32, 64, bias=False)
        model.set_output_embeddings(new_head)
        assert model.get_output_embeddings() is new_head


def test_checkpoint_key_translation_and_lazy_aliases():
    assert GigaChat4QModel.checkpoint_key_for_load(
        "model.layers.1.self_attn.indexer.wq_b.weight"
    ) == "model.layers.1.self_attn.indexer.q.weight"
    assert GigaChat4QModel.checkpoint_key_for_load(
        "model.layers.1.self_attn.indexer.wk.weight"
    ) == "model.layers.1.self_attn.indexer.k.weight"
    assert GigaChat4QModel.checkpoint_key_for_load(
        "model.layers.1.shared_head.head.weight"
    ) == "model.layers.1.shared_head.lm_head.weight"
    assert GigaChat4QModel.checkpoint_key_for_load(
        "shared_head.head.weight"
    ) == "shared_head.lm_head.weight"
    assert GigaChat4QModel.checkpoint_key_for_load(
        "model.embed_tokens.weight"
    ) == "model.token_embedding.weight"
    assert GigaChat4QModel.checkpoint_key_for_load(
        "model.layers.0.self_attn.o_proj.weight"
    ) == "model.layers.0.self_attn.out.weight"
    assert GigaChat4QModel.checkpoint_key_for_load(
        "model.layers.1.mlp.gate.weight"
    ) == "model.layers.1.mlp.router.weight"

    import pcre

    aliases = GigaChat4QModel.lazy_checkpoint_aliases
    runtime_to_checkpoint = (
        (
            "model.layers.1.self_attn.indexer.q.weight",
            "model.layers.1.self_attn.indexer.wq_b.weight",
        ),
        (
            "model.layers.1.self_attn.indexer.k.weight",
            "model.layers.1.self_attn.indexer.wk.weight",
        ),
        (
            "model.layers.1.shared_head.lm_head.weight",
            "model.layers.1.shared_head.head.weight",
        ),
        ("shared_head.lm_head.weight", "shared_head.head.weight"),
    )
    for runtime, checkpoint in runtime_to_checkpoint:
        matched = False
        for pattern, replacement in aliases:
            rewritten = pcre.compile(pattern).sub(replacement, runtime, count=1)
            if rewritten != runtime and rewritten == checkpoint:
                matched = True
                break
        assert matched, (runtime, checkpoint)



@pytest.mark.parametrize("released_names", [True, False])
def test_dense_checkpoint_load_reads_indexer_weights(tmp_path, released_names):
    from safetensors.torch import load_file, save_file

    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig

    fixture = FIXTURES / "hybrid"
    config = json.loads((fixture / "config.json").read_text())
    config["model_type"] = "gigachat4"
    (tmp_path / "config.json").write_text(json.dumps(config))
    checkpoint = tmp_path / "model.safetensors"
    if released_names:
        shutil.copyfile(fixture / "weights.safetensors", checkpoint)
        stored = load_file(checkpoint)
        query = stored["model.layers.1.self_attn.indexer.wq_b.weight"]
        key = stored["model.layers.1.self_attn.indexer.wk.weight"]
    else:
        stored = _fixture_weights("hybrid")
        query = stored["model.layers.1.self_attn.indexer.q.weight"]
        key = stored["model.layers.1.self_attn.indexer.k.weight"]
        save_file(stored, checkpoint)
    write_tokenizer(tmp_path)

    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    indexer = loaded.model.model.layers[1].self_attn.indexer
    torch.testing.assert_close(indexer.q.weight, query, rtol=0, atol=0)
    torch.testing.assert_close(indexer.k.weight, key, rtol=0, atol=0)


def _quantized_roundtrip(tmp_path, source, method, expected_modules):
    from safetensors.torch import load_file

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig, GPTQConfig

    attn = "self_attn"
    mlp = "mlp"
    path = tmp_path / f"source-{method}"
    source.save(path)
    write_tokenizer(path)
    original = {key: value.clone() for key, value in source.state_dict().items()}
    generator = torch.Generator().manual_seed(27)
    rows = torch.randint(4, source.config.vocab, (4, 1, 16), generator=generator)
    samples = [
        {"input_ids": row, "attention_mask": torch.ones_like(row)}
        for row in rows
    ]
    ids = samples[0]["input_ids"]
    with torch.inference_mode():
        dense_logits = source(ids, use_cache=False).logits
        dense_tokens = source.generate(
            ids, max_new_tokens=4, do_sample=False, eos_token_id=None
        )
    assert torch.isfinite(dense_logits).all()
    assert dense_tokens.shape == (1, ids.shape[1] + 4)

    if method == "gptq":
        quant_config = GPTQConfig(
            bits=4,
            group_size=16,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(path=str(tmp_path / f'offload-{method}')),
        )
        packed_type = TorchLinear
    else:
        quant_config = AWQConfig(
            bits=4,
            group_size=16,
            placement=PlacementConfig(device="cpu"),
            fallback=None,
            offload=OffloadConfig(path=str(tmp_path / f'offload-{method}')),
        )
        packed_type = AwqTorchLinear

    wrapper = GPTQModel.load(
        str(path),
        quantization=quant_config,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
    )
    if method == "awq":
        for layer in wrapper.model.model.layers:
            assert wrapper.awq_fold_declarations(layer) == []
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    packed = {
        name: module
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(packed) == expected_modules
    assert all(type(module) is packed_type for module in packed.values())

    protected = [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.input_layernorm.gate_up_projection.weight",
        "model.layers.0.input_layernorm.gate_down_projection.weight",
        f"model.layers.0.{attn}.conv1d.weight",
        f"model.layers.0.{attn}.in_proj_ba.weight",
        "model.layers.0.self_attn.A_log",
        "model.layers.0.self_attn.dt_bias",
        "model.layers.0.self_attn.norm.weight",
        f"model.layers.1.{attn}.gate.weight",
        f"model.layers.1.{attn}.indexer.q.weight",
        f"model.layers.{1}.{attn}.indexer.k.weight",
        f"model.layers.{1}.{attn}.indexer.k_norm.weight",
        f"model.layers.1.{attn}.indexer.weights_proj.weight",
        f"model.layers.1.{mlp}.router.weight",
        f"model.layers.1.{mlp}.router.e_score_correction_bias",
        f"model.layers.1.{mlp}.shared_expert_sigmoid.weight",
    ]
    for key in protected:
        value = wrapper.model.state_dict()[key]
        torch.testing.assert_close(
            value, original[key].to(value.dtype), rtol=0, atol=0
        )
    with torch.inference_mode():
        logits = wrapper.model(ids, use_cache=False).logits
        tokens = wrapper.model.generate(
            ids, max_new_tokens=4, do_sample=False, eos_token_id=None
        )
    assert torch.isfinite(logits).all()
    assert logits.shape == dense_logits.shape
    assert tokens.shape == dense_tokens.shape
    assert tokens.min() >= 0 and tokens.max() < source.config.vocab

    target = tmp_path / f"saved-{method}"
    wrapper.save(str(target))
    assert (target / "config.json").is_file()
    payloads = list(target.glob("*.safetensors"))
    assert payloads
    assert not list(target.rglob("*.bin"))
    assert not list(target.rglob("*.pt"))
    assert not list(target.rglob("*.pth"))
    saved_keys = set(load_file(str(payloads[0])))
    assert {f"{name}.qweight" for name in expected_modules} <= saved_keys
    for owner in (
        f"model.layers.1.{attn}.gate",
        f"model.layers.{1}.{attn}.indexer.q",
        f"model.layers.1.{mlp}.router",
        "model.layers.0.input_layernorm.gate_up_projection",
    ):
        assert f"{owner}.weight" in saved_keys
        assert f"{owner}.qweight" not in saved_keys
    reload_target = tmp_path / f"reload-{method}"
    disable_checkpoint_offload(target, reload_target)
    reloaded = GPTQModel.load(
        str(reload_target),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        placement=PlacementConfig(device="cpu"),
    )
    reloaded_packed = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(reloaded_packed) == expected_modules
    assert all(type(module) is packed_type for module in reloaded_packed.values())
    with torch.inference_mode():
        reloaded_logits = reloaded.model(ids, use_cache=False).logits
        reloaded_tokens = reloaded.model.generate(
            ids, max_new_tokens=4, do_sample=False, eos_token_id=None
        )
        torch.testing.assert_close(reloaded_logits, logits, rtol=0, atol=0)
        assert torch.equal(reloaded_tokens, tokens)


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_public_gptq_and_plain_awq_roundtrip(tmp_path, method):
    source = tiny_model(
        attn_implementation="eager",
        use_shared_expert_sigmoid=True,
    )
    expected_modules = expected_quantized_modules(source.config)
    assert len(expected_modules) == 19
    _quantized_roundtrip(tmp_path, source, method, expected_modules)


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_direct_query_branch_quantization_roundtrip(tmp_path, method):
    source = tiny_model(
        attn_implementation="eager",
        q_lora_rank=None,
        use_shared_expert_sigmoid=True,
    )
    assert hasattr(source.model.layers[1].self_attn, "q")
    assert not hasattr(source.model.layers[1].self_attn, "q_a_proj")
    expected_modules = expected_quantized_modules(source.config)
    assert len(expected_modules) == 18
    _quantized_roundtrip(tmp_path, source, method, expected_modules)


def _released_key(key):
    attn = "self_attn"
    if key == "model.token_embedding.weight":
        return "model.embed_tokens.weight"
    if ".mlp.experts." in key or ".mlp.shared_experts." in key:
        for leaf in ("gate", "up", "down"):
            key = key.replace(f".{leaf}.", f".{leaf}_proj.")
    elif key.startswith("model.layers.0.mlp."):
        for leaf in ("gate", "up", "down"):
            key = key.replace(f".mlp.{leaf}.", f".mlp.{leaf}_proj.")
    if ".mlp.router." in key:
        key = key.replace(".mlp.router.", ".mlp.gate.")
    if f".{attn}.out." in key:
        key = key.replace(f".{attn}.out.", f".{attn}.out_proj.")
    if f".{attn}.gate." in key:
        key = key.replace(f".{attn}.gate.", f".{attn}.gate_proj.")
    if f".{attn}.indexer.q." in key:
        key = key.replace(f".{attn}.indexer.q.", f".{attn}.indexer.wq_b.")
    if f".{attn}.indexer.k." in key:
        key = key.replace(f".{attn}.indexer.k.", f".{attn}.indexer.wk.")
    return key


def _write_tiny_fp8_checkpoint(tmp_path, released_names):
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn is unavailable")
    from safetensors.torch import save_file

    attn = "self_attn"
    options = tiny_values(attn_implementation="eager", num_nextn_predict_layers=1)
    source = tiny_model(attn_implementation="eager")
    quantized = expected_quantized_modules(source.config)
    quantized.add(f"model.layers.1.{attn}.indexer.q")
    block = (8, 8)
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max
    tensors = {}
    reference_state = {}
    for key, value in source.state_dict().items():
        checkpoint_key = _released_key(key) if released_names else key
        module_name = key[:-7] if key.endswith(".weight") else None
        if (
            value.ndim == 2
            and module_name is not None
            and module_name in quantized
        ):
            rows, cols = value.shape
            br, bc = block
            pad_rows, pad_cols = -rows % br, -cols % bc
            padded = F.pad(value.float(), (0, pad_cols, 0, pad_rows))
            blocks = padded.reshape(
                (rows + pad_rows) // br, br, (cols + pad_cols) // bc, bc
            )
            scale = (
                blocks.abs().amax(dim=(1, 3)) / fp8_max
            ).clamp(min=torch.finfo(torch.float32).tiny)
            expanded = scale.repeat_interleave(br, dim=0).repeat_interleave(
                bc, dim=1
            )[:rows, :cols]
            codes = (value.float() / expanded).clamp(-fp8_max, fp8_max).to(
                fp8_dtype
            )
            tensors[checkpoint_key] = codes
            tensors[checkpoint_key + "_scale_inv"] = scale.float()
            reference_state[key] = (codes.float() * expanded).to(torch.float16)
        else:
            tensors[checkpoint_key] = value
            reference_state[key] = value
    if released_names:
        extra = f"model.layers.2.{attn}.o_proj.weight"
        tensors[extra] = torch.ones(block).to(fp8_dtype)
        tensors[extra + "_scale_inv"] = torch.ones(1, 1)
        tensors["model.layers.2.shared_head.head.weight"] = torch.ones(8, 8)

    checkpoint = tmp_path / "fp8"
    checkpoint.mkdir()
    save_file(tensors, str(checkpoint / "model.safetensors"))
    config = tiny_values(attn_implementation="eager", num_nextn_predict_layers=1)
    attn_path = f"model.layers.1.{attn}"
    config["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "offload": OffloadConfig(enabled=False),
        "weight_block_size": list(block),
        "weight_scale_semantics": "multiplier",
        "ignored_layers": [
            "lm_head",
            "model.embed_tokens",
            f"{attn_path}.gate_proj",
            f"{attn_path}.indexer.wk",
            f"{attn_path}.indexer.weights_proj",
            f"{attn_path}.indexer.k_norm",
            f"{attn_path}.in_proj_ba",
            f"{attn_path}.conv1d",
            "model.layers.1.mlp.router",
            "gate_up_projection",
            "gate_down_projection",
        ],
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    write_tokenizer(checkpoint)
    return checkpoint, GigaChat4Config(**options), quantized, reference_state


@pytest.mark.parametrize(
    "released_names", [False, True], ids=["canonical", "released"]
)
def test_tiny_fp8_checkpoint_loads_and_matches_dequantized_oracle(
    tmp_path, released_names
):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear

    checkpoint, config, quantized, reference_state = _write_tiny_fp8_checkpoint(
        tmp_path, released_names
    )
    loaded = GPTQModel.load(
        str(checkpoint),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    fp8_modules = {
        name
        for name, module in loaded.model.named_modules()
        if isinstance(module, TorchFP8Linear)
    }
    assert fp8_modules == quantized
    assert "model.layers.1.self_attn.indexer.q" in fp8_modules
    assert "model.layers.1.self_attn.indexer.k" not in fp8_modules
    assert "model.layers.1.self_attn.gate" not in fp8_modules
    assert not any(name.startswith("model.layers.2") for name in fp8_modules)

    reference = GigaChat4ForCausalLM(config).eval()
    reference.load_state_dict(reference_state, strict=True)
    ids = torch.tensor(
        [[1, 7, 9, 5, 12, 17, 21, 32, 15, 24, 36, 42, 51, 61, 11, 8]]
    )
    with torch.no_grad():
        actual = loaded.model(ids, use_cache=False).logits.float()
        expected = reference(ids, use_cache=False).logits.float()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


def test_fp8_block128_partial_edge_and_ignored_layer(tmp_path):
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn is unavailable")
    from safetensors.torch import load_file, save_file

    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
    from gptqmodel.utils.model_dequant import dequantize_model

    attn = "self_attn"
    attn_path = f"model.layers.0.{attn}"
    values = tiny_values(
        hidden_size=130,
        intermediate_size=8,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=130,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        full_attention_layers=[0],
        dense_attention_layers=[],
        index_n_heads=2,
        index_head_dim=16,
        index_topk=4,
        first_k_dense_replace=1,
    )
    config = GigaChat4Config(**values)
    config._attn_implementation = "eager"
    torch.manual_seed(731)
    source = GigaChat4ForCausalLM(config).eval()
    quantized = {
        f"{attn_path}.q_a_proj",
        f"{attn_path}.q_b_proj",
        f"{attn_path}.kv_a_proj_with_mqa",
        f"{attn_path}.kv_b_proj",
        f"{attn_path}.out",
        f"{attn_path}.indexer.q",
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.up",
        "model.layers.0.mlp.down",
    }
    ignored = {f"{attn_path}.q_b_proj"}
    effective = quantized - ignored
    block = (128, 128)
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max
    tensors = {}
    reference_state = {}
    for key, value in source.state_dict().items():
        module_name = key[:-7] if key.endswith(".weight") else None
        if value.ndim == 2 and module_name in effective:
            rows, cols = value.shape
            br, bc = block
            pad_rows, pad_cols = -rows % br, -cols % bc
            padded = F.pad(value.float(), (0, pad_cols, 0, pad_rows))
            blocks = padded.reshape(
                (rows + pad_rows) // br, br, (cols + pad_cols) // bc, bc
            )
            scale = (
                blocks.abs().amax(dim=(1, 3)) / fp8_max
            ).clamp(min=torch.finfo(torch.float32).tiny)
            expanded = scale.repeat_interleave(br, dim=0).repeat_interleave(
                bc, dim=1
            )[:rows, :cols]
            codes = (value.float() / expanded).clamp(-fp8_max, fp8_max).to(
                fp8_dtype
            )
            tensors[key] = codes
            tensors[key + "_scale_inv"] = scale.float()
            reference_state[key] = codes.float() * expanded
        else:
            tensors[key] = value
            reference_state[key] = value
    assert tensors[f"{attn_path}.q_a_proj.weight_scale_inv"].shape == (2, 2)
    assert f"{attn_path}.q_b_proj.weight_scale_inv" not in tensors

    checkpoint = tmp_path / "fp8-128"
    checkpoint.mkdir()
    save_file(tensors, str(checkpoint / "model.safetensors"))
    checkpoint_config = dict(values)
    checkpoint_config["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "offload": OffloadConfig(enabled=False),
        "weight_block_size": list(block),
        "weight_scale_semantics": "multiplier",
        "ignored_layers": sorted(ignored),
    }
    (checkpoint / "config.json").write_text(json.dumps(checkpoint_config))
    write_tokenizer(checkpoint)

    loaded = GPTQModel.load(
        str(checkpoint),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    fp8_modules = {
        name
        for name, module in loaded.model.named_modules()
        if isinstance(module, TorchFP8Linear)
    }
    assert fp8_modules == effective
    assert f"{attn_path}.indexer.q" in fp8_modules
    assert f"{attn_path}.q_b_proj" not in fp8_modules

    reference = GigaChat4ForCausalLM(config).eval()
    reference.load_state_dict(reference_state, strict=True)
    ids = torch.tensor(
        [[1, 7, 9, 5, 12, 17, 21, 32, 15, 24, 36, 42, 51, 61, 11, 8]]
    )
    with torch.no_grad():
        actual = loaded.model(ids, use_cache=False).logits.float()
        expected = reference(ids, use_cache=False).logits.float()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)

    dense = tmp_path / "dense-128"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    dequantized = {}
    for payload in dense.glob("*.safetensors"):
        dequantized.update(load_file(str(payload)))
    q_a_key = f"{attn_path}.q_a_proj.weight"
    assert q_a_key in dequantized
    assert q_a_key + "_scale_inv" not in dequantized
    codes = tensors[q_a_key].float()
    scale = tensors[q_a_key + "_scale_inv"].float()
    expanded = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[
        :130, :130
    ]
    torch.testing.assert_close(
        dequantized[q_a_key], codes * expanded, atol=0, rtol=0
    )
    q_b_key = f"{attn_path}.q_b_proj.weight"
    assert q_b_key in dequantized
    assert q_b_key + "_scale_inv" not in dequantized
    torch.testing.assert_close(
        dequantized[q_b_key], source.state_dict()[q_b_key], atol=0, rtol=0
    )


def test_dequantize_model_honors_component_ignored_layers(tmp_path):
    from safetensors.torch import load_file

    from gptqmodel.utils.model_dequant import dequantize_model

    checkpoint, _, _, reference_state = _write_tiny_fp8_checkpoint(
        tmp_path, released_names=True
    )
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    tensors = {}
    for payload in dense.glob("*.safetensors"):
        tensors.update(load_file(str(payload)))
    attn = "self_attn"
    attn_root = f"model.layers.1.{attn}"
    assert f"{attn_root}.gate_proj.weight" in tensors
    assert f"{attn_root}.gate_proj.weight_scale_inv" not in tensors
    assert "model.embed_tokens.weight" in tensors
    assert "model.embed_tokens.weight_scale_inv" not in tensors
    indexer_key = f"{attn_root}.indexer.wq_b.weight"
    assert indexer_key in tensors
    assert f"{indexer_key}_scale_inv" not in tensors
    source = load_file(str(checkpoint / "model.safetensors"))
    codes = source[indexer_key].float()
    scale = source[indexer_key + "_scale_inv"].float()
    rows, cols = codes.shape
    expanded = scale.repeat_interleave(8, 0).repeat_interleave(8, 1)
    torch.testing.assert_close(
        tensors[indexer_key],
        codes * expanded[:rows, :cols],
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        tensors[f"{attn_root}.gate_proj.weight"],
        reference_state[f"{attn_root}.gate.weight"].float(),
        atol=0,
        rtol=0,
    )


def test_loss_ignores_minus_100_and_tensor_logits_to_keep():
    with deterministic_cpu(), torch.inference_mode():
        model = tiny_model(attn_implementation="eager")
        ids = torch.tensor([[1, 5, 7, 9, 11, 12], [2, 6, 8, 10, 13, 14]])
        labels = ids.clone()
        labels[0, 2] = -100
        labels[1, 0] = -100
        output = model(ids, labels=labels, use_cache=False)
        expected = F.cross_entropy(
            output.logits[:, :-1].reshape(-1, output.logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        torch.testing.assert_close(output.loss, expected, atol=1e-6, rtol=1e-6)

        keep = torch.tensor([1, 4])
        sliced = model(ids, logits_to_keep=keep, use_cache=False).logits
        full = model(ids, use_cache=False).logits
        torch.testing.assert_close(sliced, full[:, keep], atol=0, rtol=0)


def test_input_validation_requires_exactly_one_input_kind():
    model = tiny_model(attn_implementation="eager")
    ids = torch.tensor([[1, 5, 7]])
    embeds = model.get_input_embeddings()(ids)
    with pytest.raises(ValueError, match="exactly one"):
        model()
    with pytest.raises(ValueError, match="exactly one"):
        model(ids, inputs_embeds=embeds)


def test_router_and_sparse_selection_prefer_lower_indices_on_ties():
    from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import (
        GigaChat4TopkRouter,
        _sparse_select,
    )

    config = GigaChat4Config(
        **tiny_values(
            n_group=2,
            topk_group=1,
            n_routed_experts=4,
            num_experts_per_tok=2,
            routed_scaling_factor=2.5,
            norm_topk_prob=True,
        )
    )
    router = GigaChat4TopkRouter(config)
    router.weight.data.zero_()
    router.e_score_correction_bias.zero_()
    indices, weights = router(torch.zeros(1, 1, config.hidden_size))
    assert indices.tolist() == [[0, 1]]
    torch.testing.assert_close(
        weights, torch.tensor([[1.25, 1.25]]), atol=0, rtol=0
    )

    scores = torch.zeros(2, 2, 5)
    allowed = torch.ones(1, 1, 2, 5, dtype=torch.bool)
    selected = _sparse_select(scores, allowed, 3)
    assert selected[0, 0, 0].tolist() == [True, True, True, False, False]
    assert selected[0, 0, 1].tolist() == [True, True, True, False, False]


@pytest.mark.parametrize(
    "gating",
    [
        "gated_rmsnorm_sigmoid",
        "gated_rmsnorm_sigmoid_zero_centered",
        "gated_rmsnorm",
        "sigmoid_gate",
    ],
)
def test_linear_output_gating_variants(gating):
    from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import (
        GigaChat4GatedDeltaNet,
    )

    config = GigaChat4Config(**tiny_values(linear_gating_type=gating))
    layer = GigaChat4GatedDeltaNet(config, 0)
    torch.manual_seed(33)
    core = torch.randn(2, 3, 4, 4)
    gate = torch.randn(2, 3, 4, 4)
    if layer.norm is not None:
        layer.norm.weight.data.copy_(torch.randn(4))
    actual = layer._apply_output_gate(core, gate).reshape(2, 3, -1)
    flat = core.reshape(-1, 4)
    gated = gate.reshape(-1, 4)
    rms = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + 1e-6)
    if gating == "gated_rmsnorm_sigmoid":
        expected = rms * layer.norm.weight * torch.sigmoid(gated) * 2.0
    elif gating == "gated_rmsnorm_sigmoid_zero_centered":
        expected = rms * (1.0 + layer.norm.weight) * torch.sigmoid(gated) * 2.0
    elif gating == "gated_rmsnorm":
        expected = rms * layer.norm.weight * F.silu(gated)
    else:
        expected = flat * torch.sigmoid(2.0 * gated)
    torch.testing.assert_close(
        actual, expected.reshape(2, 3, -1), atol=1e-6, rtol=1e-6
    )


def test_masked_singleton_linear_input_is_suppressed():
    with deterministic_cpu(), torch.inference_mode():
        model = tiny_model(attn_implementation="eager")
        captured = []

        def record(module, args, output):
            del module, args
            captured.append(output[0] if isinstance(output, tuple) else output)

        hook = model.model.layers[0].self_attn.register_forward_hook(record)
        try:
            output = model(
                torch.tensor([[7]]),
                attention_mask=torch.zeros(1, 1, dtype=torch.long),
                use_cache=False,
            )
        finally:
            hook.remove()
        assert torch.isfinite(output.logits).all()
        assert torch.count_nonzero(captured[0]) == 0


@pytest.mark.parametrize(
    "layernorm_type,pre,post",
    [("pre", True, False), ("post", False, True), ("pre_post", True, True)],
)
def test_layernorm_modes_omit_unused_normalizations(layernorm_type, pre, post):
    with deterministic_cpu(), torch.inference_mode():
        config = GigaChat4Config(**tiny_values(layernorm_type=layernorm_type))
        model = GigaChat4ForCausalLM(config).eval()
        state = model.state_dict()
        for index in range(config.num_hidden_layers):
            prefix = f"model.layers.{index}"
            for name in ("input_layernorm", "post_attn_layernorm"):
                assert (f"{prefix}.{name}.weight" in state) is pre
            for name in ("post_self_attn_layernorm", "post_feedforward_layernorm"):
                assert (f"{prefix}.{name}.weight" in state) is post
        ids = torch.tensor([[1, 5, 7]])
        logits = model(ids, use_cache=False).logits
        assert torch.isfinite(logits).all()


@pytest.mark.parametrize("q_lora_rank", [None, 16])
def test_indexer_receives_direct_query_or_scaled_query_latent(q_lora_rank):
    with deterministic_cpu(), torch.inference_mode():
        config = GigaChat4Config(**tiny_values(q_lora_rank=q_lora_rank))
        model = GigaChat4ForCausalLM(config).eval()
        attn = model.model.layers[1].self_attn
        captured = {}

        def capture_branch(module, args, output):
            del module, args
            captured["branch"] = output

        def capture_index_input(module, args, kwargs):
            del module, kwargs
            captured["index_input"] = args[0]

        hooks = []
        if q_lora_rank is None:
            hooks.append(
                model.model.layers[1].input_layernorm.register_forward_hook(
                    capture_branch
                )
            )
            assert hasattr(attn, "q")
            assert not hasattr(attn, "q_a_proj")
        else:
            hooks.append(
                attn.q_a_layernorm.register_forward_hook(capture_branch)
            )
            assert hasattr(attn, "q_a_proj")
            assert not hasattr(attn, "q")
        hooks.append(
            attn.indexer.q.register_forward_pre_hook(
                capture_index_input, with_kwargs=True
            )
        )
        try:
            model(torch.tensor([[1, 5, 7, 9]]), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        expected = captured["branch"]
        if q_lora_rank is not None:
            expected = expected * (config.hidden_size / q_lora_rank) ** 0.5
        torch.testing.assert_close(
            captured["index_input"], expected, atol=1e-6, rtol=1e-6
        )


def test_mla_scaling_and_attention_gate_toggles():
    with deterministic_cpu(), torch.inference_mode():
        config = GigaChat4Config(
            **tiny_values(use_mla_scaling_factor=False, gated_attention=False)
        )
        model = GigaChat4ForCausalLM(config).eval()
        attn = model.model.layers[1].self_attn
        assert attn.alpha_q == 1.0
        assert attn.alpha_kv == 1.0
        assert not hasattr(attn, "gate")
        logits = model(torch.tensor([[1, 5, 7]]), use_cache=False).logits
        assert torch.isfinite(logits).all()


def test_swiglu_limit_and_shared_expert_sigmoid_gate():
    from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import (
        GigaChat4MLP,
        GigaChat4MoE,
    )

    with deterministic_cpu(), torch.inference_mode():
        torch.manual_seed(403)
        config = GigaChat4Config(
            **tiny_values(swiglu_limit=0.8, use_shared_expert_sigmoid=True)
        )
        mlp = GigaChat4MLP(config, intermediate_size=8)
        x = torch.randn(2, 3, config.hidden_size)
        gate = mlp.gate(x).clamp(max=0.8)
        up = mlp.up(x).clamp(-0.8, 0.8)
        expected_mlp = mlp.down(F.silu(gate) * up)
        torch.testing.assert_close(mlp(x), expected_mlp, atol=0, rtol=0)

        moe = GigaChat4MoE(config)
        moe.router.weight.data.normal_(0.0, config.initializer_range)
        moe.router.e_score_correction_bias.zero_()
        hidden = torch.randn(2, 3, config.hidden_size)
        indices, weights = moe.router(hidden)
        flat = hidden.reshape(-1, hidden.shape[-1])
        combined = torch.zeros_like(flat, dtype=torch.float32)
        weights = weights.to(torch.float32)
        for expert_index, expert in enumerate(moe.experts):
            token_indices, slot_indices = torch.where(indices == expert_index)
            if token_indices.numel() == 0:
                continue
            output = expert(flat[token_indices])
            combined.index_add_(
                0,
                token_indices,
                output.to(torch.float32)
                * weights[token_indices, slot_indices].unsqueeze(-1),
            )
        routed = combined.to(hidden.dtype).view_as(hidden)
        shared = moe.shared_experts(hidden)
        gate_values = moe.shared_expert_sigmoid(hidden).to(torch.float32)
        expected_shared = (
            shared.to(torch.float32) * torch.sigmoid(gate_values)
        ).to(shared.dtype)
        torch.testing.assert_close(
            moe(hidden), routed + expected_shared, atol=0, rtol=0
        )
