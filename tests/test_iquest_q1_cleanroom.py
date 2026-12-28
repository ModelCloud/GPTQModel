# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Behavioral checks for the clean-room IQuest-Q1 port."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.iquest_q1 import (
    IQuestQ1Config,
    IQuestQ1ForCausalLM,
)


ROOT = Path(__file__).parent / "fixtures" / "cleanroom" / "iquest_q1"


def _copy_checkpoint(directory: Path) -> Path:
    directory.mkdir(parents=True)
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        shutil.copyfile(ROOT / name, directory / name)
    shutil.copyfile(ROOT / "weights.safetensors", directory / "model.safetensors")
    return directory


def _load_port(directory: Path, *, device: str | torch.device = "cpu"):
    model = MODEL_MAP["iquest_q1"].loader.load(
        directory,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    return model.eval().to(device)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    # Keep model files in a persistent workspace instead of shared temporary storage.
    workspace = Path(__file__).resolve().parents[1] / ".pytest-artifacts"
    workspace.mkdir(exist_ok=True)
    path = workspace / f"iquest_q1_cleanroom_{id(tmp_path_factory)}"
    try:
        yield _copy_checkpoint(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_config_defaults_and_derived_layer_types():
    config = IQuestQ1Config()
    assert config.model_type == "iquest_q1"
    assert config.architectures == ["IQuestQ1ForCausalLM"]
    assert config.vocab_size == 160000
    assert config.hidden_size == 3072
    assert config.intermediate_size == 1536
    assert config.dense_intermediate_size == 12288
    assert config.num_hidden_layers == 88
    assert config.num_attention_heads == 48
    assert config.num_key_value_heads == 8
    assert config.head_dim == 128
    assert config.num_experts == 256
    assert config.num_experts_per_tok == 8
    assert config.mlp_only_layers == [0]
    assert config.layer_types == (
        ["full_attention"]
        + ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention"] * 21
        + ["full_attention", "full_attention", "full_attention"]
    )
    assert len(config.layer_types) == config.layers_hidden == 88
    assert config.vocab == 160000
    assert config.attention_heads == 48
    assert config.key_value_heads == 8
    assert config.experts == 256
    assert config.experts_per_token == 8
    assert config.expert_width == 1536
    assert config.moe_router_dtype == "float32"
    assert config.rope_parameters == {
        "full_attention": {
            "rope_type": "default",
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
        },
        "sliding_attention": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    }


def test_config_normalization_and_validation():
    config = IQuestQ1Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=8,
        dense_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        use_hybrid_layers=False,
        rotary_dim=None,
        rope_scaling={"type": "default", "rope_theta": 500000},
        moe_router_dtype="bf16",
    )
    assert config.layer_types == ["full_attention", "full_attention"]
    assert config.rotary_dim == 8
    assert config.rope_parameters["full_attention"]["partial_rotary_factor"] == 1.0
    assert config.rope_parameters["full_attention"]["rope_theta"] == 500000.0
    assert config.moe_router_dtype == "bfloat16"

    config = IQuestQ1Config(
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=4,
        num_experts_per_tok=2,
        use_sliding_window=False,
    )
    assert config.sliding_window is None
    assert config.layer_types == ["full_attention"] * 3

    bad_kwargs = [
        {"hidden_size": 0},
        {"num_hidden_layers": 0},
        {"num_attention_heads": 3, "num_key_value_heads": 2},
        {"num_experts": 8, "num_experts_per_tok": 9},
        {"rotary_dim": 31},
        {"rotary_dim": 130},
        {"hidden_act": "gelu"},
        {"attention_bias": True},
        {"moe_router_dtype": "float64"},
        {"use_hybrid_layers": "yes"},
        {"enable_sink_attention": 1},
        {"mlp_only_layers": [88]},
        {"no_rope_layers": [-1]},
        {"rope_scaling": {"type": "yarn"}},
        {"attn_out_scale": 0.0},
        {"softmax_scale": float("nan")},
        {"num_hidden_layers": 2, "first_layers_types": ["full_attention", "full_attention"]},
    ]
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            IQuestQ1Config(**kwargs)


def test_config_round_trip_preserves_metadata():
    payload = json.loads((ROOT / "config.json").read_text())
    payload["transformers_version"] = "4.57.1"
    payload["trust_remote_code"] = True
    config = IQuestQ1Config(**payload)
    round_tripped = IQuestQ1Config.from_dict(config.to_dict())
    assert round_tripped.to_dict() == config.to_dict()
    assert round_tripped.trust_remote_code is True
    assert round_tripped.transformers_version == "4.57.1"


def test_unsupported_over_encoding_rejected_at_model_construction():
    config = IQuestQ1Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=8,
        dense_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        rotary_dim=None,
        use_hybrid_layers=False,
        use_over_encoding=True,
    )
    with pytest.raises(NotImplementedError):
        IQuestQ1ForCausalLM(config)


def test_tokenizer_cases_use_released_assets():
    loader = MODEL_MAP["iquest_q1"].loader
    tokenizer = loader.load_tokenizer(str(ROOT))
    cases = json.loads((ROOT / "tokenizer_cases.json").read_text())
    assert tokenizer.__class__.__name__ == "IQuestQ1Tokenizer"
    assert str(tokenizer.eos_token) == "<|iquest_end|>"
    assert str(tokenizer.pad_token) == "<|iquest_end|>"
    assert tokenizer.bos_token is None
    assert tokenizer.unk_token is None
    assert tokenizer.padding_side == "left"
    assert tokenizer.model_max_length == 524288
    assert tokenizer.add_bos_token is False
    assert tokenizer.add_eos_token is False
    assert list(tokenizer.extra_special_tokens) == cases["additional_special_tokens"]
    assert tokenizer.chat_template is not None

    for case in cases["encoding_cases"]:
        ids = tokenizer.encode(case["text"], add_special_tokens=True)
        assert ids == case["input_ids"], case["text"]
        ids = tokenizer.encode(case["text"], add_special_tokens=False)
        assert ids == case["add_special_tokens_false_input_ids"], case["text"]
        assert tokenizer.decode(ids) == case["decoded"], case["text"]

    for case in cases["chat_cases"]:
        rendered = tokenizer.apply_chat_template(
            case["messages"],
            tools=case.get("tools"),
            tokenize=False,
            **case["kwargs"],
        )
        assert rendered == case["rendered"], case["name"]
        kwargs = dict(case["kwargs"])
        expected_mask = case.get("assistant_masks")
        if expected_mask is not None:
            result = tokenizer.apply_chat_template(
                case["messages"],
                tools=case.get("tools"),
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                **kwargs,
            )
            assert result["input_ids"] == case["input_ids"], case["name"]
            assert result["attention_mask"] == case["attention_mask"], case["name"]
            assert result["assistant_masks"] == expected_mask, case["name"]
        else:
            result = tokenizer.apply_chat_template(
                case["messages"],
                tools=case.get("tools"),
                tokenize=True,
                return_dict=True,
                **kwargs,
            )
            assert result["input_ids"] == case["input_ids"], case["name"]
            assert result["attention_mask"] == case["attention_mask"], case["name"]

    for case in cases["error_cases"]:
        with pytest.raises(Exception) as caught:
            tokenizer.apply_chat_template(
                case["messages"],
                tools=case.get("tools"),
                tokenize=False,
                **case.get("kwargs", {}),
            )
        assert type(caught.value).__name__ == case["exception_type"]
        assert str(caught.value) == case["message"]


def _tolerance(key: str):
    if key.endswith("attention_mask") or key.endswith("router_topk_ids"):
        return {"atol": 0.0, "rtol": 0.0}
    if key.endswith("attention_scores") or key.endswith("attention_sink_logits") or key.endswith("attention_lse"):
        return {"atol": 0.05, "rtol": 0.02}
    if (
        key.endswith("attention_weights")
        or key.endswith("attention_phi")
        or key.endswith("_reconstructed_fp32")
    ):
        return {"atol": 0.02, "rtol": 0.02}
    if key.endswith("router_logits") or key.endswith("moe_router_gating_output"):
        return {"atol": 0.05, "rtol": 0.02}
    if key.endswith("router_topk_weights"):
        return {"atol": 0.02, "rtol": 0.02}
    if key.startswith("model/final_logits"):
        return {"atol": 0.125, "rtol": 0.03}
    if key.endswith("sink_key"):
        return {"atol": 0.0, "rtol": 0.0}
    return {"atol": 0.03125, "rtol": 0.02}


def test_prefill_fixture_replay(checkpoint):
    if not torch.cuda.is_available():
        pytest.skip("BF16 prefill fixture requires CUDA")
    model = _load_port(checkpoint, device="cuda")
    inputs = load_file(ROOT / "inputs.safetensors")
    expected = load_file(ROOT / "expected.safetensors")
    diagnostics = {}
    with torch.inference_mode():
        out = model(
            input_ids=inputs["input_ids"].to("cuda"),
            attention_mask=inputs["attention_mask"].to("cuda"),
            position_ids=inputs["positions"].to("cuda"),
            use_cache=False,
            diagnostics=diagnostics,
        )
    assert out.logits.shape == (1, 5, 64)
    assert out.logits.dtype == torch.float32
    assert out.logits[:, -1].argmax(-1).item() == 47
    assert set(diagnostics) == set(expected)
    for key, target in expected.items():
        actual = diagnostics[key]
        assert isinstance(actual, torch.Tensor), key
        actual_cpu = actual.detach().to("cpu")
        assert actual_cpu.shape == target.shape, key
        assert actual_cpu.dtype == target.dtype, key
        if key.endswith("attention_mask") or key.endswith("router_topk_ids"):
            assert torch.equal(actual_cpu, target), key
        elif key.endswith("sink_key"):
            assert torch.equal(actual_cpu, target), key
        else:
            tol = _tolerance(key)
            torch.testing.assert_close(actual_cpu, target, **tol, equal_nan=False, msg=key)


def test_attention_mask_and_cache_contract(checkpoint):
    model = _load_port(checkpoint)
    prefix = torch.tensor([[3, 4, 5, 6]])
    prefix_positions = torch.arange(4)[None]
    next_id = torch.tensor([[7]])
    next_position = torch.tensor([[4]])
    full_ids = torch.tensor([[3, 4, 5, 6, 7]])
    full_positions = torch.arange(5)[None]
    with torch.inference_mode():
        uncached = model(
            input_ids=full_ids, position_ids=full_positions, use_cache=False
        ).logits
        cache = model(
            input_ids=prefix,
            position_ids=prefix_positions,
            use_cache=True,
        ).cache
        assert cache.get_seq_length() == 4
        cached = model(
            input_ids=next_id,
            position_ids=next_position,
            use_cache=True,
            cache=cache,
        ).logits
        assert cache.get_seq_length() == 5
        cache.crop(-1)
        assert cache.get_seq_length() == 4
        cache.batch_repeat_interleave(2)
        assert cache.get_seq_length() > 0
        cache.batch_select_indices(torch.tensor([0]))
        assert cache.get_seq_length() > 0
        cache.reset()
        assert cache.get_seq_length() == 0
    assert uncached.shape == (1, 5, 64)
    assert cached.shape == (1, 1, 64)
    torch.testing.assert_close(
        cached[:, -1], uncached[:, -1], atol=0.03125, rtol=0.02
    )


def test_fully_masked_attention_is_finite(checkpoint):
    model = _load_port(checkpoint)
    ids = torch.tensor([[3, 4]])
    mask = torch.zeros(1, 2, dtype=torch.long)
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    assert torch.isfinite(out.logits).all()


def test_disabled_sliding_window_uses_full_attention():
    config = json.loads((ROOT / "config.json").read_text()) | {"use_sliding_window": False}
    model = IQuestQ1ForCausalLM(IQuestQ1Config(**config)).eval()
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.inference_mode():
        output = model(ids, use_cache=False, output_attentions=True)
    assert (output.attentions[2][..., -1, 0] > 0).all()


def test_configured_embed_scale_and_router_dtype():
    from gptqmodel_torch.iquest_q1 import StandaloneIQuestQ1

    config = json.loads((ROOT / "config.json").read_text()) | {
        "embed_scale": 2.0,
        "moe_router_dtype": "bf16",
    }
    model = IQuestQ1ForCausalLM(IQuestQ1Config(**config)).eval()
    standalone = StandaloneIQuestQ1(config)
    ids = torch.tensor([[3, 4]])
    with torch.inference_mode():
        expected = model(inputs_embeds=model.get_input_embeddings()(ids) * 2, use_cache=False)
        actual = model(ids, use_cache=False, output_router_logits=True)
        torch.testing.assert_close(actual.logits, expected.logits)
        assert actual.router_logits[0].dtype == torch.bfloat16
        torch.testing.assert_close(standalone.embed(ids), standalone.token_embedding(ids) * 2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an accelerator",
))])
@pytest.mark.parametrize("offset", [0, -2, 10])
def test_dynamic_cache_continuation_past_sliding_window(checkpoint, offset, device):
    from gptqmodel.models.ports.runtime import DynamicCache

    model = _load_port(checkpoint, device=device)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]], device=device)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1]], device=device)
    positions = (torch.arange(ids.shape[1], device=device)[None] + offset).clamp_min(0)
    cache = DynamicCache(config=model.config)
    with torch.inference_mode():
        expected = model(ids, position_ids=positions, attention_mask=mask, use_cache=False).logits[:, -1:]
        model(
            ids[:, :-1], position_ids=positions[:, :-1], attention_mask=mask[:, :-1],
            cache=cache, use_cache=True,
        )
        actual = model(
            ids[:, -1:], position_ids=positions[:, -1:], attention_mask=mask, cache=cache, use_cache=True,
        ).logits
    torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.02)


def test_cache_reuse_after_cropping_to_empty(checkpoint):
    model = _load_port(checkpoint)
    ids = torch.tensor([[3, 4]])
    with torch.inference_mode():
        cache = model(ids, use_cache=True).cache
        cache.crop(-ids.size(1))
        cache.batch_repeat_interleave(2)
        actual = model(ids.repeat(2, 1), cache=cache, use_cache=True).logits
        expected = model(ids.repeat(2, 1), use_cache=False).logits
    torch.testing.assert_close(actual, expected)


def test_logits_to_keep_slices_before_projection(checkpoint):
    model = _load_port(checkpoint)
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits[:, -1:]
        original_head = model.get_output_embeddings()
        projected_lengths = []

        class RecordingHead(torch.nn.Module):
            def forward(self, hidden_states):
                projected_lengths.append(hidden_states.size(1))
                return torch.nn.functional.linear(
                    hidden_states.float(), original_head.weight.float()
                )

        model.set_output_embeddings(RecordingHead())
        actual = model(ids, use_cache=False, logits_to_keep=1).logits
    assert projected_lengths == [1]
    torch.testing.assert_close(actual, expected)


def test_tokenizer_does_not_register_a_global_filter():
    from tokenicer.compat.runtime.chat_templates import compile_jinja_template

    tokenizer = MODEL_MAP["iquest_q1"].loader.load_tokenizer(str(ROOT))
    cases = json.loads((ROOT / "tokenizer_cases.json").read_text())["chat_cases"]
    case = next(
        case for case in cases
        if any(
            isinstance(call.get("function", call).get("arguments"), str)
            for message in case["messages"]
            for call in message.get("tool_calls", [])
        )
    )
    assert tokenizer.apply_chat_template(
        case["messages"], case["tools"], tokenize=False, **case["kwargs"]
    ) == case["rendered"]
    assert "fromjson" not in compile_jinja_template(tokenizer.chat_template).environment.filters
    assert tokenizer.apply_chat_template(
        [case["messages"], case["messages"]], case["tools"], tokenize=False, **case["kwargs"]
    ) == [case["rendered"], case["rendered"]]
    assert tokenizer.apply_chat_template(
        case["messages"], None, None, "{{ messages[0].role }}", tokenize=False
    ) == case["messages"][0]["role"]


def test_tiled_attention_matches_diagnostic_forward(checkpoint, monkeypatch):
    from gptqmodel_torch import iquest_q1_attention

    model = _load_port(checkpoint)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]])
    mask = torch.ones((1, 2, 7, 7), dtype=torch.bool)
    mask[:, :, 1, :] = False
    mask[:, 0, :, 0] = False
    with torch.inference_mode():
        expected = model(ids, attention_mask=mask, use_cache=False, output_attentions=True).logits
        monkeypatch.setattr(iquest_q1_attention, "_SCORE_TILE_ELEMENTS", 28)
        actual = model(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.02)


@pytest.mark.parametrize("cache_implementation", [None, "offloaded"])
def test_generation_fixture_matches_expected_tokens(checkpoint, cache_implementation):
    if not torch.cuda.is_available():
        pytest.skip("BF16 generation fixture requires CUDA")
    model = _load_port(checkpoint, device="cuda")
    ids = torch.tensor([[3, 4, 5, 6, 7]], device="cuda")
    generated = model.generate(
        input_ids=ids,
        max_new_tokens=4,
        do_sample=False,
        use_cache=True,
        cache_implementation=cache_implementation,
        pad_token_id=0,
        eos_token_id=0,
    )
    assert generated[0, ids.shape[1]:].tolist() == [47, 47, 47, 36]


def test_cached_rotary_across_devices(checkpoint):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two accelerator devices")
    from gptqmodel.weight_loader.hooks import AlignDevicesHook, add_hook_to_module

    model = _load_port(checkpoint, device="cuda:0")
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9]], device="cuda:0")
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits[:, -1:]
        layer = model.model.layers[1]
        add_hook_to_module(
            layer, AlignDevicesHook(execution_device="cuda:1", io_same_device=True, place_submodules=True)
        )
        add_hook_to_module(
            model.get_output_embeddings(), AlignDevicesHook(execution_device="cuda:1", io_same_device=True)
        )
        cache = model(ids[:, :-1], use_cache=True).cache
        assert cache.key_positions[1].device == torch.device("cuda:1")
        actual = model(ids[:, -1:], cache=cache, use_cache=True).logits
    torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.02)


def test_direct_generation_defaults():
    config = IQuestQ1Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=8,
        dense_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        rotary_dim=None,
        use_hybrid_layers=False,
    )
    model = IQuestQ1ForCausalLM(config)
    generation = model.generation_config
    assert generation.do_sample is True
    assert generation.eos_token_id == [0]
    assert generation.pad_token_id == 0
    assert generation.top_k == 20
    assert generation.top_p == 0.95
    assert generation.temperature == 1.0
    assert generation.max_new_tokens is None
    assert generation.repetition_penalty is None
    assert generation.min_p is None
