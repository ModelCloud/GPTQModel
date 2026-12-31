# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen gated-delta and full-attention packed decoder reference comparisons."""

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(scope="module", params=["next", "dense", "moe"])
def packed(request, tmp_path_factory):
    from transformers import (
        Qwen3_5ForCausalLM,
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeTextConfig,
        Qwen3_5TextConfig,
        Qwen3NextConfig,
        Qwen3NextForCausalLM,
    )

    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp(request.param)
    classes = {
        "next": (Qwen3NextConfig, Qwen3NextForCausalLM),
        "dense": (Qwen3_5TextConfig, Qwen3_5ForCausalLM),
        "moe": (Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM),
    }
    config_cls, model_cls = classes[request.param]
    options = {
        "vocab_size": 96,
        "hidden_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "full_attention", "linear_attention"],
        "pad_token_id": 0,
        "eos_token_id": 2,
        "rope_parameters": {"rope_type": "default", "rope_theta": 100000, "partial_rotary_factor": 0.5},
    }
    if request.param != "moe":
        options["intermediate_size"] = 96
    if request.param != "dense":
        options.update(
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=96
        )
    if request.param == "next":
        options["mlp_only_layers"] = [1]
    torch.manual_seed(321)
    config = config_cls(**options)
    reference = model_cls(config).half().eval()
    for layer in reference.model.layers:
        with torch.no_grad():
            layer.input_layernorm.weight.uniform_(-0.15, 0.15)
            if hasattr(layer, "self_attn"):
                layer.self_attn.q_norm.weight.uniform_(-0.1, 0.1)
    reference.save_pretrained(root / "source", save_original_format=False, max_shard_size="48KB")
    save_tokenizer(root / "source")
    _worker("convert" if request.param == "dense" else "convert_gptq_v2", root / "source", "cpu", root / "packed")
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_qwen_hybrid_gate_and_kv_cache(packed, tmp_path, device):
    compare_decoding(packed, tmp_path, device)


def test_qwen_hybrid_calibrated_gptq(packed, tmp_path):
    quantized = tmp_path / "calibrated"
    _worker("calibrate_gptq_v2", packed.parent / "source", "cpu", quantized)
    compare_decoding(quantized, tmp_path, "cpu")


@torch.inference_mode()
def test_qwen_hybrid_recurrent_history_is_bounded_after_radix_eviction(packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed)
    prompts = {"seed": [1, 11, 9], "live": [1, 11, *range(12, 37)], "evictor": [2, 3, 4]}

    def decode(capacity):
        dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=capacity)))
        logits = {}

        def capture(*, cache, **kwargs):
            result = model(cache=cache, **kwargs)
            for row, request in enumerate(cache.requests):
                key = tuple(request.tokens[:request.prompt_length]), request.position
                logits[key] = result.logits[row, -1].clone()
            return result

        dispatcher.forward = capture
        dispatcher.submit("seed", prompts["seed"], max_new_tokens=1)
        for _ in prompts["seed"]:
            dispatcher.step()
        shared = next(iter(dispatcher._prefix.values()), None)
        dispatcher.submit("live", prompts["live"], max_new_tokens=3)
        assert dispatcher.step() == []
        live = dispatcher._active["live"]
        assert live.position == (3 if capacity else 1)
        dispatcher.submit("evictor", prompts["evictor"], max_new_tokens=1)
        events = []
        for _ in range(33):
            events.extend(dispatcher.step())
        assert len(events) == 4 and not dispatcher._active
        assert len(live.pages) > 10
        # Earlier full-attention K/V pages stay resident, so dropping the
        # recurrent history cannot rely on discarding the whole page.
        assert all(page.layers for page in live.pages)
        assert not any(key[0] in {"conv", "recurrent"} for page in live.pages for key in page.layers)
        assert len(live.sequence_state) == 4
        assert all(not page.sequence_state for page in live.pages)
        if capacity:
            assert shared is live.pages[0] and not shared.indexed and not shared.sequence_state
            assert len(dispatcher._prefix) == capacity
            assert len(next(iter(dispatcher._prefix.values())).sequence_state) == 4
        return events, logits

    expected, replayed = decode(0)
    actual, reused = decode(1)
    assert actual == expected
    assert len(reused) + 2 == len(replayed)
    for key, scores in reused.items():
        torch.testing.assert_close(scores, replayed[key], rtol=0, atol=0)


@torch.inference_mode()
def test_qwen35_gated_delta_state_and_rotary_axes(tmp_path):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint, runtime_checkpoint_key_map

    torch.manual_seed(731)
    config = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=3,
        layer_types=["full_attention", "linear_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 161,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
        },
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    oracle = Qwen3_5ForCausalLM(config).eval()
    oracle.save_pretrained(tmp_path / "source")
    model = load_checkpoint(quantize_checkpoint(tmp_path / "source", tmp_path / "packed", group_size=16))

    names = runtime_checkpoint_key_map(model, oracle.state_dict())
    published = {runtime: source for source, runtime in names.items()}
    for name, projection in model.named_modules():
        if hasattr(projection, "qweight"):
            oracle.get_parameter(published[name + ".weight"]).copy_(projection(torch.eye(projection.in_features)).T)
    ids = torch.tensor([[0, 0, 3, 4, 5, 7], [1, 3, 9, 8, 6, 2]])
    padding = ids.ne(0)
    step = torch.arange(6).repeat(2, 1)
    axes = torch.stack([step, step * 2, step % 3, step // 3])
    reference = oracle(ids, attention_mask=padding, position_ids=axes, use_cache=False).logits
    actual = model(ids, attention_mask=padding, position_ids=axes).logits
    torch.testing.assert_close(actual[padding], reference[padding], atol=3e-5, rtol=1e-4)
    cache = None
    for start, end in ((0, 3), (3, 5), (5, 6)):
        out = model(
            ids[:, start:end],
            attention_mask=padding[:, :end],
            position_ids=axes[:, :, start:end],
            use_cache=True,
            cache=cache,
        )
        cache = out.cache
        visible = padding[:, start:end]
        torch.testing.assert_close(out.logits[visible], reference[:, start:end][visible], atol=3e-5, rtol=1e-4)
        assert cache.get_seq_length() == end
        assert cache.get_recurrent_state(1).shape == (2, 4, 8, 8)
        assert cache.get_conv_state(1).size(-1) == 3
        assert cache.kv[0][0].size(-2) == end


@pytest.mark.parametrize("router_key", ["router", "gate"])
@torch.inference_mode()
def test_qwen3_next_prepacked_awq_router(tmp_path, router_key):
    from safetensors.torch import save_file
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.awq import dequantize_gemm
    from gptqmodel_torch.awq_quantize import quantize_awq_weight
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    config = Qwen3NextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=32,
    )
    torch.manual_seed(823)
    source, exported, prepacked = tmp_path / "source", tmp_path / "export", tmp_path / "prepacked"
    Qwen3NextForCausalLM(config).save_pretrained(source)
    quantize_checkpoint(source, exported, group_size=16)
    state = dict(checkpoint_tensors(exported))
    prefix = "model.layers.1.mlp.router."
    tensors = quantize_awq_weight(state.pop(prefix + "weight"), group_size=16)
    state.update({f"model.layers.1.mlp.{router_key}.{name}": value for name, value in tensors.items()})
    prepacked.mkdir()
    save_file(state, prepacked / "model.safetensors")
    (prepacked / "config.json").write_bytes((exported / "config.json").read_bytes())
    reference = load_checkpoint(exported)
    reference.model.layers[1].mlp.router.weight.copy_(
        dequantize_gemm(tensors["qweight"], tensors["qzeros"], tensors["scales"], 4, 16).T
    )
    model = load_checkpoint(prepacked)
    assert isinstance(model.model.layers[0].mlp.router, torch.nn.Linear)
    assert hasattr(model.model.layers[1].mlp.router, "qweight")
    ids = torch.tensor([[1, 7, 4, 14, 8]])
    torch.testing.assert_close(model(ids).logits, reference(ids).logits)
