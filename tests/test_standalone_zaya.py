# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ZAYA1 CCA history, delayed values, and evolving router across packed cache paths."""

import hashlib
import json
import subprocess
import sys
from collections import defaultdict

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies, convert_sharded


@pytest.fixture(scope="module", params=["gemm", "gptq_v2"])
def checkpoint(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("zaya")
    source = root / "source"
    torch.manual_seed(173)
    config = AutoConfig.for_model(
        "zaya", hidden_size=64, vocab_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, router_hidden_size=32, moe_intermediate_size=32, num_experts=4,
        layer_types=["hybrid_sliding", "hybrid"], sliding_window=4, cca_time0=3, cca_time1=2,
        attention_bias=True, lm_head_bias=True,
    )
    dense = AutoModelForCausalLM.from_config(config).half().eval()
    with torch.no_grad():
        for name, parameter in dense.named_parameters():
            if name.endswith("qk_norm.temp"):
                parameter.uniform_(0.8, 1.3)
            if name.endswith(("_scale", "layernorm.weight")):
                parameter.uniform_(0.7, 1.2)
        # Skip the first expert computation, preserve its router state, and
        # route the next layer through a nonzero expert branch.
        dense.model.layers[0].mlp.gate.balancing_biases[-1] = 0.5
        dense.model.layers[1].mlp.gate.balancing_biases[1] = 0.5
    dense.save_pretrained(source, max_shard_size="16KB")
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0", pad_token="0", bos_token="2", eos_token="1",
    ).save_pretrained(source)
    mode = "convert" if request.param == "gemm" else "convert_gptq_v2"
    return convert_sharded(source, root / "packed", mode)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_zaya_mixed_cache_and_router_parity(checkpoint, device, tmp_path):
    results = {}
    for mode in ("reference", "standalone"):
        out = tmp_path / f"{mode}.safetensors"
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_zaya", mode, str(checkpoint), device, str(out)],
            check=True, timeout=180,
        )
        results[mode] = load_file(out)
    for name, tensor in results["standalone"].items():
        torch.testing.assert_close(tensor, results["reference"][name], atol=2e-3, rtol=2e-3, msg=lambda msg: f"{name}: {msg}")


@pytest.mark.parametrize(
    "width, heads, experts, depth, expected_count, digest",
    [
        # Canonical runtime layout (`fused_qkv.q`, `mlp.experts.N.down`, ...)
        # after the #7759 vocabulary sweep.
        (2048, 8, 16, 40, 2120, "7663ec4c038bc09c9c73e968eafc12b62e45bb4cc3b497ba056d9d1a8c5ac786"),
        (4096, 16, 24, 60, 4620, "474c32cc0571c13d3a1a8c06d5425bbda6fa2fd6e3bbb481c72b74c1d858a954"),
    ],
)
def test_zaya_released_projection_inventory(width, heads, experts, depth, expected_count, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.zaya import StandaloneZaya

    config = {
        "model_type": "zaya", "hidden_size": width, "num_attention_heads": heads, "num_experts": experts,
        "num_hidden_layers": depth, "moe_intermediate_size": width,
        "quantization_config": {"bits": 4, "group_size": 128, "quant_method": "awq", "version": "gemm"},
    }
    with torch.device("meta"):
        model = StandaloneZaya(config)
    shapes, packed = _source_shapes(model)
    del shapes["lm_head.weight"]
    shapes = {
        key.replace(".post_attn_residual_scale.", ".post_attention_residual_scale.")
        .replace(".post_attn_layernorm.", ".post_attention_layernorm."): shape
        for key, shape in shapes.items()
    }
    assert len(packed) == expected_count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


def test_zaya_legacy_lists_override_nominal_depth_and_move_residuals(tmp_path):
    from gptqmodel_torch.checkpoint import _checkpoint_index
    from gptqmodel_torch.zaya import StandaloneZaya

    config = {
        "model_type": "zaya", "vocab_size": 96, "hidden_size": 64, "num_hidden_layers": 6, "num_attention_heads": 8,
        "cca": True, "zaya_use_mod": True, "zaya_use_eda": True, "zaya_layers": ["a", 4, "a", 4],
        "cca_num_q_heads": [4, 0, 4, 0], "num_query_groups_list": [2, 0, 2, 0],
        "ffn_hidden_size_list": [0, 64, 0, 64], "zaya_mlp_expansion": [0, 32, 0, 32],
        "moe_router_topk": 1, "norm_epsilon": 1e-5, "swa_layers": [4, 0, 0, 0], "rope_theta": 10000,
        "kv_channels": 16, "residual_in_fp32": False,
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq", "version": "gemm"},
    }
    with torch.device("meta"):
        model = StandaloneZaya(config)
    assert model.config["layers_hidden"] == 2
    assert model.config["attn_heads"] == 4
    assert model.layer_windows == (5, None)
    assert not model.residual_in_fp32

    fused = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
    save_file({
        "model.layers.0.res_scale.hidden_states_scale": torch.full((64,), 1.0),
        "model.layers.1.res_scale.hidden_states_scale": torch.full((64,), 2.0),
        "model.layers.2.res_scale.hidden_states_scale": torch.full((64,), 3.0),
        "model.res_scale.hidden_states_scale": torch.full((64,), 4.0),
        "model.layers.1.zaya_block.experts.local_experts.0.linear_fc1.weight": fused,
    }, tmp_path / "model.safetensors")
    refs = model.normalize_checkpoint_index(_checkpoint_index(tmp_path)).refs
    keys = (
        "model.input_hidden_states_scale",
        "model.layers.0.post_attn_residual_scale.hidden_states_scale",
        "model.layers.0.post_mlp_residual_scale.hidden_states_scale",
        "model.layers.1.post_mlp_residual_scale.hidden_states_scale",
    )
    for value, key in enumerate(keys, start=1):
        torch.testing.assert_close(refs[key].load(), torch.full((64,), float(value)), atol=0, rtol=0)
    for i, part in enumerate(("gate", "up")):
        key = f"model.layers.0.mlp.experts.0.{part}_proj.weight"
        torch.testing.assert_close(refs[key].load(), fused.chunk(2)[i], atol=0, rtol=0)


def test_zaya_bfloat16_temperature_is_independent_of_query_chunk():
    from gptqmodel_torch.zaya import _QKTemperature

    rng = torch.Generator().manual_seed(136)
    query, keys = (torch.randn(1, 17, heads, 128, generator=rng).bfloat16() for heads in (8, 2))
    norm = _QKTemperature(128, 2).bfloat16()
    with torch.no_grad():
        norm.temp.copy_(torch.tensor([0.75, 1.25]))
        whole = norm(query, keys)
        sizes = (5, 1, 3, 4, 4)
        chunks = [norm(q, k) for q, k in zip(query.split(sizes, 1), keys.split(sizes, 1), strict=True)]
    for expected, parts in zip(whole, zip(*chunks, strict=True), strict=True):
        torch.testing.assert_close(torch.cat(parts, dim=1), expected, rtol=0, atol=0)


def _compare_dispatch(model, ids):
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=5)))
    a = ids[0, :8].tolist()
    prompts = {"first": a, "other": [*a[:4], 21, 19, 22]}
    recorded, observed = {}, defaultdict(list)

    def observe(input_ids, attention_mask, cache, use_cache):
        actual = model(input_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache)
        for row, request in enumerate(cache.requests):
            expected = model(ids.new_tensor([request.tokens[:request.position + 1]])).logits[0, -1]
            torch.testing.assert_close(actual.logits[row, -1], expected, atol=2e-3, rtol=2e-3)
            for layer in range(2):
                assert cache.get_conv_state(layer).size(-1) == 3
                assert cache.get_recurrent_state(layer).shape[-1] == 16
            name = next(name for name, req in dispatcher._active.items() if req is request)
            recorded.setdefault(name, request.position)
        return actual

    dispatcher.forward = observe
    dispatcher.submit("first", a, max_new_tokens=2)
    for _ in range(4):
        dispatcher.step()
    dispatcher.submit("other", prompts["other"], max_new_tokens=2)
    for _ in range(10):
        for name, token, _ in dispatcher.step():
            observed[name].append(token)
    assert recorded["first"] == 0 and recorded["other"] == 4
    for name, prefix in prompts.items():
        tokens = ids.new_tensor([prefix])
        for _ in range(2):
            tokens = torch.cat((tokens, model(tokens).logits[:, -1].argmax(-1, keepdim=True)), dim=1)
        assert tokens[0, -2:].tolist() == observed[name]


@torch.inference_mode()
def _worker(mode, checkpoint, device, output):
    torch.set_num_threads(1)
    if mode == "reference":
        from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn

        model = GPTQModel.load(
            checkpoint, backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=SDPAttn(),
        ).model.eval()
    else:
        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(checkpoint, device=device, dtype=torch.float16)

    ids = torch.tensor([[3, 9, 15, 25, 4, 12, 18, 32, 11, 41, 14, 6]], device=device)
    if mode == "standalone":
        _compare_dispatch(model, ids)
    padded = ids.repeat(2, 1)
    padded[0, :3] = 0
    padded[1, 6:8] = 0
    keep = padded.ne(0)
    first = model(padded[:, :5], attention_mask=keep[:, :5], use_cache=True)
    middle = model(padded[:, 5:10], attention_mask=keep[:, :10], cache=first.cache, use_cache=True)
    tail = model(padded[:, 10:], attention_mask=keep, cache=middle.cache, use_cache=True)
    outputs = {
        "prefill": model(ids, use_cache=False).logits,
        "padded": model(padded, attention_mask=keep, use_cache=False).logits[keep],
        "append": torch.cat((first.logits, middle.logits, tail.logits), dim=1)[keep],
    }
    if mode == "standalone":
        torch.testing.assert_close(outputs["append"], outputs["padded"], atol=2e-3, rtol=2e-3)
        assert tail.cache.layers[0][0].size(2) == 3
        assert tail.cache.layers[1][0].size(2) == ids.size(1)
        for index in range(2):
            delayed = tail.cache.get_recurrent_state(index)
            assert delayed.untyped_storage().nbytes() == delayed.numel() * delayed.element_size()
    save_file({name: tensor.float().cpu().contiguous() for name, tensor in outputs.items()}, output)


def test_standalone_zaya_router_initializes_skip_expert_bias_to_minus_one():
    from gptqmodel_torch.zaya import StandaloneZaya

    model = StandaloneZaya({
        "model_type": "zaya", "vocab_size": 96, "hidden_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "layer_types": ["hybrid_sliding", "hybrid"], "sliding_window": 4,
        "experts": 4, "experts_per_token": 1, "moe_intermediate_size": 32,
        "router_hidden_size": 32, "cca_time0": 2, "cca_time1": 2, "residual_in_fp32": False,
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq", "version": "gemm"},
    })
    for layer in model.model.layers:
        assert layer.mlp.router.balancing_biases.tolist() == [0.0, 0.0, 0.0, 0.0, -1.0]


if __name__ == "__main__":
    _worker(*sys.argv[1:])
