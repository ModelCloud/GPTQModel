# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Spark packed decoding and mixed-window paged parity."""

import json

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights


@pytest.fixture(scope="module", params=("gemm", "gptq_v2", "calibrated"))
def spark_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.spark2_5.configuration_spark import Spark2_5Config
    from gptqmodel.models.ports.spark2_5.modeling_spark import Spark2_5ForCausalLM
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    config = Spark2_5Config(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, headwise_attn_output_gate=True, sliding_window=4,
        layer_types=["sliding_attention", "full_attention"], tie_word_embeddings=True,
        rope_parameters={"sliding_attention": {"rope_theta": 10000}, "full_attention": {
            "partial_rotary_factor": 0.5, "rope_theta": 5000000,
        }},
    )
    config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(172)
        oracle = Spark2_5ForCausalLM(config).eval()
        for name, weight in oracle.named_parameters():
            if "norm" not in name:
                weight.normal_(std=0.15)
    source = tmp_path_factory.mktemp("spark-checkpoint")
    state = oracle.state_dict()
    legacy = {
        name.replace(".self_attn.fused_qkv.", ".self_attn.q_k_v_proj."): value
        for name, value in state.items() if name != "lm_head.weight"
    }
    save_file(legacy, source / "model.safetensors")
    (source / "config.json").write_text(json.dumps(config.to_dict() | {"architectures": ["Spark2_5ForCausalLM"]}))
    restored = Spark2_5ForCausalLM.load(source)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)

    packed = source / "packed"
    mode = request.param
    kind = "gptq_v2" if mode == "calibrated" else mode
    options = {"calibration_data": [list(range(2, 19)), list(range(16, 33))], "desc_act": True} if (
        mode == "calibrated"
    ) else {}
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=kind, **options)
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 10
    assert "model.layers.0.self_attn.fused_qkv.qweight" in tensors
    assert not any(".self_attn.q_k_v_proj." in name for name in tensors)
    for name in state:
        if name.endswith(".g_proj.weight"):
            assert torch.equal(state[name], tensors[name])
    if mode == "calibrated":
        assert not torch.equal(tensors["model.layers.0.self_attn.fused_qkv.g_idx"], torch.arange(32) // 16)
    dense = unpack_weights(tensors, kind, 16, torch.float32)
    dense["lm_head.weight"] = dense["model.embedding.weight"]
    oracle.load_state_dict(dense, strict=True)
    return packed, oracle


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required",
))])
@torch.inference_mode()
def test_mixed_windows_prefill_append_and_continuous_dispatch(spark_checkpoint, device):
    from gptqmodel_torch import load_checkpoint

    path, oracle = spark_checkpoint
    oracle.to(device)
    model = load_checkpoint(path, device=device, dtype=torch.float32)
    for decoder in (model, oracle):
        projection = decoder.model.layers[0].self_attn.fused_qkv
        assert projection.node_name == "fused_qkv"
        assert projection.node_path == ".text.layer.0.self_attn.fused_qkv"
    assert model.lm_head.weight is model.model.embedding.weight
    first, second = list(range(4, 15)), list(range(4, 18))
    expected = {}
    for key, prompt in enumerate((first, second)):
        ids = torch.tensor([prompt], device=device)
        dense = oracle(ids, use_cache=False).logits
        before = model(ids[:, :-3], use_cache=True)
        after = model(ids[:, -3:], cache=before.cache, use_cache=True)
        torch.testing.assert_close(before.logits, dense[:, :-3], atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(after.logits, dense[:, -3:], atol=5e-5, rtol=5e-5)
        tokens = []
        for _ in range(5):
            full = oracle(ids, use_cache=False).logits[:, -1:]
            torch.testing.assert_close(after.logits[:, -1:], full, atol=5e-5, rtol=5e-5)
            token = full.argmax(-1)
            tokens.append(token.item())
            ids = torch.cat((ids, token), dim=1)
            after = model(token, cache=after.cache, use_cache=True)
        expected[key] = tokens
    scheduler = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    scheduler.submit("warm", first, max_new_tokens=1)
    while not scheduler.step():
        pass
    assert len(scheduler._prefix) >= 4
    for key, prompt in enumerate((first, second)):
        scheduler.submit(key, prompt, max_new_tokens=5)
    actual = {key: [] for key in expected}
    for _ in range(len(second) + 4):
        for key, token, done in scheduler.step():
            actual[key].append(token)
            assert done == (len(actual[key]) == 5)
    assert actual == expected
