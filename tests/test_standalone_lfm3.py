# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify both LFM3 rotary layouts with packed weights and request-local hybrid state."""

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_falcon_h1 import compare_hybrid_checkpoint
from tests.test_standalone_llama import _PROMPTS, convert_sharded


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"], ids=["awq", "calibrated_gptq"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.native.lfm3.configuration_lfm3 import Lfm3Config
    from gptqmodel.models.ports.native.lfm3.modeling_lfm3 import Lfm3ForCausalLM
    from tests.test_lfm3_local_port import tiny_config
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("lfm3")
    source = root / "dense"
    config = tiny_config(
        vocab_size=96, hidden_size=64, intermediate_size=128, head_dim=16,
        num_hidden_layers=4, layer_types=["conv", "conv", "full_attention", "sliding_attention"],
        eos_token_id=None, conv_bias=request.param == "convert",
        rope_parameters={
            "full_attention": {
                "rope_type": "default" if request.param == "convert" else "proportional",
                "rope_theta": 1e6, "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        model = Lfm3ForCausalLM(Lfm3Config.from_dict(config.to_dict())).half().eval()
        with torch.no_grad():
            for name, tensor in model.named_parameters():
                if "norm.weight" in name:
                    tensor.copy_(torch.linspace(0.7, 1.3, tensor.numel()))
                elif name.endswith(".g_proj.weight"):
                    tensor.mul_(5)
        state = model.state_dict()
        if request.param == "convert":
            state = {key.replace(".g_proj.", ".gate_proj."): value for key, value in state.items()}
        model.save(source, state_dict=state, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="35KB")))
    save_tokenizer(source)
    config_path = source / "config.json"
    metadata = json.loads(config_path.read_text())
    metadata["auto_map"] = {"AutoModelForCausalLM": "missing.Model"}
    config_path.write_text(json.dumps(metadata))
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_lfm3_checkpoint_cache_and_dispatch(packed, device, tmp_path):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    compare_hybrid_checkpoint(packed, device, tmp_path, atol=2e-3, state_atol=5e-3)
    model = load_checkpoint(packed, device=device)
    assert model.layer_windows == (None, None, None, 4)
    assert model.model.token_embedding.weight is model.lm_head.weight
    keys = dict(checkpoint_tensors(packed))
    for index in (2, 3):
        prefix = f"model.layers.{index}.self_attn.g_proj."
        assert keys[prefix + "weight"].dtype == torch.float16
        assert prefix + "qweight" not in keys


def test_attention_rotary_tables(packed):
    from gptqmodel.models.ports.native.lfm3.configuration_lfm3 import Lfm3Config
    from gptqmodel.models.ports.native.lfm3.modeling_lfm3 import Lfm3RotaryEmbedding
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed)
    reference = Lfm3RotaryEmbedding(Lfm3Config.from_dict(model.config))
    positions = torch.tensor([[0, 1, 5, 255, 1025]])
    for kind, tables in model.rotary_embeddings(positions, torch.float16).items():
        expected = reference(torch.empty(1, dtype=torch.float16), positions, kind)
        for actual, target in zip(tables, expected, strict=True):
            torch.testing.assert_close(actual.squeeze(1), target, atol=0, rtol=0)


@torch.inference_mode()
def test_lfm3_radix_prefix_restores_convolution_and_sliding_kv(packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed)
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))

    def decode(engine, name, *, reuse=False):
        engine.submit(name, _PROMPTS[name], max_new_tokens=4)
        assert engine.step() == []
        if reuse:
            # The second prompt reuses the first four tokens and advances one.
            assert engine._active[name].position == 5
        tokens = []
        for _ in range(24):
            for _, token, done in engine.step():
                tokens.append(token)
                if done:
                    return tokens
        raise AssertionError("LFM3 dispatch did not complete")

    decode(dispatch, "first")
    expected = decode(model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=0))), "second")
    assert decode(dispatch, "second", reuse=True) == expected
