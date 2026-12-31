# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3n E2B/E4B text layout with producing and consuming attention layers."""

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker, compare_decoding
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nTextConfig
    from gptqmodel.models.ports.native.gemma3n.modeling_gemma3n import Gemma3nForCausalLM

    root = tmp_path_factory.mktemp("g3n")
    cfg = Gemma3nTextConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=[64, 96, 128, 64],
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_size_per_layer_input=32,
        vocab_size_per_layer_input=80,
        altup_num_inputs=3,
        altup_active_idx=1,
        laurel_rank=16,
        num_kv_shared_layers=2,
        layer_types=["full_attention", "sliding_attention"] * 2,
        sliding_window=4,
        activation_sparsity_pattern=[0.95, 0.0, 0.5, 0.0],
        final_logit_softcapping=3.0,
    )
    torch.manual_seed(827)
    model = Gemma3nForCausalLM(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.altup.correct_output_scale.fill_(0.65)
    model.save(root / "source", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    if request.param == "convert_gptq_v2":
        # E2B/E4B release writers included inactive consumer K/V matrices.
        from safetensors.torch import save_file

        path = root / "source" / "model.safetensors.index.json"
        index = json.loads(path.read_text())
        unused = {}
        for i in (2, 3):
            for suffix, shape in (("k_proj.weight", (32, 64)), ("v_proj.weight", (32, 64)), ("k_norm.weight", (16,))):
                key = f"model.layers.{i}.self_attn.{suffix}"
                unused[key] = torch.randn(shape)
                index["weight_map"][key] = "historical-consumers.safetensors"
        save_file(unused, root / "source" / "historical-consumers.safetensors")
        path.write_text(json.dumps(index))
    write_tokenizer(root / "source")
    _worker(request.param, root / "source", "cpu", root / "packed")
    return root


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_cached_interleaved_production(checkpoint, device, tmp_path):
    compare_decoding(checkpoint / "packed", tmp_path, device, atol=0.003, rtol=0.005)


@torch.inference_mode()
def test_shared_cache_and_per_layer_embeddings(checkpoint):
    from gptqmodel.models.ports.native.gemma3n.modeling_gemma3n import Gemma3nForCausalLM
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(checkpoint / "packed", dtype=torch.float32)
    oracle = Gemma3nForCausalLM.load(
        checkpoint / "source", dtype=torch.float32, attn_implementation="eager"
    ).eval()
    for name, proj in model.named_modules():
        if hasattr(proj, "qweight"):
            oracle.get_submodule(name).weight.copy_(proj(torch.eye(proj.in_features)).T)
    ids = torch.tensor([[1, 5, 81, 6, 7, 3, 4]])
    result = model(ids, use_cache=True)
    assert set(result.cache.layers) == {0, 1}
    torch.testing.assert_close(result.logits, oracle(ids, use_cache=False).logits, atol=2e-5, rtol=1e-4)
    embeds = model.embed(ids) + 0.125
    for terms in (None, oracle.model.get_per_layer_inputs(ids)):
        expected = oracle(inputs_embeds=embeds, per_layer_inputs=terms, use_cache=False).logits
        torch.testing.assert_close(
            model(inputs_embeds=embeds, per_layer_inputs=terms).logits, expected, atol=2e-5, rtol=1e-4
        )


@pytest.mark.parametrize(
    "layers,shared,intermediate,count,digest",
    [
        # unsloth/gemma-3n-E2B-it@c4291af6285b4f90d88bdf6f9a634a8d2f262cc8
        (30, 10, 8192, 731, "719ed41f9bed6f0581caee62ee3bbd0a16d3f674e75b47edd8a9db4f0fc824fe"),
        # unsloth/gemma-3n-E4B-it@45e9fb1dd0e34db5ff9db1f43a49ac5d8e8b8778
        (35, 15, 16384, 851, "6ac0336ab35328a1d278f98b0cecf73b4e84c8198d30cfb8971568c4ecd469d0"),
    ],
)
def test_text_release_schema(layers, shared, intermediate, count, digest):
    import hashlib

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.gemma3n import StandaloneGemma3nText

    cfg = {
        "model_type": "gemma3n_text",
        "num_hidden_layers": layers,
        "num_kv_shared_layers": shared,
        "intermediate_size": intermediate,
        "quantization_config": {"bits": 4, "group_size": 64, "quant_method": "awq", "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneGemma3nText(cfg)
    shapes, _ = _source_shapes(model)
    assert shapes["model.embed_tokens_per_layer.weight"] == (262144, layers * 256)
    assert shapes["model.layers.19.self_attn.k.weight"] == (512, 2048)
    assert "model.layers.20.self_attn.k.weight" not in shapes
    from types import SimpleNamespace

    from gptqmodel_torch.checkpoint import CheckpointIndexView

    release_shapes = {k: SimpleNamespace(shape=v, dtype=torch.bfloat16) for k, v in shapes.items()}
    for i in range(layers - shared, layers):
        for suffix, shape in (
            ("k_norm.weight", (256,)),
            ("k.weight", (512, 2048)),
            ("v.weight", (512, 2048)),
        ):
            release_shapes[f"model.layers.{i}.self_attn.{suffix}"] = SimpleNamespace(shape=shape, dtype=torch.bfloat16)
    assert set(model.normalize_checkpoint_index(CheckpointIndexView(release_shapes)).refs) == set(shapes)
    release_shapes = {key.replace(".post_attn_layernorm.", ".post_attention_layernorm."): ref for key, ref in release_shapes.items()}
    names = sorted("model.language_model." + k.removeprefix("model.") for k in release_shapes if k != "lm_head.weight")
    assert len(names) == count
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == digest
