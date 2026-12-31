# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite 4.0 H-Tiny's published schedule and legacy expert-bank checkpoint."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_llama_local_port import save_tokenizer
from tests.test_standalone_falcon_h1 import compare_hybrid_checkpoint
from tests.test_standalone_llama import convert_sharded


def release_config():
    # ibm-granite/granite-4.0-h-tiny, revision 791e0d3d28c86e106c9b6e0b4cecdee0375b6124.
    path = Path(__file__).parent / "fixtures/ports/granitemoehybrid/granite_4_h_tiny.json"
    return json.loads(path.read_text())


@pytest.fixture(scope="module", params=["release", "shared_only", "experts_only"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.native.granitemoehybrid.configuration_granitemoehybrid import GraniteMoeHybridConfig
    from gptqmodel.models.ports.native.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridForCausalLM

    root = tmp_path_factory.mktemp("granitemoehybrid")
    released = request.param == "release"
    schedule = release_config()["layer_types"] if released else ["mamba", "attention"]
    cfg = GraniteMoeHybridConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=len(schedule),
        layer_types=schedule,
        num_attention_heads=4,
        num_key_value_heads=2,
        mamba_n_heads=8,
        mamba_d_head=16,
        mamba_d_state=8,
        mamba_n_groups=2,
        mamba_chunk_size=4,
        time_step_limit=(0.02, 0.4),
        num_local_experts=0 if request.param == "shared_only" else 4,
        num_experts_per_tok=2,
        shared_intermediate_size=0 if request.param == "experts_only" else 64,
        embedding_multiplier=12,
        residual_multiplier=0.22,
        attention_multiplier=0.0078125,
        logits_scaling=6,
        tie_word_embeddings=released,
        position_embedding_type="nope" if released else "rope",
    )
    torch.manual_seed(785)
    model = GraniteMoeHybridForCausalLM(cfg).half()
    if request.param == "experts_only":
        # Equal scores must select the same experts as the native Granite-H topk.
        with torch.no_grad():
            model.model.layers[0].mlp.router.weight.zero_()
    weights = model.state_dict()
    if released:
        weights = {
            k.replace(".mlp.experts.gate_up_proj", ".block_sparse_moe.input_linear.weight")
            .replace(".mlp.experts.down", ".block_sparse_moe.output_linear.weight")
            .replace(".mlp.router.weight", ".block_sparse_moe.router.layer.weight"): v
            for k, v in weights.items()
        }
    model.save(root / "dense", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")), state_dict=weights, save_original_format=False)
    save_tokenizer(root / "dense")
    if released:
        path = root / "dense/config.json"
        data = json.loads(path.read_text())
        data["layer_types"] = schedule
        path.write_text(json.dumps(data))
        keys = json.loads((root / "dense/model.safetensors.index.json").read_text())["weight_map"]
        assert "model.layers.0.block_sparse_moe.input_linear.weight" in keys
    out = convert_sharded(root / "dense", root / "packed", "convert" if released else "convert_gptq_v2")
    packed_keys = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    count = (
        2 * (len(schedule) - schedule.count("attention"))
        + 4 * schedule.count("attention")
        + len(schedule) * (3 * cfg.num_local_experts + 2 * bool(cfg.shared_intermediate_size))
    )
    assert sum(k.endswith(".qweight") for k in packed_keys) == count
    return out


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_packed_granite_hybrid(packed, device, tmp_path):
    compare_hybrid_checkpoint(packed, device, tmp_path)


def test_granite_hybrid_rotary_emb_not_shadowed():
    from gptqmodel.models.ports.native.granitemoehybrid.configuration_granitemoehybrid import GraniteMoeHybridConfig
    from gptqmodel.models.ports.native.granitemoehybrid.modeling_granitemoehybrid import (
        GraniteMoeHybridModel,
        GraniteMoeHybridRotaryEmbedding,
    )

    base = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 16,
        "num_hidden_layers": 2,
        "layer_types": ["mamba", "attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "mamba_n_heads": 4,
        "mamba_d_head": 16,
        "mamba_d_state": 8,
        "mamba_n_groups": 2,
        "mamba_chunk_size": 4,
        "num_local_experts": 0,
        "shared_intermediate_size": 32,
    }
    rope_model = GraniteMoeHybridModel(GraniteMoeHybridConfig(**base, position_embedding_type="rope"))
    assert isinstance(rope_model.rotary_emb, GraniteMoeHybridRotaryEmbedding)

    nope_model = GraniteMoeHybridModel(GraniteMoeHybridConfig(**base, position_embedding_type="nope"))
    assert nope_model.rotary_emb is None


def test_published_granite_h_tiny_headers():
    from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf
    from gptqmodel_torch.granitemoehybrid import StandaloneGraniteMoeHybrid

    config = release_config()
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 32}
    with torch.device("meta"):
        model = StandaloneGraniteMoeHybrid(config)
    shapes, _ = _source_shapes(model)
    assert model.lm_head.weight is model.model.token_embedding.weight
    shapes = {
        default_checkpoint_leaf(default_checkpoint_attn_key(name))
        .replace(".mlp.", ".block_sparse_moe.")
        .replace(".shared_experts.", ".shared_mlp."): shape
        for name, shape in shapes.items()
    }
    shapes.pop("lm_head.weight")  # The release serializes only its tied embedding.
    for i in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{i}.block_sparse_moe"
        shapes[prefix + ".router.layer.weight"] = shapes.pop(prefix + ".router.weight")
        for bank_name, members in (("input_linear", ("gate_proj", "up_proj")), ("output_linear", ("down_proj",))):
            matrices = {
                shapes.pop(f"{prefix}.experts.{j}.{member}.weight")
                for j in range(config["num_local_experts"])
                for member in members
            }
            assert len(matrices) == 1
            rows, columns = matrices.pop()
            shapes[f"{prefix}.{bank_name}.weight"] = (config["num_local_experts"], rows * len(members), columns)
    # Digest of the full sorted name-to-shape mapping read from all three released safetensors headers.
    assert len(shapes) == 586
    encoded = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == "9ba90c8cb89e4f9bc8471495fbab4680f96d187ceb7f5f641f59c78f93c233e8"
