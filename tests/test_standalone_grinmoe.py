# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check GRIN-MoE's released expert names and paged SparseMixer decoding."""

import hashlib
import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=[("convert", 2), ("convert_gptq_v2", None)])
def grin_moe_checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.grinmoe.modeling_grinmoe import GRINMoEConfig, GRINMoEForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    mode, window = request.param
    root = tmp_path_factory.mktemp("grin_moe")
    source = root / "source"
    config = GRINMoEConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        attention_bias=True,
        lm_head_bias=True,
        sliding_window=window,
        pad_token_id=0,
    )
    torch.manual_seed(5722)
    oracle = GRINMoEForCausalLM(config).half().eval()
    with torch.no_grad():
        for name, parameter in oracle.named_parameters():
            if name.endswith(".bias"):
                parameter.uniform_(-0.02, 0.02)
    oracle.save(dst=source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")))
    config_path = source / "config.json"
    metadata = json.loads(config_path.read_text())
    metadata["architectures"] = ["GRIN-MoE"]
    config_path.write_text(json.dumps(metadata))
    save_tokenizer(source)
    return convert_sharded(source, root / "packed", mode)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_grin_moe_packed(grin_moe_checkpoint, tmp_path, device):
    check_packed_moe(grin_moe_checkpoint, tmp_path, device, 2 * (4 + 4 * 3))


def test_grin_moe_release_tensor_shapes():
    """Pin every released header's shape under the canonical runtime names."""
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    # All 17 headers from microsoft/GRIN-MoE at 9322db36d650fe705bd0af245e1f3d9c52bd07d0.
    config = {
        "model_type": "grinmoe",
        "architectures": ["GRIN-MoE"],
        "hidden_size": 4096,
        "intermediate_size": 6400,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_local_experts": 16,
        "vocab_size": 32064,
        "attention_bias": True,
        "lm_head_bias": True,
        "sliding_window": 2047,
        "rope_theta": 10000.0,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
        shapes, packed = _source_shapes(model)
    assert model.layer_windows == (2048,) * 32
    assert len(shapes) == 1957
    assert len(packed) == 32 * (4 + 16 * 3)
    assert "model.layers.0.mlp.experts.0.gate.weight" in shapes
    assert "model.layers.0.mlp.experts.0.up.weight" in shapes
    assert "model.layers.0.mlp.experts.0.down.weight" in shapes
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == (
        "ae08ccb9ea020385c801abceb16bff85ca207287731beb522d0ddba58c8bc672"
    )
