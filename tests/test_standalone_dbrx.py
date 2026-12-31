# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify native DBRX fused-bank conversion and packed decoding."""

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module")
def dbrx_sources(tmp_path_factory):
    from gptqmodel.models.ports.native.dbrx.configuration_dbrx import DbrxConfig
    from gptqmodel.models.ports.native.dbrx.modeling_dbrx import DbrxForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("dbrx")
    settings = {
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "vocab_size": 96,
        "max_seq_len": 128,
        "attn_config": {"kv_n_heads": 2, "clip_qkv": 0.11, "rope_theta": 12000.0},
        "ffn_config": {
            "ffn_hidden_size": 96,
            "moe_num_experts": 4,
            "moe_top_k": 2,
            "moe_normalize_expert_weights": 2.0,
        },
    }
    torch.manual_seed(502)
    original = DbrxForCausalLM(
        DbrxConfig(**settings, rope_parameters={"rope_type": "default", "rope_theta": 12000.0})
    ).eval()
    original.save(root / "dbrx", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    save_tokenizer(root / "dbrx")
    return root


@pytest.fixture(scope="module")
def packed(dbrx_sources):
    source = dbrx_sources / "dbrx"
    output = dbrx_sources / "packed"
    _worker("convert", source, "cpu", output)
    assert json.loads((output / "config.json").read_text())["model_type"] == "dbrx"
    return output


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_dbrx_blocked_decode(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, 28)


@pytest.mark.parametrize("calibrated", [False, True])
def test_fused_bank_quantizes_and_reloads(dbrx_sources, tmp_path, monkeypatch, calibrated):
    from gptqmodel_torch import checkpoint

    monkeypatch.setattr(checkpoint, "_TILE_BYTES", 8192)
    monkeypatch.setattr(checkpoint, "_SHARD_BYTES", 16384)
    calibration = [torch.tensor([[5, 11, 3, 9, 13], [3, 8, 2, 9, 17]]), [4, 18, 41, 6, 25]] if calibrated else None
    path = checkpoint.quantize_checkpoint(
        dbrx_sources / "dbrx", tmp_path / "packed", group_size=32, checkpoint_format="gptq_v2",
        calibration_data=calibration, desc_act=calibrated,
    )
    assert (path / "model.safetensors.index.json").is_file()
    quant = json.loads((path / "config.json").read_text())["quantization_config"]
    assert bool(quant.get("true_sequential")) == calibrated
    check_packed_moe(path, tmp_path, "cpu", 28)
