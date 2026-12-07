# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed MobileLLM cache parity for independent and weight-sharing layers."""

import json

import pytest
import torch

from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(scope="module", params=[
    (False, True, "convert"),
    (True, False, "convert"),
    (True, True, "calibrate_gptq_v2"),
], ids=["shared-embedding-awq", "repeated-layer-awq", "repeated-layer-calibrated-gptq"])
def mobilellm_checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.mobilellm import MobileLLMConfig, MobileLLMForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    layer_sharing, share_embedding, mode = request.param
    config = MobileLLMConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        layer_sharing=layer_sharing, share_embedding=share_embedding,
        attention_bias=not share_embedding, mlp_bias=not share_embedding,
        rope_scaling={"rope_type": "linear", "factor": 2.0} if layer_sharing else None,
    )
    root = tmp_path_factory.mktemp("MobileLLM")
    source, packed = root / "source", root / "packed"
    torch.manual_seed(73)
    MobileLLMForCausalLM(config).eval().save_pretrained(source)
    save_tokenizer(source)
    _worker(f"sharded_{mode}", source, "cpu", packed)
    weights = json.loads((packed / "model.safetensors.index.json").read_text())["weight_map"]
    assert ("lm_head.weight" not in weights) == share_embedding
    assert sum(name.endswith(".qweight") for name in weights) == 2 * (4 + 3)
    return packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_mobilellm_matches_production(mobilellm_checkpoint, tmp_path, device):
    compare_decoding(mobilellm_checkpoint, tmp_path, device, atol=2e-3, rtol=4e-3)
