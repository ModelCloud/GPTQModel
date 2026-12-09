# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Preserve Nanbeige's physical checkpoint layers and independent logical KV history."""

import json

import pytest
import torch

from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def nanbeige_checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.nanbeige.configuration_nanbeige import NanbeigeConfig
    from gptqmodel.models.ports.nanbeige.modeling_nanbeige import NanbeigeForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    experimental = request.param == "convert_gptq_v2"
    config = NanbeigeConfig(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=24, max_position_embeddings=64,
        num_loops=2, rope_theta=70000000, qk_layernorm=experimental, skip_loop_final_norm=experimental,
    )
    root = tmp_path_factory.mktemp("Nanbeige")
    source, packed = root / "source", root / "packed"
    torch.manual_seed(74)
    NanbeigeForCausalLM(config).eval().save_pretrained(source)
    save_tokenizer(source)
    _worker(f"sharded_{request.param}", source, "cpu", packed)
    weights = json.loads((packed / "model.safetensors.index.json").read_text())["weight_map"]
    assert sum(name.endswith(".qweight") for name in weights) == 2 * (4 + 3)
    return packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_nanbeige_matches_production(nanbeige_checkpoint, tmp_path, device):
    # The converted GPTQ-v2 projections round differently in the standalone and
    # production FP16 CPU kernels; a single small-magnitude KV entry drifts by
    # ~3e-3 while logits stay within ~5e-4.
    compare_decoding(nanbeige_checkpoint, tmp_path, device, atol=3e-3, rtol=4e-3)
