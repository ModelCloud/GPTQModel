# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tests.test_standalone_llama import _worker
from tests.test_standalone_llama import test_standalone_logits_and_interleaved_greedy as _compare_checkpoint
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture(scope="module", params=[None, 4], ids=["full", "sliding"])
def ministral_checkpoint(request, tmp_path_factory):
    from transformers import Ministral3Config, Ministral3ForCausalLM

    window = request.param
    root = tmp_path_factory.mktemp("ministral3")
    dense, packed = root / "dense", root / "packed"
    config = Ministral3Config(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=window,
        max_position_embeddings=128, hidden_act="gelu" if window is None else "silu",
        rope_parameters={
            "rope_type": "yarn", "factor": 8.0, "rope_theta": 1000000.0,
            "original_max_position_embeddings": 4, "mscale": 1.3, "mscale_all_dim": 0.8,
            "llama_4_scaling_beta": 0.5,
        },
    )
    torch.manual_seed(674)
    model = Ministral3ForCausalLM(config).half()
    model.save_pretrained(dense, max_shard_size="30KB")
    write_tiny_tokenizer(dense, vocab_size=96)
    _worker("convert", dense, "cpu", packed)
    return packed


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))
])
def test_ministral3_cached_attention_matches_production(ministral_checkpoint, device, tmp_path):
    _compare_checkpoint(ministral_checkpoint, device, tmp_path)
