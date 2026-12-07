# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare original OLMo and OLMo 3 checkpoints against production."""

import pytest
import torch

from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["olmo", "olmo3", "olmo3_yarn"])
def olmo_source(request, tmp_path_factory):
    from transformers import Olmo3Config, Olmo3ForCausalLM, OlmoConfig, OlmoForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp(request.param)
    kwargs = {
        "vocab_size": 96,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "attention_bias": True,
        "eos_token_id": 2,
        "max_position_embeddings": 128,
    }
    torch.manual_seed(928)
    if request.param == "olmo":
        model = OlmoForCausalLM(OlmoConfig(**kwargs, clip_qkv=0.12, tie_word_embeddings=True))
        assert not any("norm.weight" in name for name in model.state_dict())
    else:
        full = {"rope_type": "default", "rope_theta": 80.0}
        if request.param == "olmo3_yarn":
            full.update(rope_type="yarn", factor=8.0, original_max_position_embeddings=16, attention_factor=1.15)
        model = Olmo3ForCausalLM(
            Olmo3Config(
                **kwargs,
                sliding_window=3,
                layer_types=["sliding_attention", "full_attention"],
                rope_parameters={
                    "sliding_attention": {"rope_type": "default", "rope_theta": 9000.0},
                    "full_attention": full,
                },
            )
        )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm.weight" in name:
                parameter.uniform_(0.7, 1.3)
            if name.endswith(".bias"):
                parameter.uniform_(-0.08, 0.08)
    source = root / "source"
    model.half().save_pretrained(source, max_shard_size="48KB")
    save_tokenizer(source)
    return source


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def olmo_checkpoint(olmo_source, request):
    path = olmo_source.parent / request.param
    _worker(request.param, olmo_source, "cpu", path)
    return path


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_olmo_packed_logits_and_generation(olmo_checkpoint, tmp_path, device):
    check_packed_moe(olmo_checkpoint, tmp_path, device, 14)
