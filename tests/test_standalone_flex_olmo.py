# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check released FlexOlmo expert ownership and packed decoding."""

import hashlib
import json

import pytest
import torch

from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def flex_olmo_checkpoint(request, tmp_path_factory):
    from transformers import FlexOlmoConfig, FlexOlmoForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("flex_olmo")
    source = root / "source"
    config = FlexOlmoConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=3,
        norm_topk_prob=False,
        pad_token_id=0,
        eos_token_id=2,
    )
    torch.manual_seed(9261)
    oracle = FlexOlmoForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in oracle.named_parameters():
            if "norm.weight" in name:
                parameter.uniform_(0.7, 1.3)
    oracle.half().save_pretrained(source, max_shard_size="48KB", save_original_format=request.param == "convert")
    save_tokenizer(source)
    keys = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    expert = "model.layers.0.mlp.experts"
    key = f"{expert}.0.gate_proj.weight" if request.param == "convert" else f"{expert}.gate_up_proj"
    assert key in keys
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_flex_olmo_packed(flex_olmo_checkpoint, tmp_path, device):
    check_packed_moe(flex_olmo_checkpoint, tmp_path, device, 2 * (4 + 4 * 3))


def test_flex_olmo_release_tensor_shapes():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    # All 27 headers from allenai/FlexOlmo-7x7B-1T at 6820814e4c2b30efd49c5b7bb6cd5e35d1cab62b.
    config = {
        "model_type": "flex_olmo",
        "architectures": ["FlexOlmoForCausalLM"],
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "num_experts": 7,
        "num_experts_per_tok": 4,
        "vocab_size": 100352,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
    }
    with torch.device("meta"):
        shapes, packed = _source_shapes(decoder_class(config)(config))
    assert len(shapes) == 963
    assert len(packed) == 32 * (4 + 7 * 3)
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == (
        "c166f50678bbebf56d29b640e369db1a035938a6d08e431843ec7905a96784e0"
    )
