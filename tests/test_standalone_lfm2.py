# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from tests.test_standalone_falcon_h1 import compare_hybrid_checkpoint
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(
    scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"],
    ids=["awq", "gptq", "calibrated_gptq"],
)
def packed(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from gptqmodel.models.ports.native.lfm2.configuration_lfm2 import Lfm2Config
    from gptqmodel.models.ports.native.lfm2.modeling_lfm2 import Lfm2ForCausalLM

    root = tmp_path_factory.mktemp("lfm2")
    config = Lfm2Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=144,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["conv", "conv", "full_attention", "conv"],
        block_multiple_of=32,
        conv_L_cache=3,
        conv_bias=request.param == "convert",
    )
    torch.manual_seed(116)
    model = Lfm2ForCausalLM(config).half().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            if hasattr(layer, "conv") and layer.conv.in_proj.bias is not None:
                bias = layer.conv.in_proj.bias
                bias.copy_(torch.linspace(-0.2, 0.15, bias.numel()))
            elif hasattr(layer, "self_attn"):
                layer.self_attn.k_layernorm.weight.copy_(torch.linspace(0.5, 1.5, 16))
    model.save_pretrained(root / "dense", max_shard_size="32KB")
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(root / "dense")
    return convert_sharded(root / "dense", root / "packed", request.param)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_lfm2_sharded_checkpoint_cache_and_dispatch(packed, device, tmp_path):
    compare_hybrid_checkpoint(packed, device, tmp_path)


def test_lfm25_released_dense_schema():
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.lfm2 import StandaloneLfm2

    # LiquidAI/LFM2.5-1.2B-Instruct at b9d816ab510f9a28dca37cb182e9da8b0226e13c.
    config = {
        "model_type": "lfm2",
        "architectures": ["Lfm2ForCausalLM"],
        "vocab_size": 65536,
        "hidden_size": 2048,
        "block_ff_dim": 12288,
        "num_hidden_layers": 16,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "full_attn_idxs": [2, 5, 8, 10, 12, 14],
        "tie_embedding": True,
        "quantization_config": {
            "quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": True, "version": "gemm",
        },
    }
    with torch.device("meta"):
        model = StandaloneLfm2(config)
    shapes, _ = _source_shapes(model)
    assert checkpoint_tied_keys(model) == ("model.embed_tokens.weight", "lm_head.weight")
    del shapes["lm_head.weight"]  # The release stores the tied embedding once.
    assert len(shapes) == 148
    inventory = json.dumps(sorted(shapes.items()), separators=(",", ":")).encode()
    assert hashlib.sha256(inventory).hexdigest() == "97a7aaa8372f5e4ab12f54d9a4e1130c18172c407d5654ecba0a55c266eda0ff"
