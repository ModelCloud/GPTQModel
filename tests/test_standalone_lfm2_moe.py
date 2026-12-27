# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest
import torch

from gptqmodel import ShardConfig
from tests.test_standalone_falcon_h1 import compare_hybrid_checkpoint
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"], ids=["awq", "gptq"])
def packed(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from gptqmodel.models.ports.native.lfm2_moe.configuration_lfm2_moe import Lfm2MoeConfig
    from gptqmodel.models.ports.native.lfm2_moe.modeling_lfm2_moe import Lfm2MoeForCausalLM

    root = tmp_path_factory.mktemp("lfm2_moe")
    config = Lfm2MoeConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["conv", "full_attention", "conv"],
        num_dense_layers=1,
        num_experts=4,
        num_experts_per_tok=2,
        use_expert_bias=request.param == "convert",
        norm_topk_prob=request.param == "convert",
        routed_scaling_factor=1.2,
    )
    torch.manual_seed(841)
    model = Lfm2MoeForCausalLM(config).half().eval()
    with torch.no_grad():
        if config.use_expert_bias:
            for layer in model.model.layers[1:]:
                layer.mlp.expert_bias.copy_(torch.tensor([0.05, -0.03, 0.1, -0.07]))
    tensors = model.state_dict()
    if request.param == "convert_gptq_v2":
        for name in list(tensors):
            if name.endswith(".experts.gate_up_proj"):
                prefix = name.removesuffix("gate_up_proj")
                banks = tensors.pop(name)
                downs = tensors.pop(prefix + "down")
                for expert, (bank, down) in enumerate(zip(banks, downs)):
                    gate, up = bank.chunk(2)
                    for projection, weight in (("w1", gate), ("w2", down), ("w3", up)):
                        tensors[f"{prefix}{expert}.{projection}.weight"] = weight.clone()
    dense = root / "dense"
    model.save(dense, state_dict=tensors, shard=ShardConfig(layout="flat", max_shard_size="32KB"))
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(dense)
    return convert_sharded(dense, root / "packed", request.param)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_lfm2_moe_sharded_checkpoint_cache_and_dispatch(packed, device, tmp_path):
    compare_hybrid_checkpoint(packed, device, tmp_path)


def test_lfm2_moe_released_tensor_names():
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.lfm2_moe import StandaloneLfm2Moe

    # LiquidAI/LFM2-8B-A1B at 7ed1404fdf502a5446c1b67d4fe1533158d6f2ad.
    config = {
        "model_type": "lfm2_moe",
        "architectures": ["Lfm2MoeForCausalLM"],
        "hidden_size": 2048,
        "intermediate_size": 7168,
        "vocab_size": 65536,
        "num_hidden_layers": 24,
        "num_attention_heads": 32,
        "full_attn_idxs": [2, 6, 10, 14, 18, 21],
        "quantization_config": {
            "quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": True, "version": "gemm",
        },
    }
    with torch.device("meta"):
        model = StandaloneLfm2Moe(config)
    shapes, _ = _source_shapes(model)
    assert checkpoint_tied_keys(model) == ("model.token_embedding.weight", "lm_head.weight")
    del shapes["lm_head.weight"]
    assert len(shapes) == 2302
    assert hashlib.sha256("\n".join(sorted(shapes)).encode()).hexdigest() == (
        "ef2e1197b01bfbac46d1b41f983d9c93f32dee30b8d7d909e681fc921b37f534"
    )
