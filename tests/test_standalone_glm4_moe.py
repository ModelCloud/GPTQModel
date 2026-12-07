# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Glm4MoeConfig, Glm4MoeForCausalLM

from tests.test_standalone_llama import compare_decoding, convert_sharded
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("glm4_moe")
    norm = request.param == "convert"
    cfg = Glm4MoeConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=24,
        attention_bias=True, use_qk_norm=norm, rms_norm_eps=1e-5,
        n_routed_experts=4, n_group=2, topk_group=1, num_experts_per_tok=2,
        first_k_dense_replace=1, n_shared_experts=1, moe_intermediate_size=32,
        routed_scaling_factor=2.5, norm_topk_prob=norm, num_nextn_predict_layers=1,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5},
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(113)
    model = Glm4MoeForCausalLM(cfg).half()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "norm" in name or name.endswith(".bias"):
                weight.add_(torch.randn_like(weight) * 0.1)
        gate = model.model.layers[1].mlp.gate.float()
        gate.e_score_correction_bias.copy_(torch.tensor([0.1, -0.17, 0.31, -0.23]))
    source = root / "source"
    model.save_pretrained(source, max_shard_size="48KB")
    # GLM-4.5 publishes its optional MTP predictor after the causal decoder layers.
    file = source / "model.safetensors.index.json"
    index = json.loads(file.read_text())
    name = "model.layers.2.eh_proj.weight"
    save_file({name: torch.ones(64, 128)}, source / "mtp.safetensors")
    index["weight_map"][name] = "mtp.safetensors"
    file.write_text(json.dumps(index))
    write_tokenizer(source)
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_glm4_moe_decode(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


def test_router_precision_is_preserved(packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, dtype=torch.float16)
    gate = model.model.layers[1].mlp.gate
    assert gate.weight.dtype == gate.e_score_correction_bias.dtype == torch.float32
    torch.testing.assert_close(gate.e_score_correction_bias, torch.tensor([0.1, -0.17, 0.31, -0.23]), rtol=0, atol=0)
