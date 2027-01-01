# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import compare_decoding, convert_sharded
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.instella import InstellaConfig, InstellaForCausalLM

    root = tmp_path_factory.mktemp("instella")
    linear = request.param == "calibrate_gptq_v2"
    cfg = InstellaConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, attention_bias=linear,
        rope_scaling={"type": "linear", "factor": 3.0} if linear else None,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    torch.manual_seed(511)
    model = InstellaForCausalLM(cfg).half().eval()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "norm" in name or name.endswith("bias"):
                weight.add_(torch.randn_like(weight) * 0.15)
    source = root / "source"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    write_tokenizer(source)
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_instella_decoding(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


def test_stateful_dynamic_ntk_requires_a_separate_cache_policy():
    from gptqmodel_torch.instella import StandaloneInstella

    with pytest.raises(ValueError, match="Instella rotary type"):
        StandaloneInstella({
            "model_type": "instella", "rope_scaling": {"type": "dynamic", "factor": 3},
            "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm"},
        })
