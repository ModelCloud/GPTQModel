# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker, compare_decoding
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=[("single", "convert"), ("fused", "convert_gptq_v2")])
def packed_xlstm(request, tmp_path_factory):
    from gptqmodel.models.ports.xlstm import xLSTMBlock, xLSTMConfig, xLSTMForCausalLM
    from gptqmodel_torch import xlstm_blocks

    assert xLSTMBlock is xlstm_blocks.xLSTMBlock
    layout, conversion = request.param
    root = tmp_path_factory.mktemp("xlstm")
    config = xLSTMConfig(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=2,
        num_heads=4,
        ffn_round_up_to_multiple_of=32,
        qk_dim_factor=1.0,
        v_dim_factor=1.0,
        use_bias=True,
        weight_mode=layout,
    )
    torch.manual_seed(7778)
    xLSTMForCausalLM(config).half().eval().save(root, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")))
    write_tokenizer(root)
    target = root / "packed"
    _worker(conversion, root, "cpu", target)
    return target


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_standalone_xlstm_matches_packed_production(packed_xlstm, device, tmp_path):
    compare_decoding(packed_xlstm, tmp_path, device)
