# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker
from tests.test_standalone_rwkv import compare_decoding, write_tokenizer


@pytest.fixture(scope="module", params=[
    ("apertus", "convert"),
    ("apertus1p5_text", "convert_gptq_v2"),
    ("apertus", "calibrate_gptq_v2"),
    ("apertus1p5_text", "calibrate_gptq_v2"),
])
def packed_checkpoint(request, tmp_path_factory):
    family, conversion = request.param
    if family == "apertus":
        from gptqmodel.models.ports.native.apertus.configuration_apertus import ApertusConfig as Config
        from gptqmodel.models.ports.native.apertus.modeling_apertus import ApertusForCausalLM as Model

        opts = {"attention_bias": True}
    else:
        from gptqmodel.models.ports.apertus.configuration_apertus1p5 import Apertus1p5TextConfig as Config
        from gptqmodel.models.ports.apertus.modeling_apertus1p5 import Apertus1p5TextForCausalLM as Model

        opts = {"output_vocab_size": 64}
    cfg = Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        **opts,
    )
    torch.manual_seed(4031)
    model = Model(cfg).half().eval()
    with torch.no_grad():
        for key, value in model.named_parameters():
            if "norm" in key or "alpha" in key or key.endswith(".bias"):
                value.add_(torch.randn_like(value) * 0.125)
    source = tmp_path_factory.mktemp(family)
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    write_tokenizer(source)
    target = source / "packed"
    _worker(conversion, source, "cpu", target)
    if conversion == "calibrate_gptq_v2":
        assert json.loads((target / "config.json").read_text())["quantization_config"]["true_sequential"]
    return target


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_apertus_packed_decode(packed_checkpoint, device, tmp_path):
    compare_decoding(packed_checkpoint, tmp_path, device)
