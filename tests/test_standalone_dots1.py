# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed dots.llm1 grouped attention and expert reload."""

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import load_checkpoint
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.native.dots1.configuration_dots1 import Dots1Config
    from gptqmodel.models.ports.native.dots1.modeling_dots1 import Dots1ForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    config = Dots1Config(
        vocab_size=96, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=2, first_k_dense_replace=1,
        sliding_window=3, max_window_layers=1, norm_topk_prob=True, routed_scaling_factor=2.5,
        rms_norm_eps=1e-5, rope_theta=10000000.0, attention_bias=True,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    torch.manual_seed(126)
    model = Dots1ForCausalLM(config).half().eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.uniform_(0.6, 1.4)
            layer.self_attn.k_norm.weight.uniform_(0.6, 1.4)
            layer.self_attn.out.bias.uniform_(-0.01, 0.01)
        router = model.model.layers[1].mlp.router.float()
        router.e_score_correction_bias.copy_(torch.linspace(-0.08, 0.08, 4) + 1e-5)

    root = tmp_path_factory.mktemp("dots1")
    source = root / "dense"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="35KB")), save_original_format=False)
    save_tokenizer(source)
    config_file = source / "config.json"
    payload = json.loads(config_file.read_text())
    payload.pop("layer_types", None)
    payload.pop("rope_parameters", None)
    payload.update(rope_theta=10000000.0, moe_layer_freq=1, scoring_func="sigmoid", topk_method="noaux_tc")
    config_file.write_text(json.dumps(payload))
    return convert_sharded(source, root / request.param, request.param)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_dots1_packed_decode(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, 26, attention="sdpa")
    model = load_checkpoint(packed, device=device)
    assert model.layer_windows == (None, 3)
    router = model.model.layers[1].mlp.router
    assert router.weight.dtype == router.e_score_correction_bias.dtype == torch.float32
