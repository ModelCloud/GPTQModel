# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["default", "linear", "dynamic"])
def packed(tmp_path_factory, request):
    from gptqmodel.models.ports.decilm.configuration_decilm import DeciLMConfig
    from gptqmodel.models.ports.decilm.modeling_decilm import DeciLMForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    kind = request.param
    root = tmp_path_factory.mktemp("decilm")
    dense = root / "dense"
    config = DeciLMConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads_per_layer=[2, 1, 4],
        attention_bias=kind == "linear",
        mlp_bias=kind == "linear",
        tie_word_embeddings=kind == "default",
        max_position_embeddings=8 if kind == "dynamic" else 128,
        rope_parameters={"rope_type": kind, "rope_theta": 8000.0, **({"factor": 2.0} if kind != "default" else {})},
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(191)
        model = DeciLMForCausalLM(config).half().eval()
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.uniform_(-0.03, 0.03)
            elif name.endswith("norm.weight"):
                parameter.uniform_(0.7, 1.3)
        model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")))
    save_tokenizer(dense)
    mode = {"default": "convert", "linear": "calibrate_gptq_v2", "dynamic": "convert_gptq_v2"}[kind]
    return convert_sharded(dense, root / "packed", mode)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_decilm_production_cached_and_paged(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


def test_decilm_keeps_native_kv_heads(packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device="cpu")
    with torch.inference_mode():
        result = model(torch.tensor([[1, 5, 9, 2]]), use_cache=True)
    assert result.logits.dtype == torch.float32
    assert [result.cache.layers[i][0].shape[1] for i in range(3)] == [2, 1, 4]
