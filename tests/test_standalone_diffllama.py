# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Sharded DiffLlama conversion and differential attention backend parity."""

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["mha", "released_gqa"])
def packed(request, tmp_path_factory):
    from transformers import DiffLlamaConfig, DiffLlamaForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    path = tmp_path_factory.mktemp(request.param)
    released = request.param == "released_gqa"
    rope = (
        {
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8,
            "rope_theta": 500000.0,
        }
        if released
        else {"rope_type": "default"}
    )
    config = DiffLlamaConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=2 if released else 4,
        attention_bias=not released,
        max_position_embeddings=128,
        tie_word_embeddings=released,
        rope_parameters=rope,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(781)
        model = DiffLlamaForCausalLM(config).half().eval()
        for name, weight in model.named_parameters():
            if "lambda_" in name:
                weight.uniform_(-0.35, 0.35)
            elif name.endswith(".bias"):
                weight.uniform_(-0.03, 0.03)
        model.save(path / "dense", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="44KB")))
    save_tokenizer(path / "dense")
    return convert_sharded(path / "dense", path / "packed", "calibrate_gptq_v2" if released else "convert")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_packed_differential_decode(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@torch.inference_mode()
def test_switch_sdpa_and_cached_padding(packed, device):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn
    from gptqmodel_torch import load_checkpoint

    actual = load_checkpoint(packed, device=device, dtype=torch.float16)
    expected = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=SDPAttn()
    ).model.eval()
    ids = torch.tensor([[0, 1, 8, 3], [1, 4, 10, 9]], device=device)
    for impl in ("sdpa", "eager"):
        expected.set_attn_implementation(impl)
        actual.set_attn_implementation(impl)
        mask = ids.ne(0)
        a = actual(input_ids=ids, attention_mask=mask, use_cache=True)
        b = expected(input_ids=ids, attention_mask=mask, use_cache=True)
        torch.testing.assert_close(a.logits, b.logits, atol=1e-3, rtol=2e-3)
        extra = torch.tensor([[9, 3], [3, 1]], device=device)
        complete = torch.cat((mask, extra.ne(0)), dim=-1)
        ac = actual(input_ids=extra, attention_mask=complete, cache=a.cache, use_cache=True)
        bc = expected(input_ids=extra, attention_mask=complete, cache=b.cache, use_cache=True)
        torch.testing.assert_close(ac.logits, bc.logits, atol=1e-3, rtol=2e-3)
    with pytest.raises(ValueError, match="eager and sdpa"):
        actual.set_attn_implementation("flash_attention_2")


def test_released_schema_and_lambda_layout():
    from gptqmodel.models.ports.differential import DiffLlamaConfig, DiffLlamaForCausalLM
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.diffllama import StandaloneDiffLlama

    config = DiffLlamaConfig(
        vocab_size=128256,
        hidden_size=2048,
        intermediate_size=8192,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=16,
        tie_word_embeddings=True,
    )
    with torch.device("meta"):
        oracle = DiffLlamaForCausalLM(config)
        model = StandaloneDiffLlama(
            {**config.to_dict(), "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}}
        )
    shapes, projections = _source_shapes(model)
    assert shapes == {k: tuple(v.shape) for k, v in oracle.state_dict().items()}
    assert len(projections) == 112
    assert len(shapes) == 211 and model.lm_head.weight is model.model.token_embedding.weight
    assert [v for name, v in shapes.items() if ".lambda_" in name] == [(64,)] * 64


def test_reject_unpaired_query_head():
    from gptqmodel_torch.diffllama import StandaloneDiffLlama

    with pytest.raises(ValueError, match="even number"):
        StandaloneDiffLlama({"model_type": "diffllama", "num_attention_heads": 3})
