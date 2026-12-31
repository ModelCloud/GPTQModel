# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V3.2 packed sparse attention against the production loader."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    from gptqmodel.models.ports.native.deepseek_v32.configuration_deepseek_v32 import DeepseekV32Config
    from gptqmodel.models.ports.native.deepseek_v32.modeling_deepseek_v32 import DeepseekV32ForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("dsa")
    source, output = root / "source", root / "packed"
    cfg = DeepseekV32Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        first_k_dense_replace=1,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=3,
        max_position_embeddings=128,
    )
    torch.manual_seed(321)
    model = DeepseekV32ForCausalLM(cfg)
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    save_tokenizer(source)
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_deepseek", str(source), str(output)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=90,
    )
    assert (output / "model.safetensors.index.json").exists()
    return output


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_indexed_attention(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, 32)


@torch.inference_mode()
def test_indexed_padded_cache(packed):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    actual = load_checkpoint(packed, dtype=torch.float16)
    oracle = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    ids = torch.tensor([[0, 0, 3, 6, 7, 9, 4], [2, 8, 1, 3, 4, 0, 0]])
    cache = native_cache = None
    for start, end in ((0, 4), (4, 5), (5, 7)):
        mask = ids[:, :end] != 0
        got = actual(ids[:, start:end], attention_mask=mask, cache=cache, use_cache=True)
        expected = oracle(ids[:, start:end], attention_mask=mask.long(), cache=native_cache, use_cache=True)
        cache, native_cache = got.cache, expected.cache
        torch.testing.assert_close(got.logits, expected.logits, atol=1e-3, rtol=2e-3)
        for index, (latent, key) in cache.layers.items():
            assert key.shape == (2, 1, end, 24)
            torch.testing.assert_close(latent, native_cache.layers[index].keys, atol=3e-3, rtol=3e-3)
            torch.testing.assert_close(key[..., :8], native_cache.layers[index].values, atol=1e-3, rtol=2e-3)
