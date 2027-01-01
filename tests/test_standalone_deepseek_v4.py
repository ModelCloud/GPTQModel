# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Validate packed DeepSeek V4, including compression across cache pages."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    from tests.test_deepseek_v4_local_port import DeepseekV4ForCausalLM, tiny_config
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("v4")
    source, output = root / "source", root / "packed"
    cfg = tiny_config(
        vocab_size=96,
        hidden_size=64,
        q_lora_rank=32,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        o_lora_rank=16,
        o_groups=2,
        head_dim=16,
        layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"],
        mlp_layer_types=["hash_moe", "moe", "moe"],
        index_head_dim=16,
        index_topk=2,
        num_nextn_predict_layers=0,
    )
    torch.manual_seed(321)
    model = DeepseekV4ForCausalLM(cfg)
    model.model.layers[0].mlp.router.tid2eid.copy_(torch.arange(192).reshape(96, 2) % 3)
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
def test_packed_v4(packed, tmp_path, device):
    check_packed_moe(packed, tmp_path, device, 48)


@torch.inference_mode()
def test_v4_cache_streams(packed):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    standalone = load_checkpoint(packed, dtype=torch.float16)
    production = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    ids = torch.tensor([[0, 0, 2, 7, 5, 8, 4, 2], [3, 1, 6, 8, 9, 4, 1, 0]])
    cache = oracle_cache = None
    for start, end in ((0, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)):
        mask = (ids[:, :end] != 0).long()
        got = standalone(ids[:, start:end], attention_mask=mask, cache=cache, use_cache=True)
        expected = production(ids[:, start:end], attention_mask=mask, cache=oracle_cache, use_cache=True)
        cache, oracle_cache = got.cache, expected.cache
        torch.testing.assert_close(got.logits, expected.logits, atol=1e-3, rtol=2e-3)
        assert set(cache.compressed) == {(1, "indexer"), (1, "compressor"), (2, "compressor")}
        for (index, name), state in cache.compressed.items():
            native = oracle_cache.layers[index].compressed_states[name]
            torch.testing.assert_close(state, native[:, : state.size(1)], atol=2e-3, rtol=2e-3)
        assert all(k.size(2) <= 3 for k, _ in cache.layers.values())


@torch.inference_mode()
def test_v4_chunk_crossing_compression_boundary(packed):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    standalone = load_checkpoint(packed, dtype=torch.float16)
    production = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    ids = torch.tensor([[0, 0, 2, 7, 5, 8, 4, 2], [3, 1, 6, 8, 9, 4, 1, 0]])
    mask = (ids != 0).long()
    prefix = standalone(ids[:, :4], attention_mask=mask[:, :4], use_cache=True)
    actual = standalone(ids[:, 4:], attention_mask=mask, cache=prefix.cache, use_cache=True).logits
    expected = production(ids, attention_mask=mask, use_cache=False).logits[:, 4:]
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-3)
