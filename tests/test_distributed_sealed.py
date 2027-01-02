# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.distributed.pipeline import PipelineStage
from gptqmodel.distributed.sealed import stage_cache
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel_torch.kv_policy import KVCacheConfig, SealKVConfig


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA")
@torch.inference_mode()
def test_page_rollover_and_compaction():
    device = torch.device("cuda", 0)
    context = SimpleNamespace(device=device, topology=SimpleNamespace(pp_rank=0, pp_size=1, tp_size=1))
    config = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=128, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=64, num_hidden_layers=1, max_position_embeddings=8192)
    torch.manual_seed(100)
    model = LlamaForCausalLM(config).eval().to(device, torch.bfloat16)
    stage = PipelineStage(model, context)
    policy = KVCacheConfig(backend="paged", tokens_per_page=4096, quantization=SealKVConfig())
    cache = stage_cache(stage, policy)
    ids = torch.randint(0, 128, (2, 4098), device=device)
    for start, end in [(0, 4095), (4095, 4096), (4096, 4097)]:
        logits, cache = stage.forward(ids[:, start:end], cache=cache)
        assert cache.get_seq_length() == end and logits.isfinite().all()
    assert len(cache.rows[0].pages) == 2
    cache.batch_select_indices(torch.tensor([1]))
    logits, cache = stage.forward(ids[1:, -1:], cache=cache)
    assert logits.isfinite().all() and cache.length == 4098
    independent = stage_cache(stage, policy)
    _, independent = stage.forward(ids[1:, :4096], cache=independent)
    _, independent = stage.forward(ids[1:, 4096:4097], cache=independent)
    expected, _ = stage.forward(ids[1:, -1:], cache=independent)
    torch.testing.assert_close(logits, expected, atol=0.01, rtol=0.01)
    with pytest.raises(ValueError, match="4096"):
        stage_cache(stage, KVCacheConfig(backend="paged", quantization=SealKVConfig()))


def test_dynamic_cache_is_default():
    assert stage_cache(None, KVCacheConfig()) is None
    with pytest.raises(ValueError, match="SealKV"):
        stage_cache(None, KVCacheConfig(backend="static"))
