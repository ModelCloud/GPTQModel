# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node 2 tests/test_distributed_pipeline_stage.py."""

import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from gptqmodel.distributed.pipeline import PipelineStage, stage_layers
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.native.qwen3.configuration_qwen3 import Qwen3Config
from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3ForCausalLM


def test_uneven_stages():
    assert [list(stage_layers(5, 3, i)) for i in range(3)] == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValueError):
        stage_layers(1, 2, 1)


@pytest.mark.parametrize("tied", [False, True])
def test_middle_stage(tied):
    model = LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                                         num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=3,
                                         tie_word_embeddings=tied))
    stage = PipelineStage(model, SimpleNamespace(topology=SimpleNamespace(pp_size=3, pp_rank=1)))
    assert stage.layer_range == range(1, 2)
    assert all(key.startswith("model.layers.1.") for key, _ in model.named_parameters())


@torch.inference_mode()
def compare(context, config, head, tied):
    torch.manual_seed(77)
    model = head(config(vocab_size=128, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                        head_dim=8, num_key_value_heads=2, num_hidden_layers=3,
                        tie_word_embeddings=tied)).eval().to(context.device)
    tokens = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], device=context.device)
    expected = model(input_ids=tokens, use_cache=False).logits
    stage = PipelineStage(model, context)
    cache = None
    for start, stop in [(0, 3), (3, 4), (4, 5)]:
        logits, cache = stage.forward(tokens[:, start:stop], cache=cache)
        assert cache.get_seq_length() == stop
        assert len(cache.layers) == len(stage.layer_range)
        if stage.last:
            torch.testing.assert_close(logits, expected[:, stop-1:stop], atol=1e-5, rtol=1e-5)
        else:
            assert logits is None


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        ctx = SimpleNamespace(topology=SimpleNamespace(pp_rank=rank, pp_size=dist.get_world_size()),
                              prev_rank=rank-1, next_rank=rank+1, device=torch.device("cuda", local_rank)
                              if cuda else torch.device("cpu"), pp_group=dist.group.WORLD)
        for config, head in [(LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)]:
            for tied in (False, True):
                compare(ctx, config, head, tied)
                print(rank, head.__name__, tied, "passed")
    finally:
        dist.destroy_process_group()
