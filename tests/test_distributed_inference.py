# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node=8 tests/test_distributed_inference.py."""

import os

import pytest
import torch

from gptqmodel import DistributedConfig, DistributedInference, DistributedScheduler, ParallelContext
from gptqmodel.models.execution import OptimizationConfig
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM


def _model(device):
    torch.manual_seed(101)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, tie_word_embeddings=True)
    config.resolved_attn = "sdpa"
    return LlamaForCausalLM(config).eval().to(device)


@torch.inference_mode()
def exercise(context, *, graphs=False):
    model = _model(context.device)
    ids = torch.arange(1, 21, device=context.device).view(5, 4)
    reference = ids
    for _ in range(4):
        logits = model(input_ids=reference, logits_to_keep=1, use_cache=False).logits
        reference = torch.cat([reference, logits.argmax(-1)], dim=1)
    policy = OptimizationConfig(
        fusion=True, compile_prefill=graphs, compile_decode=graphs, backend="cudagraphs",
    )
    engine = DistributedInference(model, context, optimization=policy)
    report = engine.rank_report()
    assert report["dense_kv_bytes_per_token"] == 2 * 16 * 4 * sum(engine.plan.kv_heads)
    assert report["pipeline_send_bytes_per_token"] == (0 if engine.stage.last else 64 * 4)
    assert report["model_storage_bytes"] > 0
    for batch in (5, 1):
        output = engine.generate(ids[:batch], max_new_tokens=4)
        torch.testing.assert_close(output, reference[:batch])
    torch.testing.assert_close(engine.generate(ids, max_new_tokens=4, microbatch_size=2), reference)
    assert engine.plan.layer_range == engine.stage.layer_range
    assert len(engine.plan.kv_heads) == len(engine.stage.layer_range)
    stochastic = engine.generate(ids, max_new_tokens=4, temperature=0.7, seed=7)
    torch.testing.assert_close(stochastic, engine.generate(ids, max_new_tokens=4, temperature=0.7, seed=7))
    queue = DistributedScheduler(engine, max_batch_size=3, max_cache_tokens=64)
    rank = context.topology.rank
    if rank == 0:
        for i, row in enumerate(ids):
            queue.submit(str(i), row, max_new_tokens=4)
    received = {str(i): [] for i in range(5)}
    step = 0
    while queue.running():
        updates = queue.step()
        if rank == 0:
            for key, token in updates.items():
                received[key].append(token)
            if not step:
                assert queue.cancel("0")
                queue.submit("replacement", ids[0, :2], max_new_tokens=2, temperature=0.7, seed=7)
                received["replacement"] = []
        step += 1
        assert step < 12
    if rank == 0:
        assert len(received["0"]) == 1
        assert len(received["replacement"]) == 2
        assert all(received[str(i)] == reference[i, 4:].tolist() for i in range(1, 5))
    if graphs:
        shared = {}
        for index in engine.stage.layer_range:
            routes = engine.stage.decoder.layers[index].mlp.forward.routes
            assert set(routes) == {"prefill", "decode"}
            for phase, route in routes.items():
                assert shared.setdefault(phase, route.workspace) is route.workspace
                assert route.workspace.captures == len(engine.stage.layer_range)
        assert shared["prefill"] is not shared["decode"]
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.generate(ids, max_new_tokens=1)


def test_serial_execution():
    context = ParallelContext.create(DistributedConfig("data", 1), device="cpu")
    exercise(context)


if __name__ == "__main__":
    sizes = tuple(DistributedConfig(mode, int(os.environ.get(axis, 2)))
                  for mode, axis in (("pipeline", "PP"), ("data", "DP"), ("tensor", "TP")))
    ctx = ParallelContext.create(sizes)
    try:
        exercise(ctx, graphs=ctx.device.type == "cuda")
        print(f"Validated rank {ctx.topology.rank}", flush=True)
    finally:
        ctx.close()
