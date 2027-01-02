# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 device index selection and end-to-end graph reuse."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.fusion import ContinuousProjections
from gptqmodel.models.ports.qwen4.decode_graph import Qwen4DecodeGraph
from gptqmodel.models.ports.runtime.moe import decode_experts
from gptqmodel_torch.graph_workspace import GraphTraits, GraphWorkspace
from gptqmodel_torch.qwen4_ops import Qwen4Indexer, apply_rotary_pos_emb


def test_graph_requires_unambiguous_kv_storage():
    for fixed, paged in ((False, False), (True, True)):
        traits = GraphTraits(False, paged, True, True, fixed_kv=fixed)
        with pytest.raises(ValueError, match="fixed"):
            GraphWorkspace("cpu", traits)


@pytest.fixture
def device():
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 BF16 CUDA required")
    pytest.importorskip("cuda.bindings.driver")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("batch", range(1, 9))
@torch.inference_mode()
def test_device_groups_and_tail(device, batch):
    from gptqmodel_torch.qwen4_index_cuda import IndexedState

    torch.manual_seed(31)
    config = SimpleNamespace(
        hidden_size=128,
        rms_norm_eps=1e-6,
        indexer=SimpleNamespace(head_dim=64, heads=2, compress_ratio=2, group_budget=2),
    )
    indexer = Qwen4Indexer(config, 0).eval().to(device=device, dtype=torch.bfloat16)
    length = 519
    state = IndexedState(batch, length, device, compact_kv=False)
    compact = IndexedState(batch, length, device)
    state.keys.normal_()
    state.values.normal_()
    compact.keys.copy_(state.keys)
    compact.values.copy_(state.values)
    hidden = torch.randn(batch, length, 128, device=device, dtype=torch.bfloat16)
    phases = tuple(torch.randn(batch, length, 32, device=device, dtype=torch.bfloat16) for _ in range(2))
    projected = indexer.index_qk_proj(hidden).unflatten(-1, (3, 64))
    queries = apply_rotary_pos_emb(
        indexer.q_norm(projected[..., :-1, :]), cos=phases[0], sin=phases[1], unsqueeze_dim=2
    )
    history = torch.cat((projected[..., -1, :], *phases), -1)
    # Seed the first 256 complete groups independently, then cross the
    # CUDA stripe boundary and exercise both odd and even query lengths.
    pairs = projected[:, :512, -1].reshape(batch, 256, 2, 64).float().mean(2).bfloat16()
    state.centers[:, :256].copy_(
        apply_rotary_pos_emb(indexer.k_norm(pairs)[:, None], cos=phases[0][:, :512:2], sin=phases[1][:, :512:2])[:, 0]
    )
    compact.centers[:, :256].copy_(state.centers[:, :256])
    for t in (*range(5), *range(512, length)):
        key, value = (torch.randn(batch, 2, 1, 64, device=device, dtype=torch.bfloat16) for _ in range(2))
        k, v, mask = state.attend(
            torch.tensor([t], device=device),
            indexer,
            hidden[:, t : t + 1],
            tuple(x[:, t : t + 1] for x in phases),
            key,
            value,
        )
        assert torch.equal(k[:, :, t : t + 1], key)
        assert torch.equal(v[:, :, t : t + 1], value)
        valid = torch.ones(t + 1, device=device, dtype=torch.bool)
        expected = torch.stack(
            [indexer._row_mask(q[t : t + 1], h[: t + 1], valid, None) for q, h in zip(queries, history)]
        )
        assert torch.equal(mask[:, 0, :, : t + 1], expected)
        assert not mask[..., t + 1 :].any()
        ck, cv, cm = compact.attend(
            torch.tensor([t], device=device),
            indexer,
            hidden[:, t : t + 1],
            tuple(x[:, t : t + 1] for x in phases),
            key,
            value,
        )
        assert cm.shape == (batch, 1, 1, 5)
        for dense, sparse in ((k, ck), (v, cv)):
            assert torch.equal(dense.masked_select(mask.transpose(-1, -2)), sparse.masked_select(cm.transpose(-1, -2)))
        # Independent dense FP64 attention over the original positions.
        q = queries[:, t : t + 1].transpose(1, 2)
        scores = q.double() @ k.double().transpose(-1, -2) / 8
        oracle = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v.double()
        result = torch.nn.functional.scaled_dot_product_attention(q, ck, cv, attn_mask=cm)
        torch.testing.assert_close(result.double(), oracle, atol=0.008, rtol=0.008)


@torch.inference_mode()
def test_qwen4_graph_prefill_rebind_and_capacity(device):
    from gptqmodel import OptimizationConfig
    from scripts.bench_tiny_qwen_moe import build

    wrapper = build(False)
    model = wrapper.model
    policy = OptimizationConfig(
        fusion=True, trace_fusion=True, compile_prefill=True, compile_decode=True, mode="reduce-overhead"
    )
    wrapper.optimize(policy)
    runner = ContinuousProjections(policy)
    runner.prefill_width = 128
    graph = Qwen4DecodeGraph(model, runner, 2, 136, compact_kv=False)
    with pytest.raises(ValueError):
        graph.decode(torch.ones(2, device=device, dtype=torch.long), 1)
    for length in (128, 127):
        ids = torch.randint(3, 1024, (2, length), device=device)
        cache = None
        with runner(True, 128):
            for part in ids.split(64, dim=1):
                eager = model(input_ids=part, cache=cache, use_cache=True, logits_to_keep=1)
                cache = eager.cache
        first = graph.prefill(ids, chunk_size=64)
        assert torch.equal(first, eager.logits[:, -1].argmax(-1))
        outputs = [first]
        with runner(False, 2), decode_experts(model.config):
            for _ in range(8):
                eager = model(input_ids=outputs[-1][:, None], cache=cache, use_cache=True, logits_to_keep=1)
                outputs.append(eager.logits[:, -1].argmax(-1))
        prefix = graph.decode(first, 3)
        suffix = graph.decode(prefix[-1], 5)
        assert torch.equal(torch.cat((prefix, suffix)), torch.stack(outputs[1:]))
        assert torch.equal(graph.state.layers[0].recurrent_states[0], cache.layers[0].recurrent_states[0])
        with pytest.raises(ValueError):
            graph.decode(first, 2)
    assert (graph.workspace.captures, graph.workspace.replays) == (1, 16)
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
    with pytest.raises(RuntimeError, match="storage changed"):
        graph.decode(first, 1)


@pytest.mark.parametrize("batch", [1, 8])
@torch.inference_mode()
def test_compact_graph_matches_direct_device_execution(device, batch):
    from gptqmodel import OptimizationConfig
    from scripts.bench_tiny_qwen_moe import build

    wrapper = build(False)
    model = wrapper.model
    policy = OptimizationConfig(
        fusion=True, trace_fusion=True, compile_prefill=True, compile_decode=True, mode="reduce-overhead"
    )
    wrapper.optimize(policy)
    runner = ContinuousProjections(policy)
    runner.prefill_width = batch * 128
    ids = torch.randint(3, 1024, (batch, 129), device=device)
    graph = Qwen4DecodeGraph(model, runner, batch, 137)
    first = graph.prefill(ids)
    actual = graph.decode(first, 8)
    token = graph.prefill(ids)
    expected = []
    runner.whole_decode = True
    try:
        with runner(False, batch), decode_experts(model.config):
            for _ in range(8):
                output = model(
                    input_ids=token[:, None],
                    position_ids=graph.state.position.expand(batch, 1),
                    cache=graph.state,
                    use_cache=True,
                    logits_to_keep=1,
                )
                token = output.logits[:, -1].argmax(-1)
                expected.append(token)
                graph.state.position.add_(1)
    finally:
        runner.whole_decode = False
    assert torch.equal(actual, torch.stack(expected))
