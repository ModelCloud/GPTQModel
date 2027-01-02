# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel_torch.decode_graph import DecodePlan, DecodeState
from gptqmodel_torch.kv_policy import KVBitsConfig, SealKVConfig
from gptqmodel_torch.paged_kv import PageCodec


def test_graph_rejects_cpu_and_dynamic_rotary_before_cuda_initialization(monkeypatch):
    config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                             max_position_embeddings=12288, rope_parameters={"rope_type": "dynamic"})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: pytest.fail("Unexpected CUDA access"))
    with pytest.raises(ValueError, match="fixed rotary"):
        DecodePlan.prepare(None, config, None, None, torch.device("cuda"))
    config.rope_parameters = None
    with pytest.raises(ValueError, match="SM80"):
        DecodePlan.prepare(None, config, None, None, torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
@torch.inference_mode()
def test_device_lengths_and_page_rollover():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 requires SM80")
    pytest.importorskip("cuda.bindings.driver")
    device = torch.device("cuda", torch.cuda.current_device())
    config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1,
                             max_position_embeddings=12288)
    torch.empty(1, device=device)  # Establish a CUDA context before NVRTC module loading.
    plan = DecodePlan(None, config, None, device)
    codec = PageCodec(SealKVConfig(bits=KVBitsConfig(4, 4)), device)
    codec.compact_page_size = 4096
    state = DecodeState(plan, 2, codec)
    module = SimpleNamespace(layer_idx=0, scaling=0.125)
    torch.manual_seed(196)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device)

    def tail():
        return SimpleNamespace(layers={(0, i): sample(2, 4096, 64) for i in range(2)})

    sealed = SimpleNamespace(layers=codec.pack_page(tail().layers))
    a = SimpleNamespace(position=0, first_page=0, pages=[tail()], cuda_tables={})
    b = SimpleNamespace(position=8191, first_page=0, pages=[sealed, tail()], cuda_tables={})
    q, k, v = sample(2, 4, 1, 64), sample(2, 2, 1, 64), sample(2, 2, 1, 64)
    graph = torch.cuda.CUDAGraph()
    for step, requests in enumerate(([a, b], [a, b], [b, a])):
        if step == 1:
            b.pages[-1].layers = codec.pack_page(b.pages[-1].layers)
            b.pages.append(SimpleNamespace(layers={}))
            b.cuda_tables.clear()
        for req in requests:
            req.tokens = [0] * (req.position + 1)
        state.bind(requests)
        for x in (q, k, v):
            x.normal_()
        if step == 0:
            with torch.cuda.graph(graph):
                state.visited = []
                out = state.sealkv_decode(module, q, k, v, None, {})
        graph.replay()
        for row, req in enumerate(requests):
            dense = []
            for slot, tensor in enumerate((k, v)):
                offset = req.position % 4096
                last = req.pages[-1].layers[0, slot]
                torch.testing.assert_close(last[:, offset], tensor[row, :, 0], rtol=0, atol=0)
                parts = [page.layers[0, slot].read() for page in req.pages[:-1]]
                dense.append(torch.cat([*parts, last[:, :offset + 1]], 1).repeat_interleave(2, 0).float())
            scores = q[row].float() @ dense[0].transpose(-1, -2) * module.scaling
            expected = scores.softmax(-1) @ dense[1]
            torch.testing.assert_close(out[row].transpose(0, 1).float(), expected, atol=2e-3, rtol=5e-3)
            req.position += 1


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
@torch.inference_mode()
def test_nf12_decode_graph_regroups_and_rebinds():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 requires SM80")
    pytest.importorskip("cuda.bindings.driver")
    from gptqmodel.models.execution import OptimizationConfig
    from gptqmodel.models.fusion import ContinuousProjections
    from gptqmodel.utils.nf12_serving import pack_tied_bf16
    from gptqmodel_torch.dispatch import ContinuousDispatch
    from gptqmodel_torch.kv_policy import BatchConfig, KVCacheConfig
    from tests.test_llama_local_port import local_model

    torch.manual_seed(107)
    model = local_model("llama", hidden_size=1024, intermediate_size=1024, num_hidden_layers=1,
                        num_attention_heads=16, num_key_value_heads=2, vocab_size=128, head_dim=64,
                        max_position_embeddings=8192, dtype=torch.bfloat16).cuda().eval()
    model.lm_head.weight = model.get_input_embeddings().weight
    pack_tied_bf16(model)
    policy = OptimizationConfig(fusion=True, trace_fusion=True, compile_decode=True, mode="reduce-overhead")
    model._execution_policy = policy
    runner = ContinuousProjections(policy)
    kv = KVCacheConfig(backend="paged", tokens_per_page=4096, quantization=SealKVConfig(bits=KVBitsConfig(4, 4)),
                       attn="gather")
    plan = DecodePlan.prepare(model, model.config, runner, kv, model.device)
    kwargs = {"device": model.device, "dtype": model.dtype, "kv": kv, "layer_count": 1, "model_masks": True,
                  "batching": BatchConfig(batch=2), "prefill_chunk_size": 128}
    eager = ContinuousDispatch(model, **kwargs)
    graphed = ContinuousDispatch(model, **kwargs, decode_plan=plan, projection_context=runner)
    for token in (13, 81):
        for dispatch in (eager, graphed):
            dispatch.submit(0, [1, token, 7], max_new_tokens=4)
            dispatch.submit(1, [1, 6, token], max_new_tokens=2)
        for _ in range(4):
            assert graphed.step() == eager.step()
        assert len(plan.buckets) == 2
    assert plan.replays == 6
    graphed.submit(2, [1, 2], max_new_tokens=3)
    graphed.step()
    model.model.norm.gain.nf12_packed = model.model.norm.gain.nf12_packed.clone()
    with pytest.raises(RuntimeError, match="storage changed"):
        graphed.step()
