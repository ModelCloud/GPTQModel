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


@pytest.mark.parametrize("capacity,kernel_limit,expected", [(1, 8, 1), (4, 8, 4), (12, 8, 8), (8, 3, 3)])
def test_decode_range_intersects_scheduler_and_projection_traits(capacity, kernel_limit, expected):
    from gptqmodel_torch.dispatch import ContinuousDispatch
    from gptqmodel_torch.kv_policy import BatchConfig, KVCacheConfig

    plan = DecodePlan.__new__(DecodePlan)
    plan.runner = SimpleNamespace(decode_traits=SimpleNamespace(max_rows=kernel_limit))
    plan.max_tokens = 32768
    dispatch = ContinuousDispatch(
        None, device="cpu", layer_count=1, dtype=torch.bfloat16, decode_plan=plan,
        batching=BatchConfig(batch=capacity),
        kv=KVCacheConfig(backend="paged", tokens_per_page=4096, quantization=SealKVConfig()),
    )
    assert tuple(dispatch.decode_plan.batch_sizes) == tuple(range(1, expected + 1))
    req = SimpleNamespace(position=20, prompt_length=20, context=None, selection=None)
    assert not plan.accepts([])
    assert plan.accepts([req] * expected)
    assert not plan.accepts([req] * (expected + 1))
    req.position = 19
    assert not plan.accepts([req])


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
@pytest.mark.parametrize("batch", range(1, 9))
@torch.inference_mode()
def test_device_lengths_and_page_rollover(batch):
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
    state = DecodeState(plan, batch, codec)
    module = SimpleNamespace(layer_idx=0, scaling=0.125)
    torch.manual_seed(196)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device)

    def tail():
        return SimpleNamespace(layers={(0, i): sample(2, 4096, 64) for i in range(2)})

    sealed = SimpleNamespace(layers=codec.pack_page(tail().layers))
    short = [SimpleNamespace(position=i * 257, first_page=0, pages=[tail()], cuda_tables={})
             for i in range(batch - 1)]
    b = SimpleNamespace(position=8191, first_page=0, pages=[sealed, tail()], cuda_tables={})
    q, k, v = sample(batch, 4, 1, 64), sample(batch, 2, 1, 64), sample(batch, 2, 1, 64)
    graph = torch.cuda.CUDAGraph()
    for step, requests in enumerate(([*short, b], [*short, b], [b, *short])):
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
        state.visited = []
        direct = state.sealkv_decode(module, q, k, v, None, {})
        assert torch.equal(out, direct)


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
                  "batching": BatchConfig(batch=8), "prefill_chunk_size": 128}
    eager = ContinuousDispatch(model, **kwargs)
    graphed = ContinuousDispatch(model, **kwargs, decode_plan=plan, projection_context=runner)
    for token in (13, 81):
        for dispatch in (eager, graphed):
            for i in range(8):
                dispatch.submit(i, [1, token, 7 + i], max_new_tokens=2 + i)
        for _ in range(9):
            assert graphed.step() == eager.step()
        assert set(plan.buckets) == set(range(1, 9))
    assert plan.replays == 16
    assert graphed.graph_stats()["decode"] == {"captures": 8, "replays": 16}
    assert all(not any(counts.values()) for counts in eager.graph_stats().values())
    graphed.submit(2, [1, 2], max_new_tokens=3)
    graphed.step()
    model.model.norm.gain.nf12_packed = model.model.norm.gain.nf12_packed.clone()
    with pytest.raises(RuntimeError, match="storage changed"):
        graphed.step()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
@torch.inference_mode()
def test_seal_graph_reuses_workspace_and_preserves_previous_pages():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 requires SM80")
    pytest.importorskip("cuda.bindings.driver")
    from gptqmodel.utils.sealkv_trellis import CudaPageCodec

    device = torch.device("cuda", torch.cuda.current_device())
    config = SealKVConfig(bits=KVBitsConfig(4, 4))
    eager = PageCodec(config, device, CudaPageCodec())
    graph = PageCodec(config, device, CudaPageCodec())
    graph.compact_page_size = 4096
    graph.capture_sealing = True
    previous = []
    for i in range(2):
        layers = {(0, slot): torch.randn(2, 4096, 64, device=device, dtype=torch.bfloat16) * i
                  for slot in range(2)}
        actual = graph.pack_page(layers)
        expected = eager.pack_page(layers)
        for key in layers:
            for packed, ref in zip(actual[key].fields, expected[key].fields, strict=True):
                previous.append((packed, ref))
        for packed, ref in previous:
            assert torch.equal(packed, ref)
    assert graph.seal_workspace.captures == 1
    assert graph.seal_workspace.replays == 4


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
@torch.inference_mode()
def test_full_width_projection_replay_and_tail():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 requires SM80")
    pytest.importorskip("cuda.bindings.driver")
    from gptqmodel.models.execution import OptimizationConfig
    from gptqmodel.models.fusion import ContinuousProjections
    from tests.module_tree.test_llama_fusion import _wrapper

    wrapper, _ = _wrapper(dtype=torch.bfloat16, device="cuda", automatic=False, canonical=True, hidden_size=512)
    mlp = wrapper.model.model.layers[0].mlp
    inputs = [torch.randn(1, n, 512, device="cuda", dtype=torch.bfloat16) for n in (128, 128, 31)]
    policy = OptimizationConfig(fusion=True, trace_fusion=True, compile_prefill=True, mode="reduce-overhead")
    wrapper.optimize(policy)
    runner = ContinuousProjections(policy)
    runner.prefill_width = 128
    results = []
    for x in inputs:
        with runner(True, x.size(1)):
            results.append(mlp(x))
    assert len(runner.prefill_regions) == 1
    workspace, = runner.prefill_workspaces.values()
    assert (workspace.captures, workspace.replays) == (1, 2)
    reference = ContinuousProjections(policy)
    for x, result in zip(inputs, results, strict=True):
        with reference(True, x.size(1)):
            torch.testing.assert_close(result, mlp(x), rtol=0, atol=0)


def _tiny_qwen3_moe():
    from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(hidden_size=256, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=64, vocab_size=128, moe_intermediate_size=128, num_experts=4,
                            num_experts_per_tok=2, max_position_embeddings=8192)
    return Qwen3MoeForCausalLM(config).eval()


def test_qwen3_moe_requires_fixed_shape_expert_decode():
    model = _tiny_qwen3_moe()
    model.set_experts_implementation("eager")
    assert not model.text_traits.device_paged_decode
    for backend in ("grouped_mm", "batched_mm"):
        model.set_experts_implementation(backend)
        assert model.text_traits.device_paged_decode
    model.config.output_router_logits = True
    assert not model.text_traits.device_paged_decode
    model.config.output_router_logits = False
    model.config.sliding_window = 64
    assert not model.text_traits.device_paged_decode
    model.config.sliding_window = None
    model.model.layers[0].mlp.experts = torch.nn.ModuleList()
    assert not model.text_traits.device_paged_decode


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
@torch.inference_mode()
def test_qwen3_moe_decode_replays_changing_expert_routes(monkeypatch):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 requires SM80")
    pytest.importorskip("cuda.bindings.driver")
    from gptqmodel.models.execution import OptimizationConfig
    from gptqmodel.models.fusion import ContinuousProjections
    from gptqmodel_torch.dispatch import ContinuousDispatch
    from gptqmodel_torch.graph_workspace import GraphWorkspace
    from gptqmodel_torch.kv_policy import BatchConfig, KVCacheConfig

    torch.manual_seed(177)
    model = _tiny_qwen3_moe().cuda().bfloat16()
    model.set_experts_implementation("grouped_mm")
    policy = OptimizationConfig(fusion=True, trace_fusion=True, compile_decode=True, mode="reduce-overhead")
    model._execution_policy = policy
    kv = KVCacheConfig(backend="paged", tokens_per_page=4096, quantization=SealKVConfig(bits=KVBitsConfig(4, 4)),
                       attn="gather")

    def dispatcher():
        runner = ContinuousProjections(policy)
        plan = DecodePlan.prepare(model, model.config, runner, kv, model.device)
        return ContinuousDispatch(model, device=model.device, dtype=model.dtype, kv=kv, layer_count=1, model_masks=True,
                                  batching=BatchConfig(batch=8), prefill_chunk_size=128, decode_plan=plan, projection_context=runner)

    def generate(dispatch):
        for i in range(8):
            dispatch.submit(i, [1, 4 + i, 12 + i], max_new_tokens=i + 2)
        return [dispatch.step() for _ in range(9)]

    # Execute identical device attention and expert dispatch without CUDA capture.
    with monkeypatch.context() as patch:
        patch.setattr(GraphWorkspace, "capture", lambda self, launch: launch)

        def direct(self, launch, result):
            launch()
            return self.buffers[result]

        patch.setattr(GraphWorkspace, "replay", direct)
        expected = generate(dispatcher())
    dispatch = dispatcher()
    assert generate(dispatch) == expected
    assert generate(dispatch) == expected
    assert dispatch.graph_stats()["decode"] == {"captures": 8, "replays": 16}
    dispatch.submit(0, [4, 5], max_new_tokens=2)
    dispatch.step()
    model.set_experts_implementation("eager")
    with pytest.raises(RuntimeError, match="execution policy changed"):
        dispatch.step()
