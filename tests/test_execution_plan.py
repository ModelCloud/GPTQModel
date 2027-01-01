# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import OptimizationConfig
from tests.module_tree.test_llama_fusion import _wrapper


@torch.inference_mode()
def test_phase_switch_keeps_outputs_and_clears_cache():
    wrapper, _ = _wrapper(automatic=False)
    ids = torch.tensor([[1, 2, 3]])
    model = wrapper.model
    expected = model(ids).logits
    wrapper.optimize(OptimizationConfig(fusion=True))
    assert wrapper.execution_plan().routes.fusion_groups
    assert wrapper._generation_compile_kwargs({})["disable_compile"]
    torch.testing.assert_close(model(ids).logits, expected)
    assert wrapper.execution_plan().routes.fused_calls
    wrapper.optimize(OptimizationConfig(compile_prefill=True, backend="eager"))
    assert not wrapper.execution_plan().routes.fusion_groups
    torch.testing.assert_close(model.prefill_call()(ids).logits, expected)
    assert "installed" in wrapper.execution_plan().routes.prefill
    wrapper.optimize(OptimizationConfig(compile_decode=True, backend="eager"))
    assert not hasattr(model, "_prefill_compile_cache")
    assert wrapper._generation_compile_kwargs({})["compile_config"].backend == "eager"
    assert wrapper.execution_plan().routes.prefill == "eager"


@torch.inference_mode()
def test_prefill_generation_and_explicit_disable():
    wrapper, _ = _wrapper(automatic=False)
    model = wrapper.model
    ids = torch.tensor([[1, 2, 3]])
    expected = model.generate(ids, max_new_tokens=2, disable_compile=True)
    wrapper.optimize(OptimizationConfig(compile_prefill=True, backend="eager"))
    model.generate(ids, max_new_tokens=2, disable_compile=True)
    assert not hasattr(model, "_prefill_compile_cache")
    actual = model.generate(ids, max_new_tokens=2, **wrapper._generation_compile_kwargs({}))
    assert torch.equal(expected, actual)
    assert hasattr(model, "_prefill_compile_cache")
    assert not hasattr(model, "_compiled_call")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA static cache")
@torch.inference_mode()
def test_cuda_fusion_runs_only_in_uncompiled_phases():
    wrapper, _ = _wrapper(device="cuda:0", automatic=False)
    ids = torch.tensor([[1, 2, 3]], device="cuda")

    def generate():
        return wrapper.model.generate(
            ids, min_new_tokens=3, max_new_tokens=3, cache_implementation="static",
            do_sample=False, **wrapper._generation_compile_kwargs({}),
        )

    wrapper.optimize(OptimizationConfig())
    expected = generate()
    for prefill, decode, eager_steps in [(True, False, 2), (False, True, 1), (True, True, 0)]:
        wrapper.optimize(OptimizationConfig(
            fusion=True, compile_prefill=prefill, compile_decode=decode, backend="eager",
        ))
        assert torch.equal(generate(), expected)
        routes = wrapper.execution_plan().routes
        assert routes.fusion_groups > 0
        assert routes.fused_calls == eager_steps * routes.fusion_groups


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("family", ["gate_up", "qkv"])
@torch.inference_mode()
def test_traceable_projection(device, dtype, family):
    wrapper, _ = _wrapper(device=device, dtype=dtype, automatic=False)
    wrapper.optimize(OptimizationConfig(fusion=True, trace_fusion=True, compile_prefill=True, backend="eager"))
    group = next(group for group in wrapper._fusion_plan.groups if group.decision.family == family)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(str(gm.graph))
        return gm.forward

    target = group.parent if family == "gate_up" else group._trace_projection
    compiled = torch.compile(target, backend=backend, fullgraph=True)
    for rows in (1, 128):
        x = torch.randn(1, rows, 64, device=device, dtype=dtype)
        expected = group.parent_forward(x) if family == "gate_up" else tuple(m(x) for m in group.modules)
        actual = compiled(x)
        torch.testing.assert_close(actual, expected)
        assert "project_int4_group" in graphs[-1]
        group.modules[0].bias.add_(0.125)


def test_workspace_lifetimes():
    from gptqmodel.utils.workspace import scratch, stream_locks, tile_width

    template = scratch((8,), device="cpu", dtype=torch.int32, zero=True)
    cache = {}
    first = stream_locks(cache, 1, template)
    assert stream_locks(cache, 1, template) is first
    assert stream_locks(cache, 2, template) is not first
    assert stream_locks(cache, 1, template[:4]).numel() == 4
    assert tile_width(512, 128, 2, 2, 65536) == 128
    with pytest.raises(ValueError):
        tile_width(512, 128, 2, 2, 1)


@torch.inference_mode()
def test_replacing_projection_policy():
    wrapper, _ = _wrapper(automatic=False)
    wrapper.optimize(OptimizationConfig(fusion=True, trace_fusion=True, stream_workspace_bytes=16384))
    plan = wrapper.fuse()
    assert plan.groups and all(group.trace_fusion for group in plan.groups)
    leaf = plan.groups[0].modules[0]
    assert leaf.stream_workspace_bytes == 16384
    wrapper.optimize(OptimizationConfig(fusion=True))
    assert leaf.stream_workspace_bytes is None
    assert not any(group.trace_fusion for group in wrapper._fusion_plan.groups)
