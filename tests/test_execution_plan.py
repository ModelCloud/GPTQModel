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
