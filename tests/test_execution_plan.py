# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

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
    if device == "cpu":
        x = torch.randn(1, 1, 64, dtype=dtype)
        assert group._trace_projection(x) is None
        if family == "gate_up":
            compiled = torch.compile(group.parent, backend="eager", fullgraph=True)
            torch.testing.assert_close(compiled(x), group.parent_forward(x))
        return
    if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native INT4 projection requires NVIDIA SM80 or newer")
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


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@pytest.mark.parametrize("k", [64, 264, 4096])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_compiled_projection_strided_groups(k, dtype):
    from gptqmodel.nn_modules.qlinear._projection_op import project_int4_group

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native INT4 projection requires NVIDIA SM80 or newer")
    torch.manual_seed(17)
    x = torch.randn(35, k, device="cuda", dtype=dtype)
    operands = []
    for width in (72, 24, 40):
        def words(rows, cols):
            return torch.randint(-2**31, 2**31, (rows, cols + 8), device="cuda", dtype=torch.int32)[:, :cols]

        operands.extend((
            words(k // 8, width), words(5, width // 8),
            torch.randn(5, width, device=x.device, dtype=x.dtype) / (512 if k == 4096 else 64),
            torch.randint(0, 5, (k,), device=x.device, dtype=torch.int32),
            torch.randn(width, device=x.device, dtype=x.dtype),
        ))
    compiled = torch.compile(project_int4_group, fullgraph=True)
    expected = []
    shifts = torch.arange(0, 32, 4, device=x.device)
    for i in range(0, len(operands), 5):
        w, z, scales, groups, bias = operands[i:i + 5]
        codes = ((w[:, None, :] >> shifts[:, None]) & 15).reshape(k, -1)
        zeros = ((z[..., None] >> shifts) & 15).reshape_as(scales)
        weight = ((codes - zeros[groups]) * scales[groups].float()).to(dtype)
        expected.append((x.double() @ weight.double() + bias.double()).to(dtype))
    torch.testing.assert_close(compiled(x, operands), torch.cat(expected, dim=1))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@pytest.mark.parametrize("tokens,fallback", [(1, False), (7, False), (7, True), (33, False), (33, True)])
@torch.inference_mode()
def test_native_projection_wide_bias(tokens, fallback, monkeypatch):
    from gptqmodel.nn_modules.qlinear import _projection_op as op

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native INT4 projection requires NVIDIA SM80 or newer")
    # Force an uneven tile crossing the boundary between the two projections.
    monkeypatch.setattr(op, "_MAX_TILE_BYTES", 512 * 2 * 128)
    offsets = []
    if fallback:
        class Interrupted:
            def project(self, x, weight, bias, out, offset, width, *rest):
                offsets.append(offset)
                if offset:
                    raise torch.cuda.OutOfMemoryError("simulated second tile allocation")
                out[:, :width].fill_(float("nan"))

        monkeypatch.setattr(op, "_blas", lambda device: Interrupted())
    x = torch.full((tokens, 512), 128.0, device="cuda", dtype=torch.float16)
    operands = []
    for width in (104, 56):
        operands.extend((
            torch.full((64, width), 0x11111111, device="cuda", dtype=torch.int32),
            torch.zeros((4, width // 8), device="cuda", dtype=torch.int32),
            torch.ones((4, width), device="cuda", dtype=x.dtype),
            torch.arange(512, device="cuda", dtype=torch.int32) // 128,
            torch.full((width,), -60000, device="cuda", dtype=x.dtype),
        ))
    # The pre-bias sum of 65536 overflows FP16. All routes must add bias first.
    actual = op.project_int4_group(x, operands)
    torch.testing.assert_close(actual, torch.full_like(actual, 5536), rtol=0, atol=0)
    if fallback:
        assert offsets == [0, 128]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@torch.inference_mode()
def test_trace_uses_declared_input_index_and_widths():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native INT4 projection requires NVIDIA SM80 or newer")
    wrapper, _ = _wrapper(device="cuda", automatic=False)
    wrapper.optimize(OptimizationConfig(fusion=True, trace_fusion=True))
    group = wrapper._fusion_plan.groups[0]
    x = torch.randn(1, 1, 64, device="cuda", dtype=torch.float16)
    expected = group._trace_projection(x)
    assert expected is not None
    group.kernel = replace(group.kernel, shared_input_index="channel_map")
    assert group._trace_projection(x) is None
    for leaf in group.modules:
        leaf.register_buffer("channel_map", leaf.g_idx.clone())
    compiled = torch.compile(group._trace_projection, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), expected)
    group.kernel = replace(group.kernel, compiled_projection_bits=frozenset())
    assert compiled(x) is None


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@pytest.mark.parametrize("tokens", [1, 32])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_bias_free_projection_preserves_checkpoint_scale_precision(tokens, dtype):
    from gptqmodel.nn_modules.qlinear._projection_op import project_int4_group

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native INT4 projection requires NVIDIA SM80 or newer")
    torch.manual_seed(17)
    k = 2048
    x = torch.randn(tokens, k, device="cuda", dtype=dtype)
    operands, expected = [], []
    shifts = torch.arange(0, 32, 4, device=x.device)
    for width in (2048, 512, 512):
        w = torch.randint(-2**31, 2**31, (k // 8, width), device=x.device, dtype=torch.int32)
        z = torch.full((16, width // 8), -2004318072, device=x.device, dtype=torch.int32)
        scales = torch.empty((16, width), device=x.device, dtype=torch.float16).uniform_(0.001, 0.004)
        groups = torch.randperm(k, device=x.device, dtype=torch.int32) // 128
        operands.extend((w, z, scales, groups, x.new_empty(0)))
        codes = ((w[:, None, :] >> shifts[:, None]) & 15).reshape(k, -1)
        decoded = ((codes - 8) * scales[groups].float()).to(dtype)
        expected.append((x.double() @ decoded.double()).to(dtype))
    actual = project_int4_group(x, operands)
    torch.testing.assert_close(actual, torch.cat(expected, dim=1))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@torch.inference_mode()
def test_bias_free_generation_reuses_separate_phase_graphs():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native INT4 projection requires NVIDIA SM80 or newer")
    wrapper, _ = _wrapper(device="cuda", automatic=False)
    model = wrapper.model
    for layer in model.model.layers:
        for leaf in (layer.self_attn.q, layer.self_attn.k, layer.self_attn.v, layer.mlp.gate, layer.mlp.up):
            leaf.bias = None
    ids = torch.tensor([[1, 2, 3]], device="cuda")

    def generate():
        return model.generate(ids, min_new_tokens=3, max_new_tokens=3, cache_implementation="static",
                              do_sample=False, **wrapper._generation_compile_kwargs({}))

    wrapper.optimize(OptimizationConfig())
    expected = generate()
    wrapper.optimize(OptimizationConfig(
        fusion=True, trace_fusion=True, compile_prefill=True, compile_decode=True, backend="eager",
    ))
    assert torch.equal(generate(), expected)
    prefill, decode = model._prefill_compile_cache[1], model._compiled_call
    assert prefill is not decode
    assert model._last_compile_config.dynamic is False
    assert torch.equal(generate(), expected)
    assert model._prefill_compile_cache[1] is prefill and model._compiled_call is decode
    assert not any(getattr(fn, "_gptq_compile_state", {}).get("fallback") for fn in (prefill, decode))


@pytest.mark.parametrize("capacity", [1, 2, 5])
def test_continuous_projection_ranges(capacity):
    from gptqmodel.models.fusion import ContinuousProjections, _continuous_projection

    policy = OptimizationConfig(compile_prefill=True, compile_decode=True, backend="eager")
    runner = ContinuousProjections(policy)
    weight = torch.randn(16, 8)
    for prefill, width in [(True, 3), (False, 1)]:
        with runner(prefill, capacity * width):
            current, phase, limit = _continuous_projection.get()
            for batch in range(capacity, 0, -1):
                x = torch.randn(batch, width, 16)
                y = current.project(torch.mm, x, weight, phase, limit)
                torch.testing.assert_close(y, x @ weight)
        assert _continuous_projection.get() is None
    assert {key[0] for key in runner.graphs} == {True, False}


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_continuous_native_projection_regions(dtype):
    from gptqmodel.models.fusion import ContinuousProjections

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native INT4 projection requires NVIDIA SM80 or newer")
    wrapper, _ = _wrapper(dtype=dtype, device="cuda", automatic=False, canonical=True, hidden_size=512)
    layer = wrapper.model.model.layers[0]
    mlp = layer.mlp
    inputs = [torch.randn(1, m, 512, device="cuda", dtype=dtype) for m in (1, 2)]
    expected = [mlp(x) for x in inputs]
    policy = OptimizationConfig(fusion=True, trace_fusion=True, compile_prefill=True,
                                compile_decode=True, mode="reduce-overhead")
    wrapper.optimize(policy)
    runner = ContinuousProjections(policy)
    group = next(g for g in wrapper._fusion_plan.groups if g.parent is mlp)
    for prefill in (True, False):
        with runner(prefill, 2):
            for x, oracle in zip(inputs, expected):
                actual = mlp(x)
                assert group._stripe.down is not None
                torch.testing.assert_close(actual, oracle, atol=0.002, rtol=0.002)
                # Replay must consume new values and leave previously returned outputs intact.
                saved = actual.clone()
                other = mlp(-x)
                assert not torch.equal(other, actual)
                assert torch.equal(actual, saved)
    assert (runner.captures, runner.replays) == (4, 8)
    with runner(False, 2):
        previous = group._stripe
        mlp.down.bias = torch.ones_like(mlp.down.bias)
        changed = mlp(inputs[0])
        assert group._stripe is not previous
        assert runner.captures == 5
        torch.testing.assert_close(changed, mlp.down(mlp.act_fn(mlp.gate(inputs[0])) * mlp.up(inputs[0])),
                                   atol=0.002, rtol=0.002)
        calls = []
        hook = mlp.down.register_forward_hook(lambda *args: calls.append(True))
        mlp(inputs[0])
        hook.remove()
        assert calls == [True]
        mlp.gate.clear_weight_cache()
        assert group._stripe is None


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_projection_graph_range_uses_native_geometry(dtype):
    from gptqmodel.models.fusion import ContinuousProjections

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native INT4 projection requires NVIDIA SM80 or newer")
    policy = OptimizationConfig(fusion=True, trace_fusion=True, compile_decode=True, mode="reduce-overhead")
    runner = ContinuousProjections(policy)
    limit = runner.decode_traits.max_rows
    wrapper, _ = _wrapper(dtype=dtype, device="cuda", automatic=False, canonical=True, hidden_size=512)
    mlp = wrapper.model.model.layers[0].mlp
    inputs = [torch.randn(rows, 1, 512, device="cuda", dtype=dtype) for rows in range(1, limit + 1)]
    expected = [mlp(x) for x in inputs]
    wrapper.optimize(policy)
    with runner(False, limit):
        for x, oracle in zip(inputs, expected, strict=True):
            torch.testing.assert_close(mlp(x), oracle, atol=0.002, rtol=0.002)
        assert runner.captures == limit
        for x, oracle in reversed(list(zip(inputs, expected, strict=True))):
            torch.testing.assert_close(mlp(x), oracle, atol=0.002, rtol=0.002)
    assert (runner.captures, runner.replays) == (limit, 2 * limit)
    group = next(g for g in wrapper._fusion_plan.groups if g.parent is mlp)
    with pytest.raises(ValueError, match="geometry"):
        group._stripe(inputs[-1].new_empty(limit + 1, 1, 512))
