# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import GPTQConfig, IterativeGPTQConfig, OffloadConfig
from gptqmodel.quantization import gptq_cuda, iterative_gptq
from gptqmodel.quantization.iterative_gptq import IterativeGPTQ
from gptqmodel.quantization.iterative_nfx import PackedRows, pack_rows
from gptqmodel.quantization.quantizer import _mse_shrink_grid


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")


@pytest.fixture(scope="module")
def ops():
    residuals = gptq_cuda.iterative_residuals_op()
    dot = gptq_cuda.iterative_group_dot_op()
    return residuals, dot


@pytest.mark.parametrize("rows,groups", [(1, 1), (7, 3), (32, 16), (1024, 8)])
def test_group_dot_strided_tail(ops, rows, groups):
    _, dot = ops
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        a = torch.randn(rows, groups, 128, device="cuda", dtype=torch.double)
        b = torch.randint(-8, 8, (rows, groups + 1, 128), dtype=torch.int8, device="cuda")[:, 1:]
        expected = (a * b).sum(-1)
        assert torch.equal(dot(a, b), expected)
        assert torch.equal(dot(a, b), expected)


@pytest.mark.parametrize("maxq", [7, 15])
@pytest.mark.parametrize("weighted", [False, True])
def test_grid_residuals_and_winners(ops, maxq, weighted):
    residuals, _ = ops
    x = torch.randn(17, 256, device="cuda")[:, :128]
    x[0, :4] = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=x.device)
    scales = torch.rand(9, 17, device=x.device)
    scales[:2] = 1
    zeros = torch.full_like(scales, (maxq + 1) // 2)
    weights = torch.rand(128, device=x.device) if weighted else None
    norm = torch.full((17,), 2.0, device=x.device)
    lo, hi = (torch.ones_like(scales), zeros + 1) if weighted else (None, None)
    codes = (x / scales[..., None]).round() + zeros[..., None]
    codes = codes.clamp(lo[..., None], hi[..., None]) if weighted else codes.clamp(0, maxq)
    expected = ((((codes - zeros[..., None]) * scales[..., None]) - x).abs() / 2).square()
    if weighted:
        expected *= weights
    assert torch.equal(residuals(x, scales, zeros, norm, weights, lo, hi, maxq), expected)
    scales[3] = 0
    scales[4] = torch.nan
    kwargs = {
        "maxq_value": maxq, "groupwise": False, "guard_zero_scale": True, "scale": scales[0], "zero": zeros[0],
        "value_limit": 2.0 if weighted else None, "column_weights": weights,
    }
    ref = _mse_shrink_grid(x, scales, zeros, 2.0, **kwargs)
    actual = _mse_shrink_grid(x, scales, zeros, 2.0, iterative=True, **kwargs)
    assert all(torch.equal(a, b) for a, b in zip(ref, actual))


def test_cuda_layout_guards(ops):
    residuals, dot = ops
    a = torch.empty(1, 1, 128, device="cuda", dtype=torch.double)
    b = torch.zeros_like(a, dtype=torch.int8)
    assert dot(a[:0], b[:0]).shape == (0, 1)
    with pytest.raises(RuntimeError):
        dot(a, b[..., :-1])
    with pytest.raises(RuntimeError):
        dot(a, torch.zeros(129, device="cuda", dtype=torch.int8)[1:].view_as(b))
    s = torch.ones(1, 1, device="cuda")
    with pytest.raises(RuntimeError):
        residuals(a.float()[0], s, s, s, None, s, None, 15)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("mode", ["mirror", "symmetric"])
@torch.no_grad()
def test_native_matches_eager_refinement(ops, monkeypatch, bits, mode):
    dtype = torch.float16 if bits == 3 else torch.float32
    layer = torch.nn.Linear(384, 129, bias=False, device="cuda", dtype=dtype)
    layer.weight[:, :128].mul_(0.001)
    x = torch.randn(768, 384, device="cuda", dtype=dtype)
    x[:, 128:256] += 0.7 * x[:, :128]
    calls = set()

    def observe(name, op):
        def run(*args):
            calls.add(name)
            return op(*args)
        return run

    def solve():
        cfg = GPTQConfig(bits=bits, iterative=IterativeGPTQConfig(max_rounds=3, mode=mode), offload=OffloadConfig(enabled=False))
        task = IterativeGPTQ(layer, cfg)
        task.quantizer.configure(perchannel=True)
        task.add_batch(x, layer(x))
        result = task.quantize()
        task.release_replay_pack()
        return result[:4], result[5], task.iterative_gptq_diagnostics

    monkeypatch.setattr(gptq_cuda, "iterative_residuals_op", lambda: observe("score", ops[0]))
    monkeypatch.setattr(gptq_cuda, "iterative_group_dot_op", lambda: observe("dot", ops[1]))
    native = solve()
    assert calls == {"score", "dot"}
    monkeypatch.setattr(gptq_cuda, "iterative_residuals_op", lambda: None)
    monkeypatch.setattr(gptq_cuda, "iterative_group_dot_op", lambda: None)
    monkeypatch.setattr(iterative_gptq, "pack_rows", lambda x, stats: x)
    monkeypatch.setattr(iterative_gptq, "_score_tolerance", lambda gram: None)
    monkeypatch.setattr(iterative_gptq, "_cached_reencode", lambda *args: None)
    monkeypatch.setattr(IterativeGPTQ, "hessian_inverse", iterative_gptq.GPTQ.hessian_inverse)
    eager = solve()
    assert all(torch.equal(a, b) for a, b in zip(native[0], eager[0]))
    assert native[1] == eager[1]
    for key in ("tried", "accepted"):
        assert native[2][key] == eager[2][key]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nfx_wire_format_and_indexed_consumers(dtype):
    from gptqmodel_nfx import format_for

    codec = format_for(dtype)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.linspace(-1.5, 1.5, 64 * 384, device="cuda", dtype=dtype).view(64, 384)
        x[7, 0] = -0.0
        x[7, 1] = torch.finfo(dtype).tiny
        packed = pack_rows(x)
        assert isinstance(packed, PackedRows)
        assert packed.escapes.shape[0] > 0
        decoded = codec.decode(packed.packed, packed.escapes, packed.base // 2)
        assert torch.equal(decoded.view(codec.SPEC.int_dtype), x.view(codec.SPEC.int_dtype))
        index = torch.tensor([5, 0, 5, 11], device=x.device)
        subset = packed[2:14][index]
        ref = x[2:14][index]
        codes = torch.randint(-8, 8, (4, 3, 128), dtype=torch.int8, device=x.device)
        if dtype == torch.float32:
            assert torch.equal(subset.read().view(torch.int32), ref.view(torch.int32))
            assert torch.equal(subset.read(widen=True), ref.double())
            scales = torch.randn(4, 3, device=x.device)
            expected = (codes * scales.unsqueeze(-1)).flatten(1).double() - ref
            assert torch.equal(subset.read(codes, scales), expected)
        else:
            expected = (codes * ref.view_as(codes)).sum(-1)
            assert torch.equal(subset.read(codes), expected)
            mask = index == 5
            assert torch.equal(subset[mask].read(codes[mask]), expected[mask])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nfx_escape_overflow_keeps_dense_source(dtype):
    x = torch.ones(8, 128, device="cuda", dtype=dtype)
    x[:, ::8] = 0
    stats = {}
    assert pack_rows(x, stats) is x
    assert stats["overflow"] == 1 and stats["escape_groups"] > 0
    assert stats["allocated_bytes"] == stats["dense_bytes"] == x.nbytes


@pytest.mark.parametrize("escaped", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nfx_pack_escape_table_releases_reserved_capacity(dtype, escaped):
    from gptqmodel_nfx import format_for

    codec = format_for(dtype)
    x = torch.ones(4096, 8192, device="cuda", dtype=dtype)
    if escaped:
        # Three groups fall below the exponent window and use the raw table.
        x[0, :24] = 2.0**-30
    stats = {}
    packed = pack_rows(x, stats)
    assert isinstance(packed, PackedRows)
    assert packed.escapes.shape == ((3, 8) if escaped else (0, 8))
    # The logical escape table owns exactly its live rows, not the full reserve.
    storage_bytes = packed.escapes.untyped_storage().nbytes()
    logical_bytes = packed.escapes.nbytes
    assert storage_bytes == logical_bytes, f"escape storage {storage_bytes} != {logical_bytes}"
    assert stats["allocated_bytes"] == packed.packed.nbytes + packed.escapes.nbytes
    decoded = codec.decode(packed.packed, packed.escapes, packed.base // 2)
    assert torch.equal(decoded.view(codec.SPEC.int_dtype), x.view(codec.SPEC.int_dtype))


def test_nfx_guards_and_empty_selection():
    x = torch.ones(16, 128, device="cuda")
    p = pack_rows(x)
    assert isinstance(p, PackedRows)
    assert p[:0].read().shape == (0, 128)
    invalid = torch.tensor([-1, len(x)], device=x.device)
    assert p[invalid].read().isnan().all()
    assert PackedRows(torch.zeros_like(p.packed), p.escapes[:0], p.base).read().isnan().all()
    with pytest.raises(RuntimeError):
        PackedRows(p.packed[:, :-1].contiguous(), p.escapes, p.base).read()
    with pytest.raises(RuntimeError):
        p.read(torch.zeros(16, 1, 128, dtype=torch.int8, device=x.device))
    with pytest.raises(RuntimeError):
        gptq_cuda._ITERATIVE.op("nfx_pack")(x, 0, x.numel())


def test_nfx_solver_uses_both_codecs_and_reuses_factor(monkeypatch):
    seen = set()
    cached = iterative_gptq._cached_reencode

    def observe_pack(x, stats):
        result = pack_rows(x, stats)
        if isinstance(result, PackedRows):
            seen.add(x.dtype)
        return result

    def observe_reencode(*args):
        result = cached(*args)
        if result is not None:
            seen.add("cached")
        return result

    monkeypatch.setattr(iterative_gptq, "pack_rows", observe_pack)
    monkeypatch.setattr(iterative_gptq, "_cached_reencode", observe_reencode)
    layer = torch.nn.Linear(256, 128, bias=False, device="cuda")
    cfg = GPTQConfig(bits=4, iterative=IterativeGPTQConfig(max_rounds=2), offload=OffloadConfig(enabled=False))
    task = IterativeGPTQ(layer, cfg)
    task.quantizer.configure(perchannel=True)
    x = torch.randn(512, 256, device="cuda")
    task.add_batch(x, layer(x))
    task.quantize()
    task.release_replay_pack()
    assert seen == {torch.float32, torch.float64, "cached"}


@pytest.mark.parametrize("mode", ["mirror", "symmetric"])
def test_projected_loss_matches_direct_on_dead_groups_ties_and_reflections(mode):
    gram = torch.eye(256, dtype=torch.double, device="cuda")
    initial = torch.ones(5, 256, device="cuda")
    initial[0, 0] = -8
    initial[1, :128] = 0
    target = initial.clone()
    target[0] *= -0.25
    target[0, :2] += torch.tensor([300, 2400], device="cuda")
    target[1] *= 0.5
    # The midpoint of two FP16 steps ties exactly. Adjacent FP32 inputs
    # must choose opposite sides of the storage boundary.
    target[2:] += 2**-11
    target[3] -= 2**-23
    target[4] += 2**-23
    cfg = GPTQConfig(bits=4, iterative=IterativeGPTQConfig(1, mode=mode))
    tolerance = iterative_gptq._score_tolerance(gram)
    assert tolerance is not None
    results = []
    for margin in (None, tolerance):
        stats = {"tried": [], "accepted": []}
        result = iterative_gptq._refine_rows(
            target, gram.float() * 2, gram, initial, torch.ones(5, 2, device="cuda"),
            cfg, 256, {}, stats, margin,
        )
        results.append((result, stats))
    (direct, expected), (projected, actual) = results
    assert actual == expected
    assert all(torch.equal(a, b) for a, b in zip(direct, projected, strict=True))
    assert projected[1][2:, 0].tolist() == [1.0, 1.0, 1.0 + 2**-10]
    gram[0, 1] = 1
    assert iterative_gptq._score_tolerance(gram) is None


def test_projected_comparison_rescores_ambiguous_rows():
    gram = torch.eye(128, dtype=torch.float64, device="cuda")
    codes = torch.ones(3, 1, 128, dtype=torch.int8, device="cuda")
    steps = torch.ones(3, 1, device="cuda")
    weight = torch.tensor([0.5, 1.0, 0.75], device="cuda")[:, None].expand(-1, 128)
    # Equal projected scores can hide a win, a loss, or an exact tie.
    score = gram.new_zeros(3)
    improved = iterative_gptq._compare_grids(
        weight, gram, codes, steps, codes, steps / 2, torch.arange(3, device="cuda"),
        score, score, torch.ones(3, dtype=torch.bool, device="cuda"),
    )
    assert improved.tolist() == [True, False, False]


def test_nf57_prediction_keeps_dense_values_and_allows_compressible_rows():
    matrix = torch.ones(1024, 1024, device="cuda", dtype=torch.float64)
    stats = {}
    packed = pack_rows(matrix, stats)
    assert isinstance(packed, PackedRows)
    assert stats["packed"] == 1
    matrix[:, ::8] = 2.0**-30
    stats = {}
    assert pack_rows(matrix, stats) is matrix
    assert stats["predicted_overflow"] == 1
    assert stats["allocated_bytes"] == matrix.nbytes
    # An isolated peak missed by the sample must still hit the full escape guard.
    matrix.fill_(1)
    matrix[0, 0] = 2.0**30
    stats = {}
    assert pack_rows(matrix, stats) is matrix
    assert stats["overflow"] == 1


@pytest.mark.parametrize("bits", [3, 4])
@torch.no_grad()
def test_qwen3_real_weight_adaptive_batch_and_scoring(monkeypatch, bits):
    import json
    from pathlib import Path

    from safetensors import safe_open

    root = Path("/monster/data/model/Qwen3-8B-Base")
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        pytest.skip("Local Qwen3-8B-Base checkpoint unavailable")
    if torch.cuda.mem_get_info()[0] < 3 * 2**30:
        pytest.skip("Full-width regression requires 3 GiB free")
    key = "model.layers.0.self_attn.o_proj.weight"
    shard = json.loads(index.read_text())["weight_map"][key]
    with safe_open(str(root / shard), framework="pt") as source:
        weight = source.get_tensor(key)
    layer = torch.nn.Linear(4096, 4096, bias=False, device="meta")
    layer.weight = torch.nn.Parameter(weight.cuda(), requires_grad=False)
    generator = torch.Generator(device="cuda").manual_seed(21)
    x = torch.randn(8192, 4096, generator=generator, device="cuda", dtype=weight.dtype)
    config = GPTQConfig(bits=bits, iterative=IterativeGPTQConfig(), offload=OffloadConfig(enabled=False))
    original = iterative_gptq._score_tolerance
    row_bytes = 64 * 4096 + 32 * 32**2
    for rows in (4096, 2048):
        monkeypatch.setattr(iterative_gptq, "_cuda_workspace_bytes", lambda device, n=rows: n * row_bytes)
        results = []
        for scorer in (original, lambda gram: None):
            monkeypatch.setattr(iterative_gptq, "_score_tolerance", scorer)
            task = IterativeGPTQ(layer, config)
            task.quantizer.configure(perchannel=True)
            task.add_batch(x, None)
            result = task.quantize()
            task.release_replay_pack()
            stats = task.iterative_gptq_diagnostics["nf57"]
            assert stats["dense_bytes"] == 4096**2 * 8
            assert sum(stats.get(k, 0) for k in ("packed", "overflow", "predicted_overflow")) == 4096 // rows
            results.append((*result[:4], result[5]))
        # Re-encoding GEMM rounding can change with batch shape. Compare
        # projected and direct objectives at each fixed shape independently.
        assert all(torch.equal(a, b) for a, b in zip(results[0][:4], results[1][:4], strict=True))
        assert results[0][4] == results[1][4]


def _measured_fit_peak(codes, previous, gram, weight_gram):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fit = iterative_gptq._fit_scales(codes, previous, gram, weight_gram, 8)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, fit


def test_fit_scales_projection_windows_match_direct_system(monkeypatch):
    rows, groups, size = 37, 10, 128
    d = groups * size
    generator = torch.Generator(device="cuda").manual_seed(41)
    gram = torch.randn(d, d, generator=generator, dtype=torch.float64, device="cuda")
    gram = (gram + gram.T) / 2 + d * torch.eye(d, dtype=torch.float64, device="cuda")
    codes = torch.randint(-8, 8, (rows, groups, size), generator=generator, dtype=torch.int8, device="cuda")
    codes[3, 7] = 0  # Dead group exercises the diagonal guard.
    previous = torch.ones(rows, groups, dtype=torch.float64, device="cuda")
    weight_gram = torch.randn(rows, d, generator=generator, dtype=torch.float64, device="cuda")
    basis = codes.double()
    expected_system = torch.empty(rows, groups, groups, dtype=torch.float64, device="cuda")
    for i in range(groups):
        for j in range(i, groups):
            block = gram[i * size:(i + 1) * size, j * size:(j + 1) * size]
            values = ((basis[:, i] @ block) * basis[:, j]).sum(-1)
            expected_system[:, i, j] = values
            expected_system[:, j, i] = values
    expected_rhs = (basis * weight_gram.view_as(basis)).sum(-1)
    dead = expected_system.diagonal(dim1=1, dim2=2) == 0
    expected_system.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0)
    expected_system.diagonal(dim1=1, dim2=2).masked_fill_(dead, 1)
    expected_rhs = torch.where(dead, previous, expected_rhs)

    for native in (True, False):
        with monkeypatch.context() as scope:
            if not native:
                scope.setattr(gptq_cuda, "iterative_group_dot_op", lambda: None)
            fit, system, rhs, dead_groups = iterative_gptq._fit_scales(
                codes, previous, gram, weight_gram, 8, return_system=True
            )
        assert torch.equal(system, expected_system)
        assert torch.equal(rhs, expected_rhs)
        assert torch.equal(dead_groups, dead.any(1))
        assert fit.shape == (rows, groups) and torch.isfinite(fit).all()


@pytest.mark.parametrize("native,limit", [(True, 40), (False, 40)])
def test_fit_scales_column_windows_bound_scratch(monkeypatch, native, limit):
    rows = d = 2048
    generator = torch.Generator(device="cuda").manual_seed(3)
    gram = torch.randn(d, d, generator=generator, dtype=torch.float64, device="cuda")
    gram = (gram + gram.T) / 2 + d * 0.1 * torch.eye(d, dtype=torch.float64, device="cuda")
    codes = torch.randint(-8, 8, (rows, d // 128, 128), generator=generator, dtype=torch.int8, device="cuda")
    previous = torch.ones(rows, d // 128, dtype=torch.float64, device="cuda")
    weight_gram = torch.randn(rows, d, generator=generator, dtype=torch.float64, device="cuda")
    if not native:
        monkeypatch.setattr(gptq_cuda, "iterative_group_dot_op", lambda: None)
    # Both paths project 1024 columns at a time, so the measured peak stays
    # well below the old full rows x width FP64 matrix (32 MiB) plus its GEMM
    # workspace. The eager path previously retained that full plane.
    peak, fit = _measured_fit_peak(codes, previous, gram, weight_gram)
    assert peak < limit * 2**20, f"{'native' if native else 'eager'} fit scratch {peak / 2**20:.2f} MiB"
    assert fit.shape == (rows, d // 128) and torch.isfinite(fit).all()


def test_row_loss_row_chunks_bound_scratch_and_match_oracle():
    rows = cols = 2048
    generator = torch.Generator(device="cuda").manual_seed(3)
    gram = torch.randn(cols, cols, generator=generator, dtype=torch.float64, device="cuda")
    gram = (gram + gram.T) / 2 + cols * 0.1 * torch.eye(cols, dtype=torch.float64, device="cuda")
    weight = torch.randn(rows, cols, generator=generator, dtype=torch.float32, device="cuda")
    codes = torch.randint(-8, 8, (rows, cols // 128, 128), generator=generator, dtype=torch.int8, device="cuda")
    scales = torch.rand(rows, cols // 128, generator=generator, dtype=torch.float32, device="cuda") + 0.25
    # Independent FP64 oracle: widen codes and scales before multiplying.
    oracle = (codes.double() * scales.double().unsqueeze(-1)).flatten(1) - weight.double()
    expected = (oracle @ gram).mul_(oracle).sum(1)
    del oracle
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual = iterative_gptq._row_loss(weight, gram, codes, scales)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert actual.shape == (rows,) and torch.isfinite(actual).all()
    error = (actual - expected).abs().max().item()
    scale = expected.abs().max().item()
    assert error <= 1e-6 * max(scale, 1.0), (error, scale)
    assert peak < 56 * 2**20, f"row-loss scratch {peak / 2**20:.2f} MiB"

    packed = pack_rows(weight)
    if isinstance(packed, PackedRows):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        packed_actual = iterative_gptq._row_loss(packed, gram, codes, scales)
        torch.cuda.synchronize()
        packed_peak = torch.cuda.max_memory_allocated() - baseline
        assert torch.equal(packed_actual, actual)
        assert packed_peak < 56 * 2**20, f"packed row-loss scratch {packed_peak / 2**20:.2f} MiB"


@pytest.mark.parametrize("rows", [0, 1, 1024, 1025])
def test_row_loss_boundary_rows_match_dense_and_packed(rows):
    cols = 2048
    generator = torch.Generator(device="cuda").manual_seed(7)
    gram = torch.randn(cols, cols, generator=generator, dtype=torch.float64, device="cuda")
    gram = (gram + gram.T) / 2 + cols * 0.1 * torch.eye(cols, dtype=torch.float64, device="cuda")
    weight = torch.randn(rows, cols, generator=generator, dtype=torch.float32, device="cuda")
    codes = torch.randint(-8, 8, (rows, cols // 128, 128), generator=generator, dtype=torch.int8, device="cuda")
    scales = torch.rand(rows, cols // 128, generator=generator, dtype=torch.float32, device="cuda") + 0.25
    error = (codes * scales.unsqueeze(-1)).flatten(1).double()
    error.sub_(weight)
    expected = (error @ gram).mul_(error).sum(1)
    actual = iterative_gptq._row_loss(weight, gram, codes, scales)
    assert actual.shape == (rows,)
    if rows:
        scale = expected.abs().max().item()
        assert (actual - expected).abs().max() <= 1e-6 * max(scale, 1.0)
    if rows:
        packed = pack_rows(weight)
        if isinstance(packed, PackedRows):
            assert torch.equal(iterative_gptq._row_loss(packed, gram, codes, scales), actual)


def test_refine_rows_initial_product_and_loss_bound_scratch():
    rows, cols = 2048, 4096
    generator = torch.Generator(device="cuda").manual_seed(5)
    gram = torch.randn(cols, cols, generator=generator, dtype=torch.float64, device="cuda")
    gram = (gram + gram.T) / 2 + cols * 0.1 * torch.eye(cols, dtype=torch.float64, device="cuda")
    weight = torch.randn(rows, cols, generator=generator, dtype=torch.float32, device="cuda")
    steps = torch.ones(rows, cols // 128, device="cuda")
    cfg = GPTQConfig(
        bits=4, group_size=128, offload=OffloadConfig(enabled=False),
        iterative=IterativeGPTQConfig(),
    )
    object.__setattr__(cfg.iterative, "max_rounds", 0)
    stats = {"tried": [], "accepted": []}
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output, scales, zeros, loss = iterative_gptq._refine_rows(
        weight, None, gram, weight, steps, cfg, 128, {}, stats, None,
    )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak < 180 * 2**20, f"initial refinement scratch {peak / 2**20:.2f} MiB"
    codes = (weight.reshape(rows, cols // 128, 128) / steps.unsqueeze(-1)).round().to(torch.int8)
    error = (codes * steps.unsqueeze(-1)).flatten(1).double()
    error.sub_(weight)
    expected_loss = (error @ gram).mul_(error).sum(1).sum()
    assert torch.equal(output, (codes * steps.unsqueeze(-1)).flatten(1))
    assert torch.equal(scales, steps)
    assert torch.equal(zeros, torch.full_like(steps, 8))
    assert loss.item() == pytest.approx(expected_loss.item(), rel=1e-9, abs=1e-9)


@torch.no_grad()
def test_cached_reencode_preserves_silent_channel_damping(monkeypatch):
    torch.manual_seed(121)
    layer = torch.nn.Linear(256, 64, bias=False, device="cuda")
    x = torch.randn(300, 256, device="cuda") * 0.1
    x[:, ::2] = 0

    def solve():
        cfg = GPTQConfig(bits=4, iterative=IterativeGPTQConfig(max_rounds=3), offload=OffloadConfig(enabled=False))
        task = IterativeGPTQ(layer, cfg)
        task.quantizer.configure(perchannel=True)
        task.add_batch(x, layer(x))
        result = task.quantize()
        task.release_replay_pack()
        return result[:4], task.iterative_gptq_diagnostics["accepted"]

    actual, accepted = solve()
    monkeypatch.setattr(iterative_gptq, "_cached_reencode", lambda *args: None)
    expected, reference = solve()
    assert accepted == reference
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
