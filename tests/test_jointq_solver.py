# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Numerical oracles for the JointQ refinement.

Every expected value here is computed independently of the implementation:
closed-form scale solutions, the paper's separation-instance bound, or a
direct objective evaluation on a fixed Hessian.
"""

import copy

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.ports.runtime import Conv1D
from gptqmodel.nn_modules.qlinear import _scales_for_storage
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import FORMAT, GPTQConfig, JointQConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.jointq import (
    _INTEGER_SEARCH_BLOCK,
    JointQ,
    _build_group_plan,
    _clip_candidate,
    _codes_from_reconstruction,
    _dequantize,
    _integer_search,
    _joint_scale_solve,
    _local_search,
    _row_objectives,
    _solve_scales,
    paper_regularization,
)
from gptqmodel.quantization.quantizer import SCALE_STORAGE_FLOOR


def test_paper_regularization_matches_table_6():
    assert paper_regularization(4, 128, 4096, "model.layers.0.self_attn.v_proj") == pytest.approx(0.01)
    assert paper_regularization(4, 128, 4096, "model.layers.0.mlp.down_proj") == 0.0
    assert paper_regularization(4, -1, 4096, "model.layers.0.self_attn.v_proj") == pytest.approx(0.15)
    assert paper_regularization(4, 4096, 4096, "model.layers.0.mlp.gate_proj") == pytest.approx(0.15)
    assert paper_regularization(3, 128, 4096, "model.layers.0.mlp.o_proj") == 0.0
    assert paper_regularization(3, -1, 4096, "model.layers.0.mlp.down_proj") == pytest.approx(0.01)
    assert paper_regularization(2, 32, 4096, "model.layers.0.self_attn.q_proj") == pytest.approx(0.1)
    assert paper_regularization(2, 32, 4096, "model.layers.0.mlp.gate_proj") == 0.0
    # Settings the authors did not tune fall back to no regularization.
    assert paper_regularization(4, 64, 4096, "model.layers.0.self_attn.v_proj") == 0.0
    assert paper_regularization(8, 128, 4096, "model.layers.0.self_attn.v_proj") == 0.0


def test_group_plan_groups_by_g_idx_not_by_position():
    g_idx = torch.tensor([2, 0, 2, 1, 0, 2], dtype=torch.int32)

    plan = _build_group_plan(g_idx, 3)

    assert [columns.tolist() for columns in plan.columns] == [[1, 4], [3], [0, 2, 5]]
    scales = torch.tensor([[10.0, 20.0, 30.0]])
    assert plan.expand(scales).tolist() == [[30.0, 10.0, 30.0, 20.0, 10.0, 30.0]]


def test_group_plan_rejects_missing_and_empty_groups():
    with pytest.raises(ValueError, match="empty group"):
        _build_group_plan(torch.tensor([0, 0, 2], dtype=torch.int32), 3)
    with pytest.raises(ValueError, match="must lie in"):
        _build_group_plan(torch.tensor([0, 3], dtype=torch.int32), 3)


def test_group_plan_avoids_cuda_scalar_reads(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    g_idx = torch.tensor([2, 0, 2, 1, 0, 2, 1, 1], dtype=torch.int32, device="cuda")
    original_int = torch.Tensor.__int__
    original_tolist = torch.Tensor.tolist

    def guarded_int(tensor):
        if tensor.is_cuda:
            raise AssertionError("group plan read a CUDA scalar with int()")
        return original_int(tensor)

    def guarded_tolist(tensor):
        if tensor.is_cuda:
            raise AssertionError("group plan read a CUDA tensor with tolist()")
        return original_tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "__int__", guarded_int)
    monkeypatch.setattr(torch.Tensor, "tolist", guarded_tolist)

    plan = _build_group_plan(g_idx, 3)

    assert plan.device.type == "cuda"
    assert [column.cpu().tolist() for column in plan.columns] == [
        [1, 4],
        [3, 6, 7],
        [0, 2, 5],
    ]


def test_codes_from_reconstruction_mirrors_the_packer():
    plan = _build_group_plan(torch.tensor([0, 0, 1, 1], dtype=torch.int32), 2)
    scales = torch.tensor([[0.5, 2.0]])
    zero = 8.0
    reconstruction = torch.tensor([[0.0, 0.0, -2.0, 2.0]])

    codes = _codes_from_reconstruction(reconstruction, scales, zero, plan, 15)

    # The packer's exact FP32 arithmetic, including the zero-scale lane.
    scale_cols = plan.expand(scales)
    expected = torch.round((reconstruction + zero * scale_cols) / scale_cols)
    assert codes.tolist() == [[8, 8, 7, 9]]
    assert torch.equal(codes, expected.clamp(0, 15).to(torch.int64))


def test_integer_search_follows_algorithm_2_on_the_separation_instance():
    # Proposition 3.5: d = 3, b = 2, H = I, w = (M, 1, 1), 2 < M < 1 + sqrt(2).
    # Algorithm 2 only accepts strictly improving +-1 moves, so it stops at
    # q = (1, 1, 1) even though a non-adjacent codebook point is better. This
    # checks the algorithm's own endpoint, not the global minimum.
    zero, max_code = 2.0, 3
    weight = torch.tensor([[2.2, 1.0, 1.0]], dtype=torch.float64)
    hessian = torch.eye(3, dtype=torch.float64)

    # Clip-Optimize initialization: s = max|w| / (L - 1) = 2.2.
    scale = weight.abs().amax() / (zero - 1.0)
    raw = torch.round(weight / scale).clamp(-zero, zero - 1) + zero
    raw = raw.to(torch.int64)

    codes, sigma = _integer_search(
        weight @ hessian,
        raw.clone(),
        hessian,
        zero=zero,
        max_code=max_code,
        tolerance=1e-12,
        stall_fraction=0.1,
        iteration_cap=10 * 3,
    )

    centered = codes.to(torch.float64) - zero
    assert centered.tolist() == [[1.0, 1.0, 1.0]]
    # Best-response scale at that point: (M + 1 + 1) / (1 + 1 + 1).
    assert sigma.item() == pytest.approx(4.2 / 3.0, abs=1e-12)
    error = float(((weight - sigma * centered) ** 2).sum())
    # Closed form: (M - sigma)^2 + (d - 1) * (1 - sigma)^2.
    assert error == pytest.approx(0.96, abs=1e-12)

    def best_response_error(candidate):
        candidate = candidate.to(torch.float64)
        gram = (candidate * candidate).sum()
        projection = ((weight * candidate).sum() / gram) * candidate
        return float(((weight - projection) ** 2).sum())

    # Local optimality: no single feasible +-1 move improves the objective.
    for index in range(centered.shape[1]):
        for delta in (-1, 1):
            neighbor = centered.clone()
            neighbor[0, index] += delta
            if not (-zero <= neighbor[0, index] <= zero - 1):
                continue
            assert best_response_error(neighbor) >= error - 1e-12


def test_integer_search_restricts_scale_to_nonnegative_values():
    zero, max_code = 8.0, 15
    hessian = torch.eye(2, dtype=torch.float64)
    codes = torch.zeros((1, 2), dtype=torch.int64)
    # The codes are at the lower bound, so only +1 moves are possible. With a
    # positive projection each move keeps the unconstrained scale negative;
    # the nonnegative constraint must reject them.
    energy = torch.tensor([[2.0, 3.0]], dtype=torch.float64)

    out_codes, sigma = _integer_search(
        energy,
        codes.clone(),
        hessian,
        zero=zero,
        max_code=max_code,
        tolerance=1e-12,
        stall_fraction=0.1,
        iteration_cap=20,
    )

    assert torch.equal(out_codes, codes)
    assert sigma.item() == 0.0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_scale_solver_retries_only_unsolved_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    gram = torch.eye(4, device=device, dtype=torch.float64).repeat(64, 1, 1)
    gram[-1, -1, -1] = 0
    rhs = torch.full((64, 4), 2.0, device=device, dtype=torch.float64)
    rhs[-1, -1] = 0
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        active = torch.ones_like(rhs, dtype=torch.bool)
        active[-1, -1] = False
        value, solved = _solve_scales(gram, rhs, scale_bound=4.0, active=active)
    assert solved.all()
    expected = rhs.clone()
    expected[-1] /= 1.01
    torch.testing.assert_close(value, expected, rtol=0, atol=0)
    shapes = [
        event.input_shapes[0]
        for event in profile.events()
        if event.name == "aten::linalg_solve_ex"
    ]
    if device == "cpu":
        assert shapes == [[64, 4, 4], [1, 4, 4]]


def test_solve_scales_uses_the_exact_solution_and_damps_failures():
    gram = torch.tensor([[[4.0, 1.0], [1.0, 3.0]]], dtype=torch.float64)
    rhs = torch.tensor([[1.0, 2.0]], dtype=torch.float64)

    solution, solved = _solve_scales(gram, rhs, scale_bound=65504.0)

    expected = torch.linalg.solve(gram[0], rhs[0].unsqueeze(-1)).squeeze(-1)
    assert bool(solved.all())
    assert torch.allclose(solution[0], expected, atol=1e-12)

    # A singular row is retried with damping; an unreachable scale bound leaves
    # the row unsolved so the caller keeps its previous scale.
    singular = torch.zeros((1, 2, 2), dtype=torch.float64)
    unsolved, solved = _solve_scales(singular, torch.tensor([[1.0, 0.0]], dtype=torch.float64), scale_bound=1e-3)
    assert not bool(solved.any())
    assert torch.isfinite(unsolved).all()


def test_solve_scales_rejects_nonpositive_active_solutions():
    gram = torch.eye(2, dtype=torch.float64).unsqueeze(0)

    negative, solved = _solve_scales(
        gram, torch.tensor([[1.0, -2.0]], dtype=torch.float64), scale_bound=65504.0
    )
    assert not bool(solved.any())
    assert torch.isfinite(negative).all()

    # An inactive group is allowed to solve to zero.
    value, solved = _solve_scales(
        gram,
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        scale_bound=65504.0,
        active=torch.tensor([[True, False]]),
    )
    assert bool(solved.all())
    assert value.tolist() == [[1.0, 0.0]]


def test_joint_scale_solve_matches_the_closed_form_for_active_groups():
    torch.manual_seed(3)
    weight = torch.randn(4, 6, dtype=torch.float64)
    hessian = torch.randn(6, 6, dtype=torch.float64)
    hessian = hessian @ hessian.T + 0.5 * torch.eye(6, dtype=torch.float64)
    plan = _build_group_plan(torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32), 2)
    zero = 8.0
    codes = torch.randint(0, 16, (4, 6), dtype=torch.int64)
    scales = torch.rand(4, 2, dtype=torch.float64) + 0.1

    new_scales, new_phi = _joint_scale_solve(
        weight, codes, scales, hessian, plan, zero, tolerance=1e-12, nsamples=16, scale_bound=65504.0
    )

    # Independent closed form: s = w H A^T (A H A^T)^-1 per row.
    centered = codes.to(torch.float64) - zero
    A = torch.zeros(2, 6, dtype=torch.float64)
    A[0, :3] = centered[0, :3]
    A[1, 3:] = centered[0, 3:]
    # Use a row whose groups are both active.
    for row in range(4):
        A = torch.zeros(2, 6, dtype=torch.float64)
        A[0, :3] = centered[row, :3]
        A[1, 3:] = centered[row, 3:]
        if not bool(A.any(dim=1).all()):
            continue
        gram = A @ hessian @ A.T
        expected = torch.linalg.solve(gram, (A @ hessian @ weight[row]))
        if bool((expected > 0).all()):
            assert torch.allclose(new_scales[row], expected, atol=1e-8)
        else:
            # The positive-scale constraint rejects the unconstrained solution
            # and keeps the row's previous scales.
            torch.testing.assert_close(new_scales[row], scales[row], rtol=0, atol=0)

    reconstruction = _dequantize(codes, new_scales, zero, plan)
    phi = _row_objectives(weight, reconstruction, hessian)
    assert torch.allclose(phi, new_phi, atol=1e-10)


def test_joint_scale_solve_zeros_inactive_groups():
    weight = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    hessian = torch.eye(4, dtype=torch.float64)
    plan = _build_group_plan(torch.tensor([0, 0, 1, 1], dtype=torch.int32), 2)
    codes = torch.tensor([[8, 9, 8, 8]], dtype=torch.int64)
    scales = torch.tensor([[0.5, 0.7]], dtype=torch.float64)

    new_scales, _ = _joint_scale_solve(
        weight, codes, scales, hessian, plan, 8.0, tolerance=1e-12, nsamples=1, scale_bound=65504.0
    )

    assert new_scales[0, 1].item() == 0.0
    reconstruction = _dequantize(codes, new_scales, 8.0, plan)
    assert reconstruction[0, 2].item() == 0.0 and reconstruction[0, 3].item() == 0.0


def test_joint_scale_solve_reuses_group_layout():
    torch.manual_seed(31)
    rows, columns, num_groups = 16, 32, 4
    g_idx = torch.arange(columns, dtype=torch.int32) // (columns // num_groups)
    plan = _build_group_plan(g_idx, num_groups)
    weight = torch.rand(rows, columns, dtype=torch.float64) + 0.1
    hessian = torch.eye(columns, dtype=torch.float64)
    codes = torch.randint(9, 16, (rows, columns), dtype=torch.int64)
    scales = torch.rand(rows, num_groups, dtype=torch.float64) + 0.1
    kwargs = {
        "tolerance": 1e-12,
        "nsamples": 16,
        "scale_bound": 65504.0,
        "row_chunk": 8,
    }

    _joint_scale_solve(weight, codes, scales, hessian, plan, 8.0, **kwargs)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        _joint_scale_solve(weight, codes, scales, hessian, plan, 8.0, **kwargs)

    selects = sum(
        event.count
        for event in profile.key_averages()
        if event.key == "aten::index_select"
    )
    # Only the two scale expansions per row chunk remain; Hessian group slices
    # and Gram blocks come from the cached plan layout.
    assert selects <= 2 * ((rows + 7) // 8)


def test_joint_scale_solve_keeps_previous_scale_for_negative_solution():
    weight = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
    hessian = torch.eye(2, dtype=torch.float64)
    plan = _build_group_plan(torch.tensor([0, 0], dtype=torch.int32), 1)
    codes = torch.tensor([[9, 9]], dtype=torch.int64)
    scales = torch.tensor([[0.5]], dtype=torch.float64)

    new_scales, _ = _joint_scale_solve(
        weight,
        codes,
        scales,
        hessian,
        plan,
        8.0,
        tolerance=1e-12,
        nsamples=1,
        scale_bound=65504.0,
    )

    torch.testing.assert_close(new_scales, scales, rtol=0, atol=0)


def test_clip_candidate_maps_the_largest_entry_to_the_last_level():
    weight = torch.tensor([[2.0, -1.0, 0.5, 0.0]], dtype=torch.float64)
    hessian = torch.eye(4, dtype=torch.float64)
    plan = _build_group_plan(torch.tensor([0, 0, 1, 1], dtype=torch.int32), 2)

    codes, scales = _clip_candidate(
        weight, hessian, plan, 8.0, 15, tolerance=1e-12, stall_fraction=0.1, iteration_cap=40
    )

    centered = codes.to(torch.float64) - 8.0
    # The largest magnitude entry saturates the positive level.
    assert codes[0, 0].item() == 15
    assert centered[0, 0].item() == 7.0
    # The returned scale is the best response for the returned integers, not
    # the min-max initialization: sigma = (w . q) / (q . q).
    assert scales[0, 0].item() == pytest.approx(18.0 / 65.0, abs=1e-12)
    assert scales[0, 1].item() == pytest.approx(3.5 / 49.0, abs=1e-12)


def test_local_search_never_increases_the_row_objective():
    torch.manual_seed(11)
    weight = torch.randn(5, 8, dtype=torch.float64)
    hessian = torch.randn(8, 8, dtype=torch.float64)
    hessian = hessian @ hessian.T + 0.25 * torch.eye(8, dtype=torch.float64)
    plan = _build_group_plan(torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32), 2)
    zero = 8.0
    codes = torch.randint(0, 16, (5, 8), dtype=torch.int64)
    scales = torch.rand(5, 2, dtype=torch.float64) + 0.05

    before = _row_objectives(weight, _dequantize(codes, scales, zero, plan), hessian)
    new_codes, new_scales, phi, passes = _local_search(
        weight,
        hessian,
        codes.clone(),
        scales.clone(),
        plan,
        zero,
        15,
        tolerance=1e-12,
        stall_fraction=0.1,
        active_fraction=0.1,
        re_solve_low=0.2,
        re_solve_high=0.6,
        iteration_cap=40,
        max_passes=10,
        nsamples=16,
        scale_bound=65504.0,
    )

    assert passes >= 1
    assert (new_codes >= 0).all() and (new_codes <= 15).all()
    assert torch.all(phi <= before + 1e-9)
    after = _row_objectives(weight, _dequantize(new_codes, new_scales, zero, plan), hessian)
    assert torch.allclose(phi, after, atol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
@pytest.mark.parametrize(("max_passes", "expected_last_code"), [(1, 8), (2, 9)])
def test_local_search_uses_refit_reconstruction_in_next_pass(dtype, max_passes, expected_last_code):
    g_idx = torch.tensor([1, 0, 1], dtype=torch.int32)
    plan = _build_group_plan(g_idx, 2)
    unit = 2.0 ** -17
    weight = unit * torch.tensor([[1.0, 2.0, 1.0]], dtype=dtype)
    hessian = (2.0 ** 20) * torch.tensor(
        [[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype
    )
    codes = torch.tensor([[9, 9, 8]], dtype=torch.int64)
    scales = torch.tensor([[4096.0, unit]], dtype=dtype)

    # The first pass refits the scale for group 0 to 2 * unit. Adding
    # its scale delta to 4096 loses the whole new value in FP32. Group 1
    # needs the correct reconstruction through the off-diagonal Hessian.
    codes, scales, phi, passes = _local_search(
        weight,
        hessian,
        codes,
        scales,
        plan,
        8.0,
        15,
        tolerance=1e-12,
        stall_fraction=0.1,
        active_fraction=0.1,
        re_solve_low=0.2,
        re_solve_high=0.6,
        iteration_cap=4,
        max_passes=max_passes,
        nsamples=16,
        scale_bound=8190.0,
    )

    assert passes == max_passes
    torch.testing.assert_close(scales, weight[:, [1, 0]], rtol=0, atol=0)
    assert codes.tolist() == [[9, 9, expected_last_code]]
    decoded = (codes.double() - 8.0) * scales.double().index_select(1, g_idx.long())
    error = weight.double() - decoded
    expected_phi = ((error @ hessian.double()) * error).sum(dim=1)
    torch.testing.assert_close(phi.double(), expected_phi, rtol=0, atol=0)


@pytest.mark.parametrize("group_size", [4, 8, 16])
def test_local_search_rebuilds_the_layer_once_regardless_of_group_count(monkeypatch, group_size):
    rows, columns = 8, 32
    num_groups = columns // group_size
    torch.manual_seed(20261207)
    g_idx = torch.arange(columns, dtype=torch.int32) // group_size
    plan = _build_group_plan(g_idx, num_groups)
    weight = torch.randn(rows, columns, dtype=torch.float64)
    hessian = torch.randn(columns, columns, dtype=torch.float64)
    hessian = hessian @ hessian.T + 0.5 * torch.eye(columns, dtype=torch.float64)
    codes = torch.randint(0, 16, (rows, columns), dtype=torch.int64)
    scales = torch.rand(rows, num_groups, dtype=torch.float64) + 0.05

    calls = []

    def probe(codes_arg, scales_arg, zero_arg, plan_arg):
        out = _dequantize(codes_arg, scales_arg, zero_arg, plan_arg)
        calls.append(out.numel())
        return out

    monkeypatch.setattr("gptqmodel.quantization.jointq._dequantize", probe)
    _local_search(
        weight,
        hessian,
        codes.clone(),
        scales.clone(),
        plan,
        8.0,
        15,
        tolerance=1e-12,
        stall_fraction=0.1,
        active_fraction=0.1,
        # Disable the per-pass joint refit so the probe isolates the group
        # loop, which is where the layer reconstruction used to be rebuilt.
        re_solve_low=-1.0,
        re_solve_high=2.0,
        iteration_cap=8,
        max_passes=1,
        nsamples=16,
        scale_bound=8190.0,
    )
    assert calls == [rows * columns]


def test_local_search_avoids_per_group_host_decisions(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    torch.manual_seed(20261216)
    rows, columns, group_size = 64, 64, 16
    num_groups = columns // group_size
    g_idx = torch.arange(columns, device="cuda", dtype=torch.int32) // group_size
    plan = _build_group_plan(g_idx, num_groups)
    weight = torch.randn(rows, columns, device="cuda", dtype=torch.float64)
    hessian = torch.randn(columns, columns, device="cuda", dtype=torch.float64)
    hessian = hessian @ hessian.T + 0.5 * torch.eye(
        columns, device="cuda", dtype=torch.float64
    )
    codes = torch.randint(
        0, 16, (rows, columns), device="cuda", dtype=torch.int64
    )
    scales = torch.rand(rows, num_groups, device="cuda", dtype=torch.float64) + 0.05
    max_passes = 2
    calls = {"bool": 0, "nonzero": 0}
    original_bool = torch.Tensor.__bool__
    original_nonzero = torch.Tensor.nonzero

    def counted_bool(tensor):
        calls["bool"] += 1
        return original_bool(tensor)

    def counted_nonzero(tensor, *args, **kwargs):
        calls["nonzero"] += 1
        return original_nonzero(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "__bool__", counted_bool)
    monkeypatch.setattr(torch.Tensor, "nonzero", counted_nonzero)

    _local_search(
        weight,
        hessian,
        codes,
        scales,
        plan,
        8.0,
        15,
        tolerance=1e-12,
        stall_fraction=0.1,
        active_fraction=0.0,
        re_solve_low=-1.0,
        re_solve_high=2.0,
        iteration_cap=1,
        max_passes=max_passes,
        nsamples=16,
        scale_bound=8190.0,
    )

    # One integer-search stop read per group and pass; the group install path
    # no longer performs per-group bool() or accepted-row nonzero() reads.
    assert calls["bool"] <= max_passes * num_groups
    assert calls["nonzero"] <= max_passes * (num_groups + 1)


def test_finalize_storage_pins_zero_scale_groups_and_keeps_fp16_representable():
    plan = _build_group_plan(torch.tensor([0, 0, 1, 1], dtype=torch.int32), 2)
    codes = torch.tensor([[8, 9, 3, 4]], dtype=torch.int64)
    scales = torch.tensor([[0.0, 0.25]], dtype=torch.float32)
    fallback_codes = torch.tensor([[8, 9, 8, 8]], dtype=torch.int64)
    fallback_scales = torch.tensor([[0.5, 0.25]], dtype=torch.float32)

    out_codes, out_scales = JointQ._finalize_storage(
        codes, scales, fallback_codes, fallback_scales, plan, 8.0
    )

    assert out_scales[0, 0].item() == SCALE_STORAGE_FLOOR
    assert out_codes[0, 0].item() == 8 and out_codes[0, 1].item() == 8
    # The representable group keeps its refined values.
    assert out_scales[0, 1].item() == pytest.approx(0.25)
    assert out_codes[0, 2].item() == 3
    # The returned scales are exactly what the checkpoint writer can store.
    _scales_for_storage(out_scales, name="test")


def test_finalize_storage_falls_back_from_negative_scale():
    plan = _build_group_plan(torch.tensor([0, 0, 1, 1], dtype=torch.int32), 2)
    codes = torch.tensor([[8, 9, 3, 4]], dtype=torch.int64)
    scales = torch.tensor([[-0.25, 0.5]], dtype=torch.float32)
    fallback_codes = torch.tensor([[8, 9, 8, 8]], dtype=torch.int64)
    fallback_scales = torch.tensor([[0.5, 0.25]], dtype=torch.float32)

    out_codes, out_scales = JointQ._finalize_storage(
        codes, scales, fallback_codes, fallback_scales, plan, 8.0
    )

    assert out_scales.tolist() == [[0.5, 0.5]]
    assert out_codes.tolist() == [[8, 9, 3, 4]]

    with pytest.raises(ValueError, match="fallback scales"):
        JointQ._finalize_storage(
            codes,
            scales,
            fallback_codes,
            torch.tensor([[0.0, 0.25]], dtype=torch.float32),
            plan,
            8.0,
        )


def _run_quantizer(cls, linear, qcfg, batches):
    named = NamedModule(linear, "proj", "model.layers.0.proj", 0)
    task = cls(named, qcfg)
    task.quantizer.configure(perchannel=True)
    for batch in batches:
        task.add_batch(batch, None)
    return task, task.quantize(blocksize=8)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_jointq_fp32_solver_keeps_stored_packet_under_autocast(device):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires CUDA BF16 autocast")
    generator = torch.Generator().manual_seed(6456)
    layer = torch.nn.Linear(32, 16, bias=False, device=device)
    layer.weight.data.copy_(torch.randn(16, 32, generator=generator) * 0.2)
    samples = torch.randn(96, 32, generator=generator)
    samples[:, :10] += 0.6 * samples[:, 10:20]
    samples = samples.to(device)
    config = GPTQConfig(
        bits=4, group_size=8, desc_act=False, offload=OffloadConfig(enabled=False),
        jointq=JointQConfig(dtype="float32", regularization=0.125),
    )

    def run(enabled):
        task = JointQ(NamedModule(layer, "proj", "model.layers.0.proj", 0), copy.deepcopy(config))
        task.quantizer.configure(perchannel=True)
        task.add_batch(samples, None)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=enabled):
            return task.quantize(blocksize=8)

    ordinary = run(False)
    ambient = run(True)
    for actual, expected in zip(ambient[:4], ordinary[:4]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert ambient[5] == ordinary[5]
    diff = layer.weight.double() - ambient[0].double()
    independent_loss = (diff @ samples.double().mT).square().sum() / len(samples)
    assert ambient[5] == pytest.approx(float(independent_loss), rel=1e-6)


def test_jointq_beats_gptq_on_the_calibration_objective_and_packs_consistently():
    torch.manual_seed(7)
    in_features, out_features, group_size = 32, 8, 8
    linear = torch.nn.Linear(in_features, out_features, bias=False)
    batches = [torch.randn(6, in_features) for _ in range(5)]
    hessian = sum(batch.T @ batch for batch in batches)
    qcfg = GPTQConfig(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        damp_percent=0.01,
        jointq=JointQConfig(regularization=0.0, dtype="float64"),
    )

    def prepared_linear():
        module = torch.nn.Linear(in_features, out_features, bias=False)
        module.weight.data.copy_(linear.weight.data)
        return module

    # `quantize` reads the module weight, so the reference values must be in
    # place before either task runs.
    gptq_task, gptq_result = _run_quantizer(
        GPTQ, prepared_linear(), copy.deepcopy(qcfg), batches
    )
    jointq_task, jointq_result = _run_quantizer(
        JointQ, prepared_linear(), copy.deepcopy(qcfg), batches
    )

    def objective(result):
        weight, scales, _, g_idx, *_ = result
        plan = _build_group_plan(g_idx.cpu(), scales.shape[1])
        codes = _codes_from_reconstruction(weight.float(), scales.float(), 8.0, plan, 15)
        reconstruction = _dequantize(codes, scales.float(), 8.0, plan)
        difference = linear.weight.data.float() - reconstruction
        return float((difference @ hessian @ difference.T).trace())

    assert objective(jointq_result) <= objective(gptq_result) + 1e-6

    scales = jointq_result[1]
    _scales_for_storage(scales, name="jointq")
    plan = _build_group_plan(jointq_result[3].cpu(), scales.shape[1])
    codes = _codes_from_reconstruction(jointq_result[0].float(), scales.float(), 8.0, plan, 15)
    scale_cols = plan.expand(scales.float())
    packer = torch.round((jointq_result[0].float() + 8.0 * scale_cols) / scale_cols).clamp_(0, 15)
    assert torch.equal(packer.to(torch.int64), codes)


def test_jointq_mixed_column_scales_stay_positive_and_pack():
    generator = torch.Generator().manual_seed(0)
    rows, columns = 16, 64
    weight = torch.randn(rows, columns, generator=generator) * torch.logspace(-2, 2, columns)
    samples = torch.randn(96, columns, generator=generator)
    linear = torch.nn.Linear(columns, rows, bias=False)
    with torch.no_grad():
        linear.weight.copy_(weight)
    config = GPTQConfig(
        bits=4,
        group_size=16,
        sym=True,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        jointq=JointQConfig(device="cpu", dtype="float32", max_passes=2),
    )

    _, (replay, scales, zeros, g_idx, *_) = _run_quantizer(
        JointQ, linear, config, [samples]
    )

    assert bool(torch.isfinite(scales).all())
    assert bool((scales > 0).all())
    with torch.no_grad():
        linear.weight.copy_(replay)
    packed = TorchLinear(
        bits=4,
        group_size=16,
        sym=True,
        desc_act=False,
        in_features=columns,
        out_features=rows,
        bias=False,
        format=FORMAT.GPTQ_V2,
    )
    packed.pack_original(linear, scales, zeros, g_idx)


def test_jointq_regularization_uses_normalized_hessian_units():
    samples = torch.tensor([[1.0, 0.0], [2.0, 2.0], [-1.0, 2.0], [0.0, 3.0]])
    linear = torch.nn.Linear(2, 2, bias=False)
    regularization = 0.125
    config = GPTQConfig(jointq=JointQConfig(regularization=regularization, eta=0.5))
    task = JointQ(NamedModule(linear, "proj", "proj", 0), config)
    task.add_batch(samples, None)
    hessian = task.finalize_hessian()
    xtx = samples.double().T @ samples.double()
    energy = xtx.diagonal()
    expected = 2.0 * xtx / len(samples) + torch.diag(
        2.0 * regularization * (energy / energy.mean()).sqrt()
    )

    actual = task._regularized_hessian(hessian, regularization, torch.float64)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(hessian.double(), 2.0 * xtx / len(samples))


def test_jointq_rectangular_conv1d_matches_linear_with_retry():
    rng = torch.Generator().manual_seed(23)
    linear = torch.nn.Linear(16, 8, bias=False)
    conv = Conv1D(8, 16)
    with torch.no_grad():
        linear.weight.copy_(torch.randn((8, 16), generator=rng))
        conv.weight.copy_(linear.weight.T)
    samples = torch.randn((32, 16), generator=rng)
    samples[:, 3] = 0.0
    config = GPTQConfig(
        bits=4,
        group_size=8,
        desc_act=True,
        jointq=JointQConfig(regularization=0.0, retry_ratio=0.0),
    )

    _, linear_result = _run_quantizer(JointQ, linear, copy.deepcopy(config), [samples])
    task, conv_result = _run_quantizer(JointQ, conv, copy.deepcopy(config), [samples])

    assert task.jointq_diagnostics["retried"]
    assert task.jointq_diagnostics["dead_columns"] == 1
    assert conv_result[0].shape == conv.weight.shape
    torch.testing.assert_close(conv_result[0].T, linear_result[0], atol=1e-6, rtol=1e-6)
    for actual, expected in zip(conv_result[1:4], linear_result[1:4]):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    residual = samples.double() @ (conv.weight.detach() - conv_result[0]).double()
    assert conv_result[5] == pytest.approx(residual.square().sum().item() / len(samples), rel=1e-6)


@pytest.mark.gpu
def test_jointq_cpu_solver_retries_with_accelerator_hessian():
    if not torch.cuda.is_available():
        pytest.skip("requires an accelerator for the Hessian")
    rng = torch.Generator().manual_seed(23)
    device = torch.device("cuda", torch.cuda.current_device())
    linear = torch.nn.Linear(16, 8, bias=False, device=device)
    with torch.no_grad():
        linear.weight.copy_(torch.randn((8, 16), generator=rng))
    samples = torch.randn((32, 16), generator=rng).to(device)
    config = GPTQConfig(
        bits=4,
        group_size=8,
        desc_act=False,
        jointq=JointQConfig(device="cpu", regularization=0.0, retry_ratio=0.0),
    )

    task, result = _run_quantizer(JointQ, linear, config, [samples])

    assert task.jointq_diagnostics["retried"]
    assert all(tensor.device == device for tensor in result[:4])
    residual = samples.cpu().double() @ (linear.weight.detach() - result[0]).cpu().double().T
    assert result[5] == pytest.approx(residual.square().sum().item() / len(samples), rel=1e-6)


def test_jointq_falls_back_when_all_calibration_columns_are_dead():
    linear = torch.nn.Linear(16, 8, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.linspace(-1.0, 1.0, 128).reshape(8, 16))
    config = GPTQConfig(bits=4, group_size=8, jointq=True)
    samples = torch.zeros(8, 16)
    _, expected = _run_quantizer(GPTQ, linear, copy.deepcopy(config), [])

    _, result = _run_quantizer(JointQ, linear, config, [samples])

    assert result[-1] == len(samples)
    assert isinstance(result[5], str) and result[5].startswith("fallback(rtn)")
    for actual, reference in zip(result[:4], expected[:4]):
        torch.testing.assert_close(actual, reference, atol=0.0, rtol=0.0)


def test_local_search_keeps_a_good_grid_when_curvature_is_below_tolerance():
    hessian = torch.tensor([[2.0, 0.5], [0.5, 1.5]], dtype=torch.float64) * 1e-15
    plan = _build_group_plan(torch.tensor([0, 0]), 1)
    codes = torch.tensor([[15, 14]])
    scales = torch.tensor([[2.0]], dtype=torch.float64)
    weight = torch.tensor([[14.0, 12.0]], dtype=torch.float64)

    new_codes, new_scales, phi, _ = _local_search(
        weight,
        hessian,
        codes.clone(),
        scales.clone(),
        plan,
        8.0,
        15,
        tolerance=1e-12,
        stall_fraction=0.1,
        active_fraction=0.1,
        re_solve_low=0.2,
        re_solve_high=0.6,
        iteration_cap=20,
        max_passes=2,
        nsamples=16,
        scale_bound=8190.0,
    )

    torch.testing.assert_close(new_codes, codes)
    torch.testing.assert_close(new_scales, scales)
    assert phi.item() == 0.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_jointq_replay_matches_decoded_packed_grid(dtype):
    rng = torch.Generator().manual_seed(49)
    linear = torch.nn.Linear(32, 8, bias=False, dtype=dtype)
    with torch.no_grad():
        weights = torch.randn((8, 32), generator=rng)
        weights[0] *= 2**-22
        linear.weight.copy_(weights)
    samples = torch.randn((48, 32), generator=rng)
    config = GPTQConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        jointq=JointQConfig(regularization=0.0, adaptive_retry=False),
    )

    _, (replay, scales, zeros, g_idx, *_) = _run_quantizer(JointQ, linear, config, [samples])

    with torch.no_grad():
        linear.weight.copy_(replay)
    packed = TorchLinear(
        bits=4,
        group_size=16,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=8,
        bias=False,
        format=FORMAT.GPTQ_V2,
    )
    packed.pack_original(linear, scales, zeros, g_idx)

    shifts = 4 * torch.arange(8)
    words = packed.qweight.to(torch.int64)
    codes = ((words.unsqueeze(1) >> shifts.view(1, -1, 1)) & 15).reshape(32, 8).T
    zero = (packed.qzeros.to(torch.int64) >> shifts) & 15
    assert torch.equal(zero, torch.full_like(zero, 8))
    assert codes[0].ne(8).any()
    reconstructed = (codes - 8) * packed.scales.float().index_select(0, g_idx.long()).T
    torch.testing.assert_close(replay, reconstructed.to(dtype), atol=0.0, rtol=0.0)


def test_jointq_fp16_scale_rounding_keeps_the_largest_weight_finite():
    linear = torch.nn.Linear(8, 1, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[0, 0] = 65504.0
    config = GPTQConfig(
        bits=4,
        group_size=-1,
        jointq=JointQConfig(regularization=0.0, adaptive_retry=False),
    )
    # The clipping candidate uses code +7 and scale 65504 / 7. Rounding the
    # scale to the nearest FP16 value (9360) reconstructs 65520, which overflows.
    _, (replay, scales, _, _, *_) = _run_quantizer(JointQ, linear, config, [torch.eye(8)])

    assert scales.item() == 9352.0
    expected = torch.tensor([[7 * 9352.0] + [0.0] * 7], dtype=torch.float16)
    torch.testing.assert_close(replay, expected, atol=0.0, rtol=0.0)


def test_jointq_code_recovery_uses_fp32_at_the_packer_tie():
    plan = _build_group_plan(torch.tensor([0, 0, 0]), 1)
    scales = torch.tensor([[0.125 - 2**-29]], dtype=torch.float64)
    reconstruction = torch.tensor([[0.3125 - 2**-23, 0.3125, 0.3125 + 2**-23]])

    codes = _codes_from_reconstruction(reconstruction, scales, 8.0, plan, 15)

    # The packer rounds the scale to 0.125 first, so the middle lane is
    # exactly 10.5 in its operand domain and rounds to the even code.
    assert codes.tolist() == [[10, 10, 11]]


def test_solve_scales_propagates_operator_failure(monkeypatch):
    def fail_solve(*args, **kwargs):
        raise torch.OutOfMemoryError("solver workspace allocation failed")

    monkeypatch.setattr(torch.linalg, "solve_ex", fail_solve)
    with pytest.raises(torch.OutOfMemoryError, match="solver workspace"):
        _solve_scales(torch.eye(2).unsqueeze(0), torch.ones((1, 2)), scale_bound=1.0)


def test_jointq_fp64_probe_handles_unsupported_tensor_allocation(monkeypatch):
    def reject_fp64(*args, **kwargs):
        raise TypeError("float64 tensors are not supported")

    monkeypatch.setattr(torch, "eye", reject_fp64)

    assert JointQ._work_dtype(JointQConfig(), torch.device("cpu")) == torch.float32


def test_scale_only_group_proposal_respects_joint_refit_threshold():
    # Every integer move is non-improving. The fixed-code scale refit would
    # only reduce the loss by 0.0001, below the 0.001 acceptance threshold.
    weight = torch.tensor([[7.01, 0.0]], dtype=torch.float64)
    codes = torch.tensor([[15, 8]])
    scales = torch.ones(1, 1, dtype=torch.float64)
    new_codes, new_scales, phi, _ = _local_search(
        weight, torch.eye(2, dtype=torch.float64), codes.clone(), scales.clone(),
        _build_group_plan(torch.tensor([0, 0]), 1), 8.0, 15,
        tolerance=1e-5, stall_fraction=0.1, active_fraction=0.1,
        re_solve_low=0.2, re_solve_high=0.6, iteration_cap=20, max_passes=2,
        nsamples=100, scale_bound=8190.0,
    )

    torch.testing.assert_close(new_codes, codes)
    torch.testing.assert_close(new_scales, scales)
    assert phi.item() == pytest.approx(0.01**2)


def test_adaptive_retry_uses_relative_error_for_small_weights():
    linear = torch.nn.Linear(8, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1, 2, -3, 1, 2, -3, 1, 2]]) * 2.0**-25)
    config = GPTQConfig(bits=4, group_size=-1, jointq=JointQConfig(regularization=0.0, adaptive_retry=False))
    samples = torch.eye(8)
    _, (first, *_) = _run_quantizer(JointQ, linear, config, [samples])
    weight = linear.weight.detach().double()
    error = (weight - first.double()).square().sum() / weight.square().sum()
    assert 0 < error < 1
    config.jointq.adaptive_retry = True
    config.jointq.retry_ratio = error.item() / 2

    task, _ = _run_quantizer(JointQ, linear, config, [samples])

    assert task.jointq_diagnostics["relative_error"] == pytest.approx(error.item())
    assert task.jointq_diagnostics["retried"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_relative_weight_error_reads_one_scalar(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    generator = torch.Generator().manual_seed(11)
    weight = (torch.randn(8, 16, generator=generator) * 2.0**-25).to(device)
    quantized = weight + (torch.randn(8, 16, generator=generator) * 2.0**-27).to(device)
    difference = quantized.double() - weight.double()
    expected = float(
        (difference.square().sum() / weight.double().square().sum()).item()
    )

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        actual = JointQ._relative_weight_error(quantized, weight)

    assert actual == pytest.approx(expected, rel=1e-6)
    reads = sum(
        event.count
        for event in profile.key_averages()
        if event.key == "aten::_local_scalar_dense"
    )
    assert reads == 1
    zeros = torch.zeros_like(weight)
    assert JointQ._relative_weight_error(zeros, zeros) == 0.0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_jointq_retry_checks_solver_precision_once(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    probes = []

    class ObservedJointQ(JointQ):
        @staticmethod
        def _work_dtype(config, solver_device):
            probes.append(solver_device)
            return JointQ._work_dtype(config, solver_device)

    torch.manual_seed(775)
    layer = torch.nn.Linear(32, 8, bias=False, device=device)
    samples = torch.randn(48, 32, device=device)
    config = GPTQConfig(
        bits=4, group_size=16, desc_act=False, offload=OffloadConfig(enabled=False),
        jointq=JointQConfig(regularization=0.0, adaptive_retry=True, retry_ratio=0.0, max_passes=2),
    )
    task, result = _run_quantizer(ObservedJointQ, layer, config, [samples])
    assert task.jointq_diagnostics["retried"]
    assert torch.isfinite(result[0]).all()
    assert probes == [layer.weight.device]


def _integer_search_reference(
    group_energy,
    codes,
    hessian_block,
    *,
    zero,
    max_code,
    tolerance,
    stall_fraction,
    iteration_cap,
):
    """The pre-optimization loop, kept as an independent expected result."""

    dtype = group_energy.dtype
    rows = codes.shape[0]
    size = codes.shape[1]
    work = codes.to(dtype) - zero
    cache = work @ hessian_block
    beta = (work * group_energy).sum(dim=1)
    gamma = (work * cache).sum(dim=1)
    kappa = torch.where(
        gamma > tolerance,
        beta.clamp_min(0.0).square() / gamma.clamp_min(tolerance),
        torch.zeros_like(beta),
    )
    diag = hessian_block.diagonal()
    cap = int(iteration_cap) if iteration_cap else 10 * size
    iterations = 0
    for _ in range(cap):
        iterations += 1
        beta_plus = beta.unsqueeze(1) + group_energy
        gamma_plus = gamma.unsqueeze(1) + 2.0 * cache + diag.unsqueeze(0)
        ok_plus = (codes < max_code) & (gamma_plus > tolerance)
        kappa_plus = torch.where(
            ok_plus,
            beta_plus.clamp_min(0.0).square() / gamma_plus.clamp_min(tolerance),
            torch.zeros_like(beta_plus),
        )
        beta_minus = beta.unsqueeze(1) - group_energy
        gamma_minus = gamma.unsqueeze(1) - 2.0 * cache + diag.unsqueeze(0)
        ok_minus = (codes > 0) & (gamma_minus > tolerance)
        kappa_minus = torch.where(
            ok_minus,
            beta_minus.clamp_min(0.0).square() / gamma_minus.clamp_min(tolerance),
            torch.zeros_like(beta_minus),
        )
        best_plus, index_plus = kappa_plus.max(dim=1)
        best_minus, index_minus = kappa_minus.max(dim=1)
        take_plus = best_plus >= best_minus
        best = torch.where(take_plus, best_plus, best_minus)
        improvement = best - kappa
        if int((improvement < tolerance).sum()) > stall_fraction * rows:
            break
        move = improvement > tolerance
        if not bool(move.any()):
            break
        move_rows = move.nonzero(as_tuple=False).squeeze(1)
        index = torch.where(take_plus, index_plus, index_minus).index_select(0, move_rows)
        delta = torch.where(take_plus, 1, -1).to(torch.int64).index_select(0, move_rows)
        codes[move_rows, index] += delta
        chosen_beta = torch.where(
            take_plus,
            beta_plus.gather(1, index_plus.unsqueeze(1)).squeeze(1),
            beta_minus.gather(1, index_minus.unsqueeze(1)).squeeze(1),
        )
        chosen_gamma = torch.where(
            take_plus,
            gamma_plus.gather(1, index_plus.unsqueeze(1)).squeeze(1),
            gamma_minus.gather(1, index_minus.unsqueeze(1)).squeeze(1),
        )
        chosen_kappa = torch.where(
            take_plus,
            kappa_plus.gather(1, index_plus.unsqueeze(1)).squeeze(1),
            kappa_minus.gather(1, index_minus.unsqueeze(1)).squeeze(1),
        )
        beta[move_rows] = chosen_beta.index_select(0, move_rows)
        gamma[move_rows] = chosen_gamma.index_select(0, move_rows)
        kappa[move_rows] = chosen_kappa.index_select(0, move_rows)
        cache[move_rows] += (
            delta.to(dtype).unsqueeze(1) * hessian_block.index_select(1, index).T
        )
    work = codes.to(dtype) - zero
    cache = work @ hessian_block
    beta = (work * group_energy).sum(dim=1)
    gamma = (work * cache).sum(dim=1)
    sigma = torch.where(
        (gamma > tolerance) & (beta > 0),
        beta / gamma,
        torch.zeros_like(beta),
    )
    return codes, sigma, iterations


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size,rows", [(7, 1), (32, 5), (128, 64)])
def test_integer_search_matches_the_reference_loop(device, dtype, size, rows):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    torch.manual_seed(20261214 + size)
    energy = torch.randn(rows, size, device=device, dtype=dtype)
    codes = torch.randint(0, 16, (rows, size), device=device, dtype=torch.int64)
    hessian = torch.randn(size, size, device=device, dtype=dtype)
    hessian = hessian @ hessian.T / size
    kwargs = {
        "zero": 8.0,
        "max_code": 15,
        "tolerance": 1e-12,
        "stall_fraction": 0.1,
        "iteration_cap": 10 * size,
    }

    expected_codes, expected_sigma, _ = _integer_search_reference(
        energy, codes.clone(), hessian, **kwargs
    )
    actual_codes, actual_sigma = _integer_search(
        energy, codes.clone(), hessian, **kwargs
    )

    assert torch.equal(actual_codes, expected_codes)
    assert torch.equal(actual_sigma, expected_sigma)


def test_integer_search_batches_host_synchronization(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")

    torch.manual_seed(20261214)
    rows, size = 256, 128
    energy = torch.randn(rows, size, device="cuda", dtype=torch.float64).abs()
    codes = torch.full((rows, size), 8, device="cuda", dtype=torch.int64)
    hessian = torch.randn(size, size, device="cuda", dtype=torch.float64)
    hessian = hessian @ hessian.T / size
    kwargs = {
        "zero": 8.0,
        "max_code": 15,
        "tolerance": 1e-12,
        "stall_fraction": 1.0,
        "iteration_cap": 10 * size,
    }

    # Warm the compiled block before counting the host decisions.
    _integer_search(energy, codes.clone(), hessian, **kwargs)
    _, _, iterations = _integer_search_reference(
        energy, codes.clone(), hessian, **kwargs
    )
    assert iterations > 100

    calls = {"count": 0}
    original = torch.Tensor.__bool__

    def counted(self):
        calls["count"] += 1
        return original(self)

    monkeypatch.setattr(torch.Tensor, "__bool__", counted)
    _integer_search(energy, codes.clone(), hessian, **kwargs)
    monkeypatch.undo()

    # One host decision per block, not one (or two) per iteration.
    assert calls["count"] <= (10 * size) // _INTEGER_SEARCH_BLOCK + 2
    assert calls["count"] * 4 < iterations
