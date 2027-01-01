# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=4

"""Bound TesseraQ quantization-time scratch and pin its arithmetic contract.

TesseraQ previously expanded per-group scale/zero metadata into full
``[out, in]`` FP32 planes for initialization, every training forward/backward,
hardening and finalization, while the training graph retained those planes
until backward.  These tests pin the bounded peak and the bitwise outputs
against independent expanded-grid references and an FP64 gradient oracle.
"""

from __future__ import annotations

import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.tesseraq_processor import (
    TesseraQProcessor,
    _fresh_value,
    _TesseraQLinear,
)
from gptqmodel.quantization.config import TesseraQConfig
from gptqmodel.quantization.tesseraq import (
    TesseraQGrid,
    TesseraQState,
    build_grid,
    finalize,
    initialize_state,
    select_hardening,
    soft_dequant,
)
from tests.memory_measurement import measure_peak_memory


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    if actual.is_floating_point():
        width = actual.element_size()
        view = {2: torch.int16, 4: torch.int32, 8: torch.int64}[width]
        return torch.equal(
            actual.contiguous().reshape(-1).view(view),
            expected.contiguous().reshape(-1).view(view),
        )
    return torch.equal(actual, expected)


def _measure_peak(device: str, run, ignore=()) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
        del result
        return peak
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak / MIB


# ---------------------------------------------------------------------------
# Independent expanded-grid references.  Expected values never call the
# implementation's chunked/broadcast helpers.
# ---------------------------------------------------------------------------


def _work_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _ref_expand(grid: TesseraQGrid, dtype: torch.dtype):
    idx = grid.g_idx.to(torch.int64)
    return (
        grid.scale.index_select(1, idx).to(dtype=dtype),
        grid.zero.index_select(1, idx).to(dtype=dtype),
    )


def _ref_inverse(value: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "rectified":
        return torch.log(value + 0.1) - torch.log(1.1 - value)
    zero = value <= 0
    one = value >= 1
    safe = torch.where(zero | one, torch.full_like(value, 0.5), value)
    result = torch.log(safe) - torch.log1p(-safe)
    return torch.where(
        zero,
        torch.full_like(result, -float("inf")),
        torch.where(one, torch.full_like(result, float("inf")), result),
    )


def _ref_initialize(weight, grid, activation):
    work_dtype = _work_dtype(weight)
    w = weight.to(dtype=work_dtype)
    scale_exp, _ = _ref_expand(grid, work_dtype)
    quotient = w / scale_exp
    fraction = (quotient - torch.floor(quotient)).clamp(0.0, 1.0)
    if activation == "sigmoid":
        eps = torch.finfo(work_dtype).eps
        fraction = fraction.clamp(min=eps, max=1.0 - eps)
    nu = _ref_inverse(fraction, activation).to(dtype=torch.float32)
    return nu


def _ref_alpha(nu, hard_mask, hard_code, activation, work_dtype):
    nu_work = nu.to(dtype=work_dtype)
    if activation == "rectified":
        soft = torch.clamp(1.2 * torch.sigmoid(nu_work) - 0.1, 0.0, 1.0)
    else:
        soft = torch.sigmoid(nu_work)
    return torch.where(hard_mask, hard_code.to(dtype=work_dtype), soft)


def _ref_factor(v, activation, use_scale_factor, work_dtype):
    if not use_scale_factor:
        return None
    v_work = v.to(dtype=work_dtype)
    if activation == "rectified":
        h = torch.clamp(1.2 * torch.sigmoid(v_work) - 0.1, 0.0, 1.0)
    else:
        h = torch.sigmoid(v_work)
    return 2.0 * h


def _ref_soft_dequant(weight, grid, state, activation, use_scale_factor):
    work_dtype = _work_dtype(weight)
    w = weight.to(dtype=work_dtype)
    scale_exp, zero_exp = _ref_expand(grid, work_dtype)
    alpha = _ref_alpha(state.nu, state.hard_mask, state.hard_code, activation, work_dtype)
    if use_scale_factor:
        factor = _ref_factor(state.v, activation, True, work_dtype)
        factor_exp = factor.index_select(1, grid.g_idx.to(torch.int64))
    else:
        factor_exp = torch.ones_like(scale_exp)
    code = torch.clamp(torch.floor(w / scale_exp) + alpha + zero_exp, 0.0, float(grid.maxq))
    return scale_exp * factor_exp * (code - zero_exp)


def _ref_fold_scale(scale, v, activation, use_scale_factor, dtype):
    work_dtype = torch.float64 if scale.dtype == torch.float64 or v.dtype == torch.float64 else torch.float32
    scale_work = scale.to(dtype=work_dtype)
    if use_scale_factor:
        v_work = v.to(dtype=work_dtype)
        if activation == "rectified":
            h = torch.clamp(1.2 * torch.sigmoid(v_work) - 0.1, 0.0, 1.0)
        else:
            h = torch.sigmoid(v_work)
        factor = 2.0 * h
    else:
        factor = torch.ones_like(scale_work)
    return (scale_work * factor).to(dtype=dtype)


def _ref_finalize(weight, grid, state, activation, use_scale_factor, scale_dtype):
    work_dtype = _work_dtype(weight)
    w = weight.to(dtype=work_dtype)
    scale_exp, zero_exp = _ref_expand(grid, work_dtype)
    hard_alpha = torch.where(
        state.hard_mask,
        state.hard_code.to(dtype=work_dtype),
        (state.nu > 0).to(dtype=work_dtype),
    )
    code_float = torch.clamp(
        torch.floor(w / scale_exp) + hard_alpha + zero_exp,
        min=0.0,
        max=float(grid.maxq),
    )
    codes = torch.round(code_float).to(dtype=torch.int32)
    scales = _ref_fold_scale(grid.scale, state.v, activation, use_scale_factor, scale_dtype)
    zeros = torch.round(grid.zero).to(dtype=torch.int32)
    g_idx = grid.g_idx.to(dtype=torch.int32)
    idx = g_idx.to(torch.int64)
    dequantized = scales.index_select(1, idx).to(torch.float32) * (
        codes.to(torch.float32) - zeros.index_select(1, idx).to(torch.float32)
    )
    return codes, scales, zeros, g_idx, dequantized


def _boundary_weight(device: str, rows: int = 8, cols: int = 17, dtype=torch.float32):
    generator = torch.Generator().manual_seed(2026 + rows * 31 + cols)
    weight = torch.round(torch.randn((rows, cols), generator=generator) * 8.0) / 8.0
    weight[0].zero_()
    weight[1].fill_(2.0)
    weight[2].fill_(-1.5)
    weight[3, : cols // 2].zero_()
    return weight.to(device=device, dtype=dtype)


def _state_from_nu(nu, v):
    hard_mask = torch.zeros_like(nu, dtype=torch.bool)
    hard_code = torch.zeros_like(nu, dtype=torch.int32)
    return TesseraQState(nu=nu, v=v, hard_mask=hard_mask, hard_code=hard_code)


# ---------------------------------------------------------------------------
# Bitwise arithmetic controls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("activation", ["rectified", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_initialize_state_bitwise_matches_expanded_reference(device, activation, dtype):
    weight = _boundary_weight(device, dtype=dtype)
    grid = build_grid(weight, bits=4, group_size=5)
    state = initialize_state(weight, grid, activation=activation)
    expected = _ref_initialize(weight, grid, activation)

    assert _bit_equal(state.nu, expected)
    assert state.nu.dtype is torch.float32
    assert torch.equal(state.v, torch.zeros_like(grid.scale))
    assert not bool(state.hard_mask.any())
    assert not bool(state.hard_code.any())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("activation", ["rectified", "sigmoid"])
@pytest.mark.parametrize("use_scale_factor", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_soft_dequant_bitwise_matches_expanded_reference(device, activation, use_scale_factor, dtype):
    weight = _boundary_weight(device, dtype=dtype)
    grid = build_grid(weight, bits=4, group_size=5)
    state = initialize_state(weight, grid, activation=activation)
    # Mix hardened and soft entries; keep the hardened code binary.
    state.hard_mask[1, 2] = True
    state.hard_code[1, 2] = 1
    state.hard_mask[4, 7] = True
    state.hard_code[4, 7] = 0
    state.v.copy_(torch.linspace(-1.5, 1.5, state.v.numel()).reshape(state.v.shape))

    actual = soft_dequant(weight, grid, state, activation=activation, use_scale_factor=use_scale_factor)
    expected = _ref_soft_dequant(weight, grid, state, activation, use_scale_factor)
    assert _bit_equal(actual, expected)


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
@pytest.mark.parametrize("activation", ["rectified", "sigmoid"])
def test_soft_dequant_gradients_match_fp64_oracle(device, activation):
    generator = torch.Generator().manual_seed(44)
    weight = torch.randn((6, 10), generator=generator, dtype=torch.float32).to(device)
    grid = build_grid(weight, bits=4, group_size=4)
    state = initialize_state(weight, grid, activation=activation)
    state.hard_mask[0, 0] = True
    state.hard_code[0, 0] = 1
    state.hard_mask[3, 6] = True
    state.hard_code[3, 6] = 0
    state.v.copy_(torch.linspace(-1.0, 1.0, state.v.numel()).reshape(state.v.shape))

    nu = state.nu.clone().requires_grad_(True)
    v = state.v.clone().requires_grad_(True)
    actual_state = TesseraQState(nu=nu, v=v, hard_mask=state.hard_mask, hard_code=state.hard_code)
    actual = soft_dequant(weight, grid, actual_state, activation=activation)
    actual.sum().backward()

    # Independent FP64 oracle on the same stored state.
    w64 = weight.to(torch.float64)
    scale64, zero64 = _ref_expand(grid, torch.float64)
    hard_mask = state.hard_mask
    hard_code = state.hard_code
    nu64 = state.nu.to(torch.float64).clone().requires_grad_(True)
    v64 = state.v.to(torch.float64).clone().requires_grad_(True)
    if activation == "rectified":
        soft_alpha64 = torch.clamp(1.2 * torch.sigmoid(nu64) - 0.1, 0.0, 1.0)
        factor64 = 2.0 * torch.clamp(1.2 * torch.sigmoid(v64) - 0.1, 0.0, 1.0)
    else:
        soft_alpha64 = torch.sigmoid(nu64)
        factor64 = 2.0 * torch.sigmoid(v64)
    alpha64 = torch.where(hard_mask, hard_code.to(torch.float64), soft_alpha64)
    factor_exp64 = factor64.index_select(1, grid.g_idx.to(torch.int64))
    code64 = torch.clamp(torch.floor(w64 / scale64) + alpha64 + zero64, min=0.0, max=float(grid.maxq))
    expected = scale64 * factor_exp64 * (code64 - zero64)
    expected.sum().backward()

    torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(nu.grad, nu64.grad.to(nu.dtype), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(v.grad, v64.grad.to(v.dtype), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_soft_dequant_backward_saves_no_full_plane(device):
    weight = torch.randn(32, 48, device=device)
    grid = build_grid(weight, bits=4, group_size=8)
    state = initialize_state(weight, grid)
    state.nu.requires_grad_(True)
    state.v.requires_grad_(True)
    existing = {
        tensor.untyped_storage().data_ptr()
        for tensor in (
            weight,
            grid.scale,
            grid.zero,
            grid.g_idx,
            state.nu,
            state.v,
            state.hard_mask,
            state.hard_code,
        )
    }
    saved_new = []

    def pack(tensor):
        ptr = tensor.untyped_storage().data_ptr()
        if ptr not in existing:
            saved_new.append(tensor.numel() * tensor.element_size())
        return tensor

    def unpack(tensor):
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        output = soft_dequant(weight, grid, state)
    assert output.shape == weight.shape
    # The old implementation saved expanded scale/zero, code and alpha planes.
    assert sum(saved_new) == 0, f"{device} saved {sum(saved_new)} new bytes for backward"


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("activation", ["rectified", "sigmoid"])
@pytest.mark.parametrize("use_scale_factor", [True, False])
@pytest.mark.parametrize("weight_dtype,scale_dtype", [(torch.float32, torch.float16), (torch.float64, torch.float32)])
def test_finalize_bitwise_matches_expanded_reference(device, activation, use_scale_factor, weight_dtype, scale_dtype):
    weight = _boundary_weight(device, rows=7, cols=13, dtype=weight_dtype)
    grid = build_grid(weight, bits=4, group_size=4)
    state = initialize_state(weight, grid, activation=activation)
    state.hard_mask[0, 0] = True
    state.hard_code[0, 0] = 1
    state.hard_mask[2, 5] = True
    state.hard_code[2, 5] = 0
    state.v.copy_(torch.linspace(-1.0, 1.0, state.v.numel()).reshape(state.v.shape))

    result = finalize(
        weight,
        grid,
        state,
        activation=activation,
        use_scale_factor=use_scale_factor,
        scale_dtype=scale_dtype,
        loss_before=0.25,
        loss_after=0.125,
    )
    codes, scales, zeros, g_idx, dequantized = _ref_finalize(
        weight, grid, state, activation, use_scale_factor, scale_dtype
    )
    assert _bit_equal(result.codes, codes)
    assert _bit_equal(result.scales, scales)
    assert _bit_equal(result.zeros, zeros)
    assert _bit_equal(result.g_idx, g_idx)
    assert _bit_equal(result.dequantized, dequantized)
    assert result.loss_before == 0.25
    assert result.loss_after == 0.125


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("direction", ["high_score", "low_score"])
@pytest.mark.parametrize("activation", ["rectified", "sigmoid"])
def test_select_hardening_matches_stable_sort_oracle(device, direction, activation):
    # Tie-heavy scores: a few distinct alpha levels repeated across the grid.
    alphas = torch.tensor([[0.1, 0.5, 0.5, 0.25], [0.5, 0.1, 0.25, 0.5]], dtype=torch.float32)
    if activation == "rectified":
        nu = torch.log((alphas + 0.1) / (1.1 - alphas))
    else:
        nu = torch.log(alphas) - torch.log1p(-alphas)
    nu = nu.to(device=device, dtype=torch.float32)
    v = torch.zeros((2, 1), dtype=torch.float32, device=device)
    state = TesseraQState(
        nu=nu,
        v=v,
        hard_mask=torch.zeros_like(nu, dtype=torch.bool),
        hard_code=torch.zeros_like(nu, dtype=torch.int32),
    )
    state.hard_mask[0, 0] = True
    state.hard_code[0, 0] = 1
    original_mask = state.hard_mask.clone()
    original_code = state.hard_code.clone()
    original_nu = state.nu.clone()

    result = select_hardening(state, 0.5, direction=direction, activation=activation)

    # Independent stable-sort oracle on the stored FP32 scores.
    scores = torch.abs(
        (
            torch.clamp(1.2 * torch.sigmoid(state.nu) - 0.1, 0.0, 1.0)
            if activation == "rectified"
            else torch.sigmoid(state.nu)
        )
        - 0.5
    )
    scores = torch.where(state.hard_mask, torch.full_like(scores, 0.5), scores)
    ordered = torch.sort(scores.reshape(-1), stable=True).values
    count = ordered.numel()
    q = 0.5 if direction == "high_score" else 0.5
    position = float(q) * (count - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    threshold = (
        ordered[lower]
        if upper == lower
        else ordered[lower] * (1.0 - (position - lower)) + ordered[upper] * (position - lower)
    )
    eligible = scores > threshold if direction == "high_score" else scores < threshold
    newly = (~state.hard_mask) & eligible
    expected_mask = state.hard_mask | eligible
    expected_code = state.hard_code.clone()
    expected_code[newly] = (state.nu > 0).to(torch.int32)[newly]

    assert torch.equal(result.hard_mask, expected_mask)
    assert torch.equal(result.hard_code, expected_code)
    # Input state remains untouched.
    assert torch.equal(state.hard_mask, original_mask)
    assert torch.equal(state.hard_code, original_code)
    assert torch.equal(state.nu, original_nu)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,group_size", [((1, 1), 1), ((2, 1), 4), ((1, 5), 8), ((3, 7), 2)])
def test_single_column_and_oversized_group_boundaries(device, shape, group_size):
    rows, cols = shape
    generator = torch.Generator().manual_seed(17 + rows * 3 + cols)
    weight = torch.round(torch.randn(shape, generator=generator) * 4.0) / 4.0
    weight = weight.to(device=device, dtype=torch.float32)
    if rows > 0:
        weight[0].zero_()
    grid = build_grid(weight, bits=4, group_size=group_size)
    state = initialize_state(weight, grid)
    assert _bit_equal(state.nu, _ref_initialize(weight, grid, "rectified"))
    actual = soft_dequant(weight, grid, state)
    assert _bit_equal(actual, _ref_soft_dequant(weight, grid, state, "rectified", True))
    result = finalize(weight, grid, state, scale_dtype=torch.float32)
    codes, scales, zeros, g_idx, dequantized = _ref_finalize(weight, grid, state, "rectified", True, torch.float32)
    for actual_tensor, expected_tensor in (
        (result.codes, codes),
        (result.scales, scales),
        (result.zeros, zeros),
        (result.g_idx, g_idx),
        (result.dequantized, dequantized),
    ):
        assert _bit_equal(actual_tensor, expected_tensor)


# ---------------------------------------------------------------------------
# Peak scratch bounds.  Thresholds sit between the expanded-grid baseline and
# the bounded broadcast/chunked implementation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_build_grid_peak_is_bounded(device):
    weight = torch.randn(2048, 2048, device=device)
    peak = _measure_peak(device, lambda: build_grid(weight, 4, 128), ignore=[weight])
    assert peak < 8.0, f"{device} build_grid peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_initialize_state_peak_is_bounded(device):
    weight = torch.randn(2048, 2048, device=device)
    grid = build_grid(weight, 4, 128)
    ignore = [weight, grid.scale, grid.zero, grid.g_idx]
    peak = _measure_peak(device, lambda: initialize_state(weight, grid), ignore=ignore)
    assert peak < 65.0, f"{device} initialize_state peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_soft_dequant_peak_is_bounded(device):
    weight = torch.randn(2048, 2048, device=device)
    grid = build_grid(weight, 4, 128)
    state = initialize_state(weight, grid)
    state.nu.requires_grad_(True)
    state.v.requires_grad_(True)
    ignore = [
        weight,
        grid.scale,
        grid.zero,
        grid.g_idx,
        state.nu,
        state.v,
        state.hard_mask,
        state.hard_code,
    ]

    def run():
        state.nu.grad = None
        state.v.grad = None
        output = soft_dequant(weight, grid, state)
        output.sum().backward()
        return output

    peak = _measure_peak(device, run, ignore=ignore)
    assert peak < 100.0, f"{device} soft_dequant peak {peak:.2f} MiB"


@pytest.mark.parametrize(
    "device,budget", [("cpu", 16.0), ("cuda", 40.0)] if torch.cuda.is_available() else [("cpu", 16.0)]
)
def test_select_hardening_peak_is_bounded(device, budget):
    weight = torch.randn(1024, 1024, device=device)
    grid = build_grid(weight, 4, 128)
    state = initialize_state(weight, grid)
    ignore = [
        weight,
        grid.scale,
        grid.zero,
        grid.g_idx,
        state.nu,
        state.v,
        state.hard_mask,
        state.hard_code,
    ]
    peak = _measure_peak(device, lambda: select_hardening(state, 0.8), ignore=ignore)
    assert peak < budget, f"{device} select_hardening peak {peak:.2f} MiB >= {budget:.1f}"


@pytest.mark.parametrize("device", DEVICES)
def test_finalize_peak_is_bounded(device):
    weight = torch.randn(2048, 2048, device=device)
    grid = build_grid(weight, 4, 128)
    state = initialize_state(weight, grid)
    ignore = [
        weight,
        grid.scale,
        grid.zero,
        grid.g_idx,
        state.nu,
        state.v,
        state.hard_mask,
        state.hard_code,
    ]
    peak = _measure_peak(device, lambda: finalize(weight, grid, state), ignore=ignore)
    assert peak < 60.0, f"{device} finalize peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size,budget", [(1024, 75.0), (2048, 220.0)])
def test_processor_peak_is_bounded(device, size, budget):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(size, size, bias=False, device=device)

        def forward(self, hidden):
            return self.proj(hidden)

    torch.manual_seed(11)
    block = Block()
    module = NamedModule(block.proj, "proj", "layers.0.proj", 0)
    batches = [torch.randn(1, 4, size, device=device) for _ in range(4)]
    with torch.inference_mode():
        targets = [[block(batch)] for batch in batches]

    def run():
        processor = TesseraQProcessor(
            tokenizer=None,
            qcfg=TesseraQConfig(
                bits=4,
                group_size=128,
                rounds=1,
                thresholds=(0.8,),
                iterations=1,
                batch_size=4,
                learning_rate=1e-3,
                optimize_scale=True,
                seed=42,
            ),
            calibration=None,
        )
        processor.preprocess(module)
        processor._optimize_layer(
            layer_index=0,
            pristine=block,
            noisy_inputs=[[batch] for batch in batches],
            clean_inputs=[[batch] for batch in batches],
            layer_kwargs=[{} for _ in batches],
            targets=targets,
            layer_module=block,
            position_ids=None,
            attention_masks=None,
        )
        return processor._layer_results["layers.0.proj"]

    if device == "cuda":
        report = measure_peak_memory(
            run,
            baseline_matmul_shapes=[((4, size), (size, size), torch.float32)],
            device=device,
        )
        if size == 1024:
            allowance = 28 * MIB if torch.version.hip is not None else 44 * MIB
        else:
            allowance = 124 * MIB if torch.version.hip is not None else 196 * MIB
        report.assert_within(allowance, label=f"TesseraQ processor {size}")
    else:
        # Warm the allocator before measuring steady-state scratch.
        run()
        peak = _measure_peak(device, run, ignore=[])
        assert peak < budget, f"{device} processor {size} peak {peak:.2f} MiB >= {budget:.1f}"


# ---------------------------------------------------------------------------
# Processor transient planes.  These pin the single-allocation source weight,
# the no-copy fresh-value path and the in-place squared residual.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "source_dtype,budget",
    [(torch.float16, 24.0), (torch.float32, 4.0)],
)
def test_tesseraq_linear_fallback_source_weight_plane(device, source_dtype, budget):
    torch.manual_seed(3)
    size = 2048
    linear = torch.nn.Linear(size, size, bias=False, device=device, dtype=source_dtype)
    grid = build_grid(linear.weight.detach(), bits=4, group_size=128)
    state = initialize_state(linear.weight.detach(), grid)
    ignored = [
        linear.weight,
        grid.scale,
        grid.zero,
        grid.g_idx,
        state.nu,
        state.v,
        state.hard_mask,
        state.hard_code,
    ]
    wrapper_holder = {}

    def build():
        wrapper = _TesseraQLinear(
            linear, grid, state, activation="rectified", use_scale_factor=True
        )
        wrapper_holder["wrapper"] = wrapper
        return wrapper

    peak = _measure_peak(device, build, ignore=ignored)
    assert peak < budget, f"{device} {source_dtype} wrapper peak {peak:.2f} MiB >= {budget:.1f}"
    wrapper = wrapper_holder.pop("wrapper")
    assert wrapper.source_weight.dtype == torch.float32
    if source_dtype == torch.float32:
        assert (
            wrapper.source_weight.untyped_storage().data_ptr()
            == linear.weight.untyped_storage().data_ptr()
        )


@pytest.mark.parametrize("device", DEVICES)
def test_tesseraq_fresh_value_single_alloc_and_reuse(device):
    target_device = (
        torch.device("cuda", torch.cuda.current_device())
        if device == "cuda"
        else torch.device(device)
    )
    torch.manual_seed(4)
    half = torch.randn((1, 1024, 4096), device=device, dtype=torch.float16)
    converted = {}

    def convert():
        value = _fresh_value(half, target_device, torch.float32)
        converted["value"] = value
        return value

    peak = _measure_peak(device, convert, ignore=[half])
    assert peak < 20.0, f"{device} fresh cast peak {peak:.2f} MiB"
    value = converted.pop("value")
    assert value.dtype == torch.float32
    assert value.shape == half.shape

    plain = torch.randn((64, 64), device=device, dtype=torch.float32)
    reused = _fresh_value(plain, target_device, torch.float32)
    assert (
        reused.untyped_storage().data_ptr()
        == plain.untyped_storage().data_ptr()
    )
    assert not reused.is_inference()

    with torch.inference_mode():
        inference = torch.randn((64, 64), device=device, dtype=torch.float32)
    copied = _fresh_value(inference, target_device, torch.float32)
    assert (
        copied.untyped_storage().data_ptr()
        != inference.untyped_storage().data_ptr()
    )
    assert not copied.is_inference()
    torch.testing.assert_close(copied, inference, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_tesseraq_token_squared_errors_plane_and_parity(device):
    torch.manual_seed(5)
    produced = torch.randn((2048, 2048), device=device, dtype=torch.float32)
    target = torch.randn((2048, 2048), device=device, dtype=torch.float32)
    output = {}

    def run():
        errors = TesseraQProcessor._token_squared_errors(produced, target, None)
        output["errors"] = errors
        return errors

    peak = _measure_peak(device, run, ignore=[produced, target])
    assert peak < 24.0, f"{device} token error peak {peak:.2f} MiB"
    errors = output.pop("errors")
    expected = (produced.double() - target.double()).square().sum(dim=-1)
    torch.testing.assert_close(errors.double(), expected, rtol=1e-5, atol=1e-3)

    # Masked rows select before squaring; empty outputs stay empty.
    produced_small = torch.randn((4, 3, 8), device=device, dtype=torch.float16)
    target_small = torch.randn((4, 3, 8), device=device, dtype=torch.float16)
    keep = torch.tensor(
        [[True, False, True], [False, False, False], [True, True, False], [False, True, True]],
        device=device,
    )
    actual = TesseraQProcessor._token_squared_errors(produced_small, target_small, keep)
    selected = (produced_small.float() - target_small.float())[keep]
    torch.testing.assert_close(actual, selected.square().sum(dim=-1), rtol=0, atol=0)
    empty = TesseraQProcessor._token_squared_errors(
        torch.empty((0, 8), device=device), torch.empty((0, 8), device=device), None
    )
    assert empty.shape == (0,)
