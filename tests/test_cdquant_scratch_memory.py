# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded transient scratch for the CDQuant codec and quantization solver."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import cdquant_codec as codec
from gptqmodel.quantization.cdquant import (
    CDQUANT_GAMMA_GRID,
    _assemble_grid,
    _build_owc_candidates,
    _initial_gamma_indices,
    _refine_gamma_indices,
    solve_cdquant_weight,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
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
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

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
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


@pytest.mark.parametrize("device", DEVICES)
def test_cdquant_codec_pack_and_unpack_scratch_bounded(device):
    torch.manual_seed(102)
    rows, columns, bits = 1024, 2048, 3
    codes = torch.randint(
        0, 1 << bits, (rows, columns), dtype=torch.uint8, device=device
    )
    probe = _LiveBytesProbe(ignore=(codes,))
    with probe:
        packed = codec.pack_codes(codes, bits)
    # The pre-fix int64 padded plane held 23.9 MB on this shape.
    assert probe.peak < 18_000_000, (
        f"pack_codes held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )
    probe = _LiveBytesProbe(ignore=(packed,))
    with probe:
        unpacked = codec.unpack_codes(
            packed, rows, columns, bits, check_padding=False
        )
    # The pre-fix int64 padded plane held 14.7 MB on this shape.
    assert probe.peak < 12_000_000, (
        f"unpack_codes held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )
    assert torch.equal(unpacked, codes)


@pytest.mark.parametrize("device", DEVICES)
def test_cdquant_codec_affine_encode_decode_scratch_bounded(device):
    torch.manual_seed(103)
    rows, columns, bits, group_size = 1024, 2048, 2, 128
    groups = columns // group_size
    weight = torch.randn(rows, columns, dtype=torch.float32, device=device)
    scales = torch.rand(rows, groups, dtype=torch.float16, device=device) + 0.1
    offsets = torch.randn(rows, groups, dtype=torch.float16, device=device)

    probe = _LiveBytesProbe(ignore=(weight, scales, offsets))
    with probe:
        codes = codec.encode_affine(weight, scales, offsets, group_size, bits)
    # The pre-fix full affine matrices and quotient held 42.1 MB on this shape.
    assert probe.peak < 24_000_000, (
        f"encode_affine held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )
    group_of_col = torch.arange(columns, device=device) // group_size
    expected = torch.round(
        (weight - offsets.float()[:, group_of_col])
        / scales.float()[:, group_of_col]
    ).clamp(0, (1 << bits) - 1).to(torch.uint8)
    assert torch.equal(codes, expected)

    packed = codec.pack_codes(codes, bits)
    probe = _LiveBytesProbe(ignore=(packed, scales, offsets))
    with probe:
        decoded = codec.decode_cdquant_weight(
            packed,
            scales,
            offsets,
            in_features=columns,
            group_size=group_size,
            bits=bits,
            out_features=rows,
            dtype=torch.float32,
            validate=False,
        )
    # The pre-fix expanded scale/offset and product planes held 35.7 MB.
    assert probe.peak < 24_000_000, (
        f"decode_cdquant_weight held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )
    head = 16
    expected_decode = (
        scales[:head].float()[:, group_of_col] * expected[:head].float()
        + offsets[:head].float()[:, group_of_col]
    )
    assert torch.equal(decoded[:head], expected_decode)


@pytest.mark.parametrize("device", DEVICES)
def test_cdquant_codec_chunking_is_bitwise_exact(monkeypatch, device):
    torch.manual_seed(104)
    rows, columns, bits = 17, 33, 3
    codes = torch.randint(
        0, 1 << bits, (rows, columns), dtype=torch.uint8, device=device
    )
    groups = (columns + 4 - 1) // 4
    scales = torch.rand(rows, groups, dtype=torch.float16, device=device) + 0.1
    offsets = torch.randn(rows, groups, dtype=torch.float16, device=device)
    weight = torch.randn(rows, columns, dtype=torch.float32, device=device)
    packed = codec.pack_codes(codes, bits)
    unpacked = codec.unpack_codes(packed, rows, columns, bits, check_padding=False)
    encoded = codec.encode_affine(weight, scales, offsets, 4, bits)
    decoded = codec.decode_cdquant_weight(
        packed,
        scales,
        offsets,
        in_features=columns,
        group_size=4,
        bits=bits,
        out_features=rows,
        dtype=torch.float32,
        validate=False,
    )
    monkeypatch.setattr(codec, "_CODEC_ROW_ELEMENT_BUDGET", 8)
    monkeypatch.setattr(codec, "_DECODE_ROW_ELEMENT_BUDGET", 8)
    assert torch.equal(codec.pack_codes(codes, bits), packed)
    assert torch.equal(
        codec.unpack_codes(packed, rows, columns, bits, check_padding=False),
        unpacked,
    )
    assert torch.equal(
        codec.encode_affine(weight, scales, offsets, 4, bits), encoded
    )
    assert torch.equal(
        codec.decode_cdquant_weight(
            packed,
            scales,
            offsets,
            in_features=columns,
            group_size=4,
            bits=bits,
            out_features=rows,
            dtype=torch.float32,
            validate=False,
        ),
        decoded,
    )


def _solver_inputs(device, rows=512, columns=2048):
    torch.manual_seed(303)
    weight = (
        torch.randn(rows, columns, dtype=torch.float64, device=device) * 0.5
    )
    calibration = torch.randn(64, columns, dtype=torch.float64, device=device)
    return weight, calibration.T @ calibration


@pytest.mark.parametrize("device", DEVICES)
def test_cdquant_solver_owc_scratch_bounded(device):
    weight, hessian = _solver_inputs(device)
    probe = _LiveBytesProbe(ignore=(weight, hessian))
    with probe:
        result = solve_cdquant_weight(
            weight,
            hessian,
            bits=2,
            group_size=-1,
            damping=0.01,
            owc_cd=False,
            cd_steps=0,
            bcd_steps=0,
            work_dtype=torch.float32,
        )
    # The pre-fix 32M-element candidate/product planes held 317.6 MB here.
    assert probe.peak < 200_000_000, (
        f"CDQuant OWC held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )
    assert result.quantized_weight.shape == weight.shape


@pytest.mark.parametrize("device", DEVICES)
def test_cdquant_solver_owc_cd_scratch_bounded(device):
    weight, hessian = _solver_inputs(device)
    probe = _LiveBytesProbe(ignore=(weight, hessian))
    with probe:
        result = solve_cdquant_weight(
            weight,
            hessian,
            bits=2,
            group_size=128,
            damping=0.01,
            owc_cd=True,
            cd_steps=0,
            bcd_steps=0,
            work_dtype=torch.float32,
        )
    # The pre-fix candidate and refinement planes held 229.0 MB here.
    assert probe.peak < 190_000_000, (
        f"CDQuant OWC-CD held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )
    assert result.stats["owc_cd_updates"] > 0


@pytest.mark.parametrize("device", DEVICES)
def test_cdquant_solver_small_row_damped_scratch_bounded(device):
    torch.manual_seed(4)
    rows, columns = 32, 2048
    weight = torch.randn(rows, columns, dtype=torch.float32, device=device) * 0.5
    calibration = torch.randn(8, columns, dtype=torch.float32, device=device)
    hessian = calibration.T @ calibration + torch.eye(
        columns, dtype=torch.float32, device=device
    ) * 0.1
    probe = _LiveBytesProbe(ignore=(weight, hessian))
    with probe:
        result = solve_cdquant_weight(
            weight,
            hessian,
            bits=2,
            group_size=columns,
            damping=0.01,
            owc_cd=True,
            cd_steps=0,
            bcd_steps=0,
            work_dtype=torch.float32,
        )
    # Holding the shared damped Hessian across OWC-CD refinement added a full
    # FP32 Hessian clone to the 32x2048 candidate/product planes (86.8 MiB
    # before this regression bound; base held 74.0 MiB).
    assert probe.peak < 76_000_000, (
        f"CDQuant small-row OWC-CD held {probe.peak / (1 << 20):.2f} MiB "
        "of live scratch"
    )
    assert result.quantized_weight.shape == weight.shape


def _fallback_groups(groups):
    return [
        {key: value for key, value in group.items() if key != "_stack"}
        for group in groups
    ]


def test_cdquant_vectorized_groups_match_per_group_path():
    torch.manual_seed(105)
    rows, columns, bits, group_size = 9, 16, 2, 4
    weight = torch.randn(rows, columns, dtype=torch.float64)
    calibration = torch.randn(24, columns, dtype=torch.float64)
    hessian = calibration.T @ calibration
    gamma_grid = tuple(CDQUANT_GAMMA_GRID)
    fast = _build_owc_candidates(
        weight,
        bits=bits,
        group_size=group_size,
        gamma_grid=gamma_grid,
        scale_dtype=torch.float16,
        scale_rounding="stored",
        work_dtype=torch.float64,
    )
    no_dead = torch.zeros(columns, dtype=torch.bool)
    slow = _build_owc_candidates(
        weight,
        bits=bits,
        group_size=group_size,
        gamma_grid=gamma_grid,
        scale_dtype=torch.float16,
        scale_rounding="stored",
        work_dtype=torch.float64,
        dead_columns=no_dead,
    )
    assert len(fast) == len(slow) == 4
    for left, right in zip(fast, slow):
        for field in ("a", "b", "residual"):
            assert torch.equal(left[field], right[field])
        for field in ("constant", "valid"):
            assert torch.equal(left[field], right[field])

    fallback = _fallback_groups(fast)
    indices = torch.randint(
        0, len(gamma_grid), (rows, len(fast)), dtype=torch.int64
    )
    fast_grid = _assemble_grid(
        weight, fast, indices.clone(), rows, columns, bits, torch.float64, weight.device
    )
    slow_grid = _assemble_grid(
        weight, fallback, indices.clone(), rows, columns, bits, torch.float64, weight.device
    )
    for got, want in zip(fast_grid, slow_grid):
        assert torch.equal(got, want)

    fast_init = _initial_gamma_indices(
        fast, hessian, "local", rows, torch.float64, weight.device
    )
    slow_init = _initial_gamma_indices(
        fallback, hessian, "local", rows, torch.float64, weight.device
    )
    assert torch.equal(fast_init, slow_init)
    fast_shared = _initial_gamma_indices(
        fast, hessian, "shared", rows, torch.float64, weight.device
    )
    slow_shared = _initial_gamma_indices(
        fallback, hessian, "shared", rows, torch.float64, weight.device
    )
    assert torch.equal(fast_shared, slow_shared)

    fast_ref, fast_updates, fast_improved = _refine_gamma_indices(
        fast, fast_init.clone(), hessian, rows, columns, torch.float64, weight.device
    )
    slow_ref, slow_updates, slow_improved = _refine_gamma_indices(
        fallback,
        slow_init.clone(),
        hessian,
        rows,
        columns,
        torch.float64,
        weight.device,
    )
    assert fast_updates == slow_updates
    assert fast_improved == slow_improved
    assert torch.equal(fast_ref, slow_ref)
