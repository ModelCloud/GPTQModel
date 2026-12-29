# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Quantization-time transient scratch bounds for CDQuant and ReCast."""

import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import cdquant as cdquant_mod
from gptqmodel.quantization import recast
from gptqmodel.quantization import recast_codec as codec
from gptqmodel.quantization.cdquant import (
    CDQuant,
    cdquant_gradient,
    solve_cdquant_weight,
)
from gptqmodel.quantization.config import CDQuantConfig


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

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
        self.peak = max(
            self.peak, sum(size for _, size in self._refs.values())
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _assert_bitwise_equal(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _effective_group_size(columns, group_size):
    if group_size is None or group_size <= 0:
        return columns
    return int(group_size)


def _legacy_initialize_recast_grid(
    weight, h, *, bits, group_size, mode, work_dtype, clip_ratios=None
):
    """Pre-optimization out-of-place grid search used as a bitwise reference."""

    rows, columns = weight.shape
    work = work_dtype
    device = weight.device
    work_weight = weight.to(device=device, dtype=work)
    work_h = h.to(device=device, dtype=work)
    step = _effective_group_size(columns, group_size)
    groups = (columns + step - 1) // step
    if mode == "signed":
        max_code = (1 << bits) - 1
        z0 = 1 << (bits - 1)
        zero_candidates = [float(z0), float(z0 - 1)]
        fallback_zero = float(z0)
    elif mode == "ternary":
        max_code = 2
        zero_candidates = [1.0]
        fallback_zero = 1.0
    else:
        max_code = (1 << bits) - 1
        zero_candidates = [index / 2.0 for index in range(2 * max_code + 1)]
        fallback_zero = 0.0
    ratios = (
        tuple(clip_ratios)
        if clip_ratios is not None
        else tuple(0.35 + index * 0.05 for index in range(14))
    )
    scales_out = torch.ones((rows, groups), dtype=work, device=device)
    zeros_out = torch.full((rows, groups), fallback_zero, dtype=work, device=device)
    codes_out = torch.zeros((rows, columns), dtype=torch.int64, device=device)
    min_scale = 2.0 ** -24
    max_scale = torch.finfo(torch.float16).max
    for group in range(groups):
        start = group * step
        stop = min(start + step, columns)
        group_weight = work_weight[:, start:stop]
        group_h = work_h[start:stop]
        width = stop - start
        all_zero = group_weight.abs().amax(dim=1) == 0
        low = (-group_weight.amin(dim=1)).clamp_min(0)
        high = group_weight.amax(dim=1).clamp_min(0)
        best_error = torch.full((rows,), float("inf"), dtype=work, device=device)
        best_scale = torch.ones((rows,), dtype=work, device=device)
        best_zero = torch.full((rows,), fallback_zero, dtype=work, device=device)
        best_codes = torch.full(
            (rows, width), int(fallback_zero), dtype=torch.int64, device=device
        )
        for zero in zero_candidates:
            terms = []
            if zero > 0.0:
                terms.append(low / zero)
            if max_code - zero > 0.0:
                terms.append(high / (max_code - zero))
            if not terms:
                continue
            bound = terms[0] if len(terms) == 1 else torch.maximum(terms[0], terms[1])
            for ratio in ratios:
                scale = float(ratio) * bound
                valid = torch.isfinite(scale) & (scale > 0) & (~all_zero)
                scale = scale.clamp(min=min_scale, max=max_scale)
                safe_scale = torch.where(valid, scale, torch.ones_like(scale))
                quotient = group_weight / safe_scale.unsqueeze(1) + zero
                candidate_codes = torch.round(quotient).clamp(0, max_code).to(
                    torch.int64
                )
                decoded = safe_scale.unsqueeze(1) * (
                    candidate_codes.to(work) - zero
                )
                error = (
                    (group_weight - decoded).square() * group_h.unsqueeze(0)
                ).sum(dim=1)
                error = torch.where(
                    valid, error, torch.full_like(error, float("inf"))
                )
                update = valid & (error < best_error)
                if bool(update.any()):
                    best_error = torch.where(update, error, best_error)
                    best_scale = torch.where(update, scale, best_scale)
                    best_zero = torch.where(
                        update, torch.full_like(scale, zero), best_zero
                    )
                    best_codes = torch.where(
                        update.unsqueeze(1), candidate_codes, best_codes
                    )
        if bool(all_zero.any()):
            fallback_code = int(fallback_zero)
            best_scale = torch.where(all_zero, torch.ones_like(best_scale), best_scale)
            best_zero = torch.where(
                all_zero, torch.full_like(best_zero, fallback_zero), best_zero
            )
            best_codes = torch.where(
                all_zero.unsqueeze(1),
                torch.full_like(best_codes, fallback_code),
                best_codes,
            )
        scales_out[:, group] = best_scale
        zeros_out[:, group] = best_zero
        codes_out[:, start:stop] = best_codes
    return scales_out, zeros_out, codes_out


@pytest.mark.parametrize("work_dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize(
    "mode,bits,group_size",
    (
        ("signed", 2, 3),
        ("signed", 4, -1),
        ("asymmetric", 4, 7),
        ("asymmetric", 2, 4),
        ("ternary", 2, -1),
    ),
)
def test_recast_grid_init_matches_legacy_reference(
    work_dtype, mode, bits, group_size
):
    torch.manual_seed(17)
    rows, columns = 5, 9
    weight = torch.randn(rows, columns, dtype=torch.float64) * 1.3
    weight[1] = 0.0
    weight[3] = 0.5
    h = torch.rand(columns, dtype=torch.float64) + 0.05
    actual = recast.initialize_recast_grid(
        weight,
        h,
        bits=bits,
        group_size=group_size,
        mode=mode,
        work_dtype=work_dtype,
    )
    expected = _legacy_initialize_recast_grid(
        weight,
        h,
        bits=bits,
        group_size=group_size,
        mode=mode,
        work_dtype=work_dtype,
    )
    _assert_bitwise_equal(actual.scales, expected[0])
    _assert_bitwise_equal(actual.zeros, expected[1])
    assert torch.equal(actual.codes, expected[2])


def test_recast_grid_init_keeps_autograd_selection():
    torch.manual_seed(18)
    weight = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    h = torch.rand(6, dtype=torch.float64, requires_grad=True)
    actual = recast.initialize_recast_grid(
        weight, h, bits=2, group_size=3, mode="signed", clip_ratios=(0.5, 1.0)
    )
    assert actual.scales.requires_grad
    actual.scales.sum().backward()
    assert weight.grad is not None
    expected = _legacy_initialize_recast_grid(
        weight.detach(),
        h.detach(),
        bits=2,
        group_size=3,
        mode="signed",
        work_dtype=torch.float64,
        clip_ratios=(0.5, 1.0),
    )
    _assert_bitwise_equal(actual.scales.detach(), expected[0])
    _assert_bitwise_equal(actual.zeros.detach(), expected[1])
    assert torch.equal(actual.codes, expected[2])


def test_recast_grid_init_bounds_candidate_staging():
    torch.manual_seed(101)
    rows, columns = 128, 1024
    weight = torch.randn(rows, columns) * 0.5
    h = torch.rand(columns) + 0.25
    probe = _LiveBytesProbe(ignore=(weight, h))
    with probe:
        actual = recast.initialize_recast_grid(
            weight,
            h,
            bits=4,
            group_size=-1,
            mode="asymmetric",
            work_dtype=torch.float32,
        )
    expected = _legacy_initialize_recast_grid(
        weight,
        h,
        bits=4,
        group_size=-1,
        mode="asymmetric",
        work_dtype=torch.float32,
    )
    _assert_bitwise_equal(actual.scales, expected[0])
    _assert_bitwise_equal(actual.zeros, expected[1])
    assert torch.equal(actual.codes, expected[2])
    # The pre-fix candidate staging held 5.8 MB on this shape.
    assert probe.peak < 4_800_000, (
        f"ReCast grid init held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )


def _mode_bounds(mode, bits):
    if mode == "ternary":
        return 2, 1
    max_code = (1 << bits) - 1
    fixed_zero = 1 << (bits - 1) if mode == "signed" else 0
    return max_code, fixed_zero


def _oracle_fixed_grid_gptq(weight, hessian, scales, zeros, bits, group_size, mode, damping):
    rows, columns = weight.shape
    work = torch.float64
    w = weight.to(work).clone()
    h = hessian.to(work)
    diag = torch.diagonal(h)
    mean_diag = diag.mean()
    max_code, fixed_zero = _mode_bounds(mode, bits)
    if float(mean_diag) <= 0:
        return codec.encode_recast_codes(
            weight, scales, zeros, group_size=group_size, bits=bits, mode=mode
        )
    hd = h + damping * mean_diag * torch.eye(columns, dtype=work, device=h.device)
    hinv = torch.linalg.inv(hd)
    r = torch.linalg.cholesky(hinv, upper=True)
    step = columns if group_size is None or group_size <= 0 else int(group_size)
    out = torch.zeros((rows, columns), dtype=torch.int64, device=weight.device)
    scales_w = scales.to(work)
    zeros_w = None if zeros is None else zeros.to(work)
    for i in range(columns):
        group = i // step
        s = scales_w[:, group]
        z = torch.full_like(s, float(fixed_zero)) if zeros_w is None else zeros_w[:, group]
        v = w[:, i] / s + z
        qcode = torch.clamp(torch.round(v), 0, max_code).to(torch.int64)
        out[:, i] = qcode
        q = s * (qcode.to(work) - z)
        delta = (w[:, i] - q) / r[i, i]
        w[:, i:] = w[:, i:] - delta[:, None] * r[i, i:][None, :]
    return out


@pytest.mark.parametrize(
    "mode,bits,group_size,columns",
    (
        ("signed", 2, 3, 7),
        ("asymmetric", 3, 4, 10),
        ("ternary", 2, -1, 5),
    ),
)
def test_recast_finalize_gptq_matches_oracle(mode, bits, group_size, columns):
    torch.manual_seed(23)
    rows = 4
    weight = torch.randn(rows, columns, dtype=torch.float64) * 0.7
    x = torch.randn(16, columns, dtype=torch.float64)
    hessian = x.T @ x
    step = columns if group_size <= 0 else group_size
    groups = math.ceil(columns / step)
    max_code, z0 = _mode_bounds(mode, bits)
    scales = torch.rand(rows, groups, dtype=torch.float64) * 0.2 + 0.05
    if mode == "signed":
        zeros = torch.randint(0, 2, (rows, groups)).double() + (z0 - 1)
    elif mode == "asymmetric":
        zeros = torch.randint(0, max_code + 1, (rows, groups)).double()
    else:
        zeros = torch.ones(rows, groups, dtype=torch.float64)
    result = recast.finalize_recast_quantization(
        weight,
        scales,
        zeros,
        bits=bits,
        group_size=group_size,
        mode=mode,
        quantizer="gptq",
        hessian=hessian,
        damping=0.01,
        work_dtype=torch.float64,
    )
    scales_fp16 = scales.to(torch.float16)
    scales_eff = scales_fp16.to(torch.float64)
    if mode == "ternary":
        zeros_fp16 = None
        zeros_eff = None
    else:
        zeros_fp16 = zeros.to(torch.float16)
        zeros_eff = zeros_fp16.to(torch.float64)
    codes = _oracle_fixed_grid_gptq(
        weight,
        hessian,
        scales_eff,
        zeros_eff if mode != "ternary" else None,
        bits,
        group_size,
        mode,
        0.01,
    )
    if mode == "signed":
        padded = math.ceil(columns / step) * step
        if padded != columns:
            padding = torch.zeros(
                (rows, padded - columns), dtype=codes.dtype, device=codes.device
            )
            mirror_codes = torch.cat((codes, padding), dim=1)
        else:
            mirror_codes = codes
        stored_codes, stored_scales = codec.canonical_to_signed_storage(
            mirror_codes, scales_fp16, zeros_fp16, bits=bits
        )
        stored_codes = stored_codes[:, :columns]
        stored_scales = stored_scales.to(torch.float16)
        expected_packed = codec.pack_recast_codes(
            stored_codes.to(torch.int64), bits=bits, mode="signed"
        )
        expected_zeros = None
    else:
        expected_packed = codec.pack_recast_codes(
            codes.to(torch.int64), bits=bits, mode=mode
        )
        stored_scales = scales_fp16
        expected_zeros = zeros_fp16 if mode == "asymmetric" else None
    expected_weight = codec.decode_recast_weight(
        expected_packed,
        stored_scales,
        expected_zeros,
        in_features=columns,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=torch.float32,
        out_features=rows,
    )
    assert torch.equal(result.codes, expected_packed)
    _assert_bitwise_equal(result.scales, stored_scales)
    if expected_zeros is None:
        assert result.zeros is None
    else:
        _assert_bitwise_equal(result.zeros, expected_zeros)
    _assert_bitwise_equal(result.quantized_weight, expected_weight)


def test_recast_finalize_gptq_bounds_work_matrices():
    torch.manual_seed(202)
    rows, columns = 256, 257
    weight = torch.randn(rows, columns, dtype=torch.float32) * 0.5
    x = torch.randn(256, columns, dtype=torch.float64)
    hessian = (x.T @ x) / 256
    groups = math.ceil(columns / 128)
    scales = torch.rand(rows, groups, dtype=torch.float32) * 0.2 + 0.05
    zeros = torch.randint(0, 2, (rows, groups)).float() + 1.0
    probe = _LiveBytesProbe(ignore=(weight, scales, zeros, hessian))
    with probe:
        result = recast.finalize_recast_quantization(
            weight,
            scales,
            zeros,
            bits=2,
            group_size=128,
            mode="signed",
            quantizer="gptq",
            hessian=hessian,
            damping=0.01,
            work_dtype=torch.float32,
        )
    assert result.codes.shape[0] == rows
    assert torch.isfinite(result.quantized_weight).all()
    # The pre-fix finalize path held 3.7 MB on this shape.
    assert probe.peak < 3_100_000, (
        f"ReCast GPTQ finalize held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )


def _reference_cdquant_gradient(
    weight, hessian, codes, scales, offsets, *, group_size, damping, damping_space
):
    dtype = (
        torch.float64
        if torch.float64 in (weight.dtype, hessian.dtype)
        else torch.float32
    )
    w = weight.to(dtype)
    h = hessian.to(dtype)
    s = scales.to(dtype)
    o = offsets.to(dtype)
    q = codes.to(dtype)
    rows, columns = w.shape
    step = columns if group_size <= 0 else min(group_size, columns)
    group_of_col = torch.arange(columns, device=w.device, dtype=torch.int64) // step
    a = s[:, group_of_col]
    b = o[:, group_of_col]
    e = a * q + b - w
    diag = torch.diagonal(h)
    lam = float(damping) * float(diag.mean().item()) if damping else 0.0
    if damping_space == "weight":
        mat = h + lam * torch.eye(columns, dtype=dtype, device=h.device)
        ae = e @ mat
        loss = (e * ae).sum()
        gradient = 2.0 * a * ae
        curvature = a.square() * (diag + lam)
    else:
        he = e @ h
        loss = (e * he).sum() + lam * q.square().sum()
        gradient = 2.0 * a * he + 2.0 * lam * q
        curvature = a.square() * diag + lam
    return loss, gradient, curvature


@pytest.mark.parametrize("work_dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("damping_space", ("weight", "code"))
@pytest.mark.parametrize("damping", (0.0, 0.01))
def test_cdquant_gradient_damped_matrix_parity(work_dtype, damping_space, damping):
    torch.manual_seed(31)
    rows, columns = 4, 11
    weight = torch.randn(4, columns, dtype=work_dtype)
    raw = torch.randn(columns, columns, dtype=work_dtype)
    hessian = raw @ raw.T
    codes = torch.randint(0, 4, (rows, columns), dtype=torch.int64)
    scales = torch.rand(rows, 3, dtype=work_dtype) + 0.2
    offsets = torch.randn(rows, 3, dtype=work_dtype)
    actual = cdquant_gradient(
        weight,
        hessian,
        codes,
        scales,
        offsets,
        group_size=4,
        damping=damping,
        damping_space=damping_space,
    )
    expected = _reference_cdquant_gradient(
        weight,
        hessian,
        codes,
        scales,
        offsets,
        group_size=4,
        damping=damping,
        damping_space=damping_space,
    )
    for got, want in zip(actual, expected):
        _assert_bitwise_equal(got, want)


def test_cdquant_gradient_bounds_damping_matrix():
    torch.manual_seed(32)
    rows, columns = 4, 2048
    weight = torch.randn(4, columns, dtype=torch.float32)
    raw = torch.randn(columns, columns, dtype=torch.float32)
    hessian = (raw @ raw.T) / columns
    codes = torch.randint(0, 4, (rows, columns), dtype=torch.int64)
    scales = torch.rand(rows, 1, dtype=torch.float32) + 0.2
    offsets = torch.randn(rows, 1, dtype=torch.float32)
    probe = _LiveBytesProbe(ignore=(weight, hessian, codes, scales, offsets))
    with probe:
        cdquant_gradient(
            weight,
            hessian,
            codes,
            scales,
            offsets,
            group_size=-1,
            damping=0.01,
            damping_space="weight",
        )
    # The pre-fix `hessian + lam * torch.eye` path held 33.7 MB on this shape.
    assert probe.peak < 31_000_000, (
        f"CDQuant gradient held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )


def _independent_decode_cdquant(result, group_size, *, work_dtype=torch.float32):
    rows = result.out_features
    columns = result.in_features
    bits = result.bits
    packed = result.codes
    codes_per_byte = 8 // bits
    col_index = torch.arange(columns)
    byte_index = col_index // codes_per_byte
    shift = (col_index % codes_per_byte) * bits
    codes = (
        packed[:, byte_index].to(torch.int64) >> shift
    ) & ((1 << bits) - 1)
    effective = columns if group_size <= 0 else min(group_size, columns)
    group_of_col = col_index // effective
    scales = result.scales.to(work_dtype)[:, group_of_col]
    offsets = result.offsets.to(work_dtype)[:, group_of_col]
    decoded = scales * codes.to(work_dtype) + offsets
    assert decoded.shape == (rows, columns)
    return decoded.to(result.quantized_weight.dtype)


def test_cdquant_solve_golden_parity():
    weight = torch.tensor(
        [
            [0.1, -0.2, 0.3, 0.4, -0.5, 0.6],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.7, -0.8, 0.9, -1.0, 1.1, -1.2],
        ],
        dtype=torch.float64,
    )
    hessian = torch.tensor(
        [
            [2.0, 0.1, -0.2, 0.3, 0.0, 0.1],
            [0.1, 1.5, 0.2, -0.1, 0.3, 0.0],
            [-0.2, 0.2, 1.8, 0.1, -0.3, 0.2],
            [0.3, -0.1, 0.1, 1.2, 0.2, -0.1],
            [0.0, 0.3, -0.3, 0.2, 1.6, 0.1],
            [0.1, 0.0, 0.2, -0.1, 0.1, 1.4],
        ],
        dtype=torch.float64,
    )
    result = solve_cdquant_weight(
        weight,
        hessian,
        bits=2,
        group_size=3,
        damping=0.01,
        owc_cd=False,
        cd_steps=2,
        bcd_steps=2,
        block_size=2,
        seed=3,
        scale_dtype=torch.float16,
        work_dtype=torch.float64,
        scale_rounding="stored",
    )
    # Packed payload captured from base 9b473d5e6; bitwise unchanged after the fix.
    assert result.codes.tolist() == [[242, 12], [0, 0], [51, 3]]
    assert result.scales.view(torch.uint16).tolist() == [
        [12575, 13670],
        [15360, 15360],
        [14403, 14882],
    ]
    assert result.offsets.view(torch.uint16).tolist() == [
        [45670, 47104],
        [0, 0],
        [47718, 48333],
    ]
    assert torch.equal(
        _independent_decode_cdquant(
            result, group_size=3, work_dtype=torch.float64
        ),
        result.quantized_weight,
    )
    assert result.stats["projection_final"] == pytest.approx(
        0.11310167968273166, abs=1e-12
    )


def test_cdquant_solve_bounds_candidate_staging():
    torch.manual_seed(303)
    rows, columns = 64, 512
    weight = torch.randn(rows, columns, dtype=torch.float64) * 0.5
    x = torch.randn(64, columns, dtype=torch.float64)
    hessian = x.T @ x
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
            scale_dtype=torch.float16,
            work_dtype=torch.float32,
        )
    assert result.quantized_weight.shape == (rows, columns)
    assert torch.equal(
        _independent_decode_cdquant(result, group_size=-1),
        result.quantized_weight,
    )
    # The pre-fix candidate staging held 22.5 MB on this shape.
    assert probe.peak < 19_000_000, (
        f"CDQuant solve held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )


def test_cdquant_solve_chunking_is_bitwise_exact(monkeypatch):
    torch.manual_seed(41)
    rows, columns = 10, 16
    weight = torch.randn(rows, columns, dtype=torch.float64) * 0.5
    x = torch.randn(24, columns, dtype=torch.float64)
    hessian = x.T @ x
    kwargs = {
        "bits": 2,
        "group_size": 4,
        "damping": 0.01,
        "gamma_grid": (0.5, 1.0),
        "owc_cd": True,
        "cd_steps": 2,
        "bcd_steps": 2,
        "block_size": 2,
        "seed": 5,
        "scale_dtype": torch.float16,
        "work_dtype": torch.float64,
    }
    single = solve_cdquant_weight(weight, hessian, **kwargs)
    original = cdquant_mod._solve_cdquant_rows
    calls = []

    def counting(*args, **kw):
        calls.append(1)
        return original(*args, **kw)

    monkeypatch.setattr(cdquant_mod, "_solve_cdquant_rows", counting)
    monkeypatch.setattr(cdquant_mod, "_DECODE_CHUNK_ELEMENT_BUDGET", 64)
    monkeypatch.setattr(cdquant_mod, "_PROJECTION_CHUNK_ELEMENT_BUDGET", 32)
    chunked = solve_cdquant_weight(weight, hessian, **kwargs)
    assert len(calls) > 1
    assert torch.equal(chunked.codes, single.codes)
    assert torch.equal(chunked.scales, single.scales)
    assert torch.equal(chunked.offsets, single.offsets)
    assert torch.equal(chunked.quantized_weight, single.quantized_weight)
    for key in (
        "loss_initial",
        "loss_after_owc_cd",
        "loss_after_cd",
        "loss_final",
        "projection_initial",
        "projection_after_owc_cd",
        "projection_final",
    ):
        assert chunked.stats[key] == pytest.approx(single.stats[key], abs=1e-9)
    for key in ("owc_cd_updates", "cd_updates", "bcd_updates"):
        assert chunked.stats[key] == single.stats[key]


def test_cdquant_quantize_weight_energy_bounds_and_parity(monkeypatch):
    torch.manual_seed(404)
    rows, columns = 2048, 512
    weight = torch.randn(rows, columns, dtype=torch.float32) * 0.5
    x = torch.randn(128, columns, dtype=torch.float64)
    hessian = x.T @ x
    layer = torch.nn.Linear(columns, rows, bias=False)
    layer.weight.data = weight.clone()
    cfg = CDQuantConfig(
        bits=2, group_size=128, owc_cd=False, cd_steps=0, bcd_steps=0
    )
    task = CDQuant(layer, cfg)
    task.nsamples = 128
    task.fallback = None
    monkeypatch.setattr(cdquant_mod, "CDQUANT_GAMMA_GRID", (0.5, 1.0))
    probe = _LiveBytesProbe(ignore=(weight, hessian))
    with probe:
        result, relative = task.quantize_weight(weight, hessian)
    assert torch.equal(
        result.quantized_weight,
        _independent_decode_cdquant(result, group_size=128),
    )
    w64 = weight.to(torch.float64)
    error = result.quantized_weight.to(torch.float64) - w64
    projection = (error * (error @ hessian)).sum().item()
    energy = (w64 * (w64 @ hessian)).sum().item()
    assert relative == pytest.approx(projection / energy, rel=1e-9, abs=0.0)
    # The pre-fix full FP64 energy plane peaked at 63.2 MB on this shape.
    assert probe.peak < 52_000_000, (
        f"CDQuant energy held {probe.peak / (1 << 20):.2f} MiB of live scratch"
    )
