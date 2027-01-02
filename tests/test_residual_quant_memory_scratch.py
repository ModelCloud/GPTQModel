# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transient scratch bounds for the residual quantizers and helpers."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import macaq, mdbf
from gptqmodel.quantization.config import MDBFConfig
from gptqmodel.quantization.sinq_awq import (
    _awq_weight_mean,
    _candidate_step_error_tensor,
)
from tests.memory_measurement import measure_peak_memory


MIB = 1024 * 1024


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


class _LiveBytesProbe(TorchDispatchMode):
    """Track the peak live bytes of tensors produced by Torch ops."""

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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _peak_mib(device, fn, *inputs):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        fn()
        torch.cuda.synchronize(device)
        return (torch.cuda.max_memory_allocated(device) - base) / MIB
    probe = _LiveBytesProbe(inputs)
    with probe:
        fn()
    return probe.peak / MIB


def _bitwise_equal(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    integer = torch.int16 if actual.element_size() == 2 else torch.int32
    return torch.equal(
        actual.contiguous().view(integer),
        expected.contiguous().view(integer),
    )


def test_screen_block_exponents_tiling_matches_and_bounds_peak(device, monkeypatch):
    generator = torch.Generator(device=device).manual_seed(4820)
    weight = torch.randn(300, 256, generator=generator, device=device) * 0.02
    diagonal = torch.rand(256, generator=generator, device=device) + 0.1

    baseline = macaq.screen_block_exponents(weight, diagonal)
    monkeypatch.setattr(macaq, "_MACAQ_SCREEN_TILE_ELEMENTS", 4096, raising=False)
    tiled = macaq.screen_block_exponents(weight, diagonal)
    assert torch.equal(baseline[0], tiled[0])
    assert _bitwise_equal(baseline[1], tiled[1])
    assert _bitwise_equal(baseline[2], tiled[2])
    monkeypatch.setattr(macaq, "_MACAQ_SCREEN_TILE_ELEMENTS", 1 << 21, raising=False)

    big_weight = torch.randn(1024, 4096, generator=generator, device=device) * 0.02
    big_diagonal = torch.rand(4096, generator=generator, device=device) + 0.1
    peak = _peak_mib(
        device,
        lambda: macaq.screen_block_exponents(big_weight, big_diagonal),
        big_weight,
        big_diagonal,
    )
    assert peak < 80.0, f"screen peak {peak:.1f} MiB exceeds 80 MiB"


@pytest.mark.parametrize("fast", [True, False])
def test_flip_refine_levels_tiling_matches_and_bounds_peak(device, monkeypatch, fast):
    torch.manual_seed(71)
    weight = torch.randn(64, 128, generator=torch.Generator().manual_seed(71)).to(device)
    activations = torch.randn(
        256, 128, generator=torch.Generator().manual_seed(72)
    ).to(device)
    hessian = activations.T @ activations
    hessian.diagonal().add_(hessian.diagonal().mean())
    initial, _, scale = macaq.mxfp4_rtn_signed_index(weight, 32)

    monkeypatch.setattr(macaq, "_MACAQ_SWEEP_TILE_ELEMENTS", 1 << 21, raising=False)
    single = initial.clone()
    macaq.flip_refine_levels(
        single, scale, weight, hessian, 6, fast=fast, compile_flip=False
    )
    monkeypatch.setattr(macaq, "_MACAQ_SWEEP_TILE_ELEMENTS", 16 * 128, raising=False)
    tiled = initial.clone()
    macaq.flip_refine_levels(
        tiled, scale, weight, hessian, 6, fast=fast, compile_flip=False
    )
    assert torch.equal(single, tiled)
    monkeypatch.setattr(macaq, "_MACAQ_SWEEP_TILE_ELEMENTS", 1 << 20, raising=False)

    if fast:
        big_weight = torch.randn(1024, 4096, device=device) * 0.02
        big_activations = torch.randn(4096, 4096, device=device)
        big_hessian = big_activations.T @ big_activations
        big_hessian.diagonal().add_(big_hessian.diagonal().mean())
        big_index, _, big_scale = macaq.mxfp4_rtn_signed_index(big_weight, 32)
        peak = _peak_mib(
            device,
            lambda: macaq.flip_refine_levels(
                big_index.clone(),
                big_scale,
                big_weight,
                big_hessian,
                2,
                fast=True,
                compile_flip=False,
            ),
            big_index,
            big_scale,
            big_weight,
            big_hessian,
        )
        assert peak < 140.0, f"flip peak {peak:.1f} MiB exceeds 140 MiB"


def test_hessian_weighted_error_chunked_matches_oracle_and_bounds_peak(
    device, monkeypatch
):
    generator = torch.Generator(device=device).manual_seed(31)
    weight = torch.randn(17, 9, generator=generator, device=device, dtype=torch.float64)
    dequantized = weight + torch.randn(
        17, 9, generator=generator, device=device, dtype=torch.float64
    ) * 0.01
    hessian = torch.randn(
        9, 9, generator=generator, device=device, dtype=torch.float64
    )
    hessian = hessian @ hessian.T
    weight32 = weight.float().double()
    dequantized32 = dequantized.float().double()
    delta = dequantized32 - weight32
    expected_error = ((delta @ hessian) * delta).sum()
    expected_weight = ((weight32 @ hessian) * weight32).sum()
    expected = float(expected_error / max(abs(float(expected_weight)), 1e-12))

    monkeypatch.setattr(
        macaq, "_MACAQ_LOSS_CHUNK_BYTES", 9 * 8 * 2, raising=False
    )
    actual = macaq.Macaq.hessian_weighted_error(
        weight_original=weight,
        dequantized=dequantized,
        hessian=hessian,
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)

    big_weight = torch.randn(1024, 4096, device=device) * 0.02
    big_dequantized = torch.randn(1024, 4096, device=device) * 0.02
    big_activations = torch.randn(4096, 4096, device=device)
    big_hessian = big_activations.T @ big_activations
    peak = _peak_mib(
        device,
        lambda: macaq.Macaq.hessian_weighted_error(
            weight_original=big_weight,
            dequantized=big_dequantized,
            hessian=big_hessian,
        ),
        big_weight,
        big_dequantized,
        big_hessian,
    )
    assert peak < 200.0, f"metric peak {peak:.1f} MiB exceeds 200 MiB"


def test_mdbf_decode_and_pack_chunked_match_reference(device, monkeypatch):
    generator = torch.Generator(device=device).manual_seed(101)
    rows, rank = 23, 37
    row_envelopes = torch.randn(
        rows, 2, generator=generator, device=device, dtype=torch.float16
    )
    rank_envelopes = torch.randn(
        rank, 2, generator=generator, device=device, dtype=torch.float16
    )
    signs = torch.randint(
        0,
        256,
        ((rows * rank + 7) // 8,),
        generator=torch.Generator(device=device).manual_seed(102),
        dtype=torch.uint8,
        device=device,
    )

    expected = row_envelopes.float() @ rank_envelopes.float().T
    shifts = torch.arange(8, dtype=torch.uint8, device=device)
    negative = ((signs[:, None] >> shifts) & 1).flatten()[: rows * rank]
    expected = expected * (1.0 - 2.0 * negative.view_as(expected).float())

    monkeypatch.setattr(mdbf, "_SIGN_CHUNK_MAX_ROWS", 7, raising=False)
    actual = mdbf.decode_factor(signs, row_envelopes, rank_envelopes)
    assert _bitwise_equal(actual, expected)

    negative_mask = torch.rand(
        7, 13, generator=torch.Generator().manual_seed(103)
    ).to(device) < 0.5
    flat = negative_mask.flatten().to(torch.uint8)
    padded = torch.nn.functional.pad(flat, (0, -flat.numel() % 8))
    expected_packed = (
        (padded.reshape(-1, 8) << shifts).sum(dim=1, dtype=torch.int32).to(torch.uint8)
    )
    monkeypatch.setattr(mdbf, "_PACK_CHUNK_BITS", 64, raising=False)
    actual_packed = mdbf._pack_signs(negative_mask)
    assert torch.equal(actual_packed, expected_packed)


def test_mdbf_pack_all_sign_bytes_and_partial_tail(device, monkeypatch):
    monkeypatch.setattr(mdbf, "_PACK_CHUNK_BITS", 72)
    bits = [bool(value & (1 << bit)) for value in range(256) for bit in range(8)]
    for tail in range(8):
        mask = torch.tensor(bits + [True] * tail, device=device)
        expected = list(range(256)) + ([(1 << tail) - 1] if tail else [])
        assert mdbf._pack_signs(mask).tolist() == expected
        byte_mask = mask.byte()
        assert mdbf._pack_signs(byte_mask).tolist() == expected
        assert torch.equal(byte_mask, mask)


def test_mdbf_sign_pack_reuses_one_tile(device):
    count = 4 * mdbf._PACK_CHUNK_BITS - 3
    mask = torch.ones(count, dtype=torch.bool, device=device)
    peak = _peak_mib(device, lambda: mdbf._pack_signs(mask), mask)
    # 0.5 MiB output, one 1 MiB tile and a 0.125 MiB reduction.
    assert peak < 2.0, f"MDBF sign packing peaked at {peak:.2f} MiB"
    assert mdbf._pack_signs(mask)[-1].item() == 31


def test_mdbf_projection_keeps_one_sign_tile(device):
    # Two full 16 MiB FP32 tiles followed by a partial tile.
    amplitude = torch.ones(2049, 4096, device=device, dtype=torch.float32)
    negative = torch.zeros_like(amplitude, dtype=torch.bool)
    negative[:, ::2] = True
    peak = _peak_mib(
        device, lambda: mdbf._apply_negative_mask(amplitude, negative), amplitude, negative
    )
    assert peak < 18, f"MDBF projection sign scratch peaked at {peak:.2f} MiB"
    assert torch.equal(amplitude < 0, negative)
    assert torch.all(amplitude.abs() == 1)


def test_mdbf_projection_negative_mask_chunked_matches_reference(device, monkeypatch):
    generator = torch.Generator(device=device).manual_seed(104)
    matrix = torch.randn(37, 29, generator=generator, device=device)
    monkeypatch.setattr(
        mdbf, "_SIGN_CHUNK_BYTES", 7 * 29 * 4, raising=False
    )
    actual, _ = mdbf._project(
        matrix, 2, torch.Generator(device=device).manual_seed(105)
    )
    left, right = mdbf._truncated_svd(
        matrix.abs(), 2, torch.Generator(device=device).manual_seed(105)
    )
    expected = (left @ right.T) * (1.0 - 2.0 * (matrix < 0).float())
    assert torch.equal(actual, expected)


def test_mdbf_decode_and_pack_bounds_peak(device):
    generator = torch.Generator(device=device).manual_seed(106)
    rows = rank = 4096
    row_envelopes = torch.randn(
        rows, 2, generator=generator, device=device, dtype=torch.float16
    )
    rank_envelopes = torch.randn(
        rank, 2, generator=generator, device=device, dtype=torch.float16
    )
    signs = torch.randint(
        0,
        256,
        ((rows * rank + 7) // 8,),
        generator=torch.Generator(device=device).manual_seed(107),
        dtype=torch.uint8,
        device=device,
    )
    negative = torch.rand(
        rows,
        rows,
        generator=torch.Generator(device=device).manual_seed(108),
        device=device,
    ) < 0.5

    if device.type == "cuda":
        decode = measure_peak_memory(
            lambda: mdbf.decode_factor(signs, row_envelopes, rank_envelopes),
            baseline_matmul_shapes=[((4096, 2), (2, 4096), torch.float32)],
            device=device,
        )
        decode.assert_within(24 * MIB, label="MDBF decode")
        pack = measure_peak_memory(
            lambda: mdbf._pack_signs(negative),
            device=device,
        )
        pack.assert_within(4 * MIB, label="MDBF pack")
    else:
        decode_peak = _peak_mib(
            device,
            lambda: mdbf.decode_factor(signs, row_envelopes, rank_envelopes),
            signs,
            row_envelopes,
            rank_envelopes,
        )
        assert decode_peak < 140.0, (
            f"MDBF decode peak {decode_peak:.1f} MiB exceeds 140 MiB"
        )
        pack_peak = _peak_mib(
            device,
            lambda: mdbf._pack_signs(negative),
            negative,
        )
        assert pack_peak < 24.0, f"MDBF pack peak {pack_peak:.1f} MiB exceeds 24 MiB"


@pytest.mark.parametrize("shape", [(32, 8), (8, 32), (16, 16)])
def test_mdbf_gram_svd_matches_torch_svd(device, shape):
    generator = torch.Generator(device=device).manual_seed(109)
    matrix = torch.randn(*shape, generator=generator, device=device)
    left, values, right_t = mdbf._gram_svd(matrix)
    expected_left, expected_values, expected_right_t = torch.linalg.svd(
        matrix, full_matrices=False
    )
    reconstructed = left @ torch.diag(values) @ right_t
    torch.testing.assert_close(reconstructed, matrix, rtol=1e-5, atol=1e-5)
    # The Gram eigensolve squares the condition number, so the smallest
    # singular values lose absolute precision while the leading subspace
    # used by the truncated SVD stays accurate.
    leading = min(4, min(shape))
    torch.testing.assert_close(
        values[:leading], expected_values[:leading], rtol=1e-4, atol=1e-4
    )
    # The singular subspace spans the same columns regardless of sign choices.
    torch.testing.assert_close(
        left[:, :leading].abs() @ left[:, :leading].abs().T,
        expected_left[:, :leading].abs() @ expected_left[:, :leading].abs().T,
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.parametrize("shape", [(128, 32768), (32768, 128)])
def test_mdbf_gram_svd_scales_one_rectangular_factor(device, shape):
    generator = torch.Generator(device=device).manual_seed(109)
    matrix = torch.randn(*shape, generator=generator, device=device)
    left, values, right_t = mdbf._gram_svd(matrix)
    inverse = values.reciprocal().unsqueeze(0)
    if shape[0] < shape[1]:
        _bitwise_equal(right_t.T, (matrix.T @ left) * inverse)
    else:
        _bitwise_equal(left, (matrix @ right_t.T) * inverse)
    del left, values, right_t, inverse

    # One factor occupies 16 MiB. Allow solver workspace but no second factor.
    peak = _peak_mib(device, lambda: mdbf._gram_svd(matrix), matrix)
    assert peak < 30, f"MDBF Gram SVD peaked at {peak:.2f} MiB"


def test_mdbf_orthonormal_basis_handles_full_and_rank_deficient(device):
    generator = torch.Generator(device=device).manual_seed(110)
    full = torch.randn(48, 12, generator=generator, device=device)
    basis = mdbf._orthonormal_basis(full)
    torch.testing.assert_close(
        basis.T @ basis,
        torch.eye(12, device=device),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        basis @ (basis.T @ full), full, rtol=1e-5, atol=1e-5
    )

    duplicated = full[:, :6].repeat(1, 2)
    fallback = mdbf._orthonormal_basis(duplicated)
    torch.testing.assert_close(
        fallback.T @ fallback,
        torch.eye(12, device=device),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        fallback @ (fallback.T @ duplicated),
        duplicated,
        rtol=1e-5,
        atol=1e-5,
    )


def test_mdbf_last_path_reuses_only_private_residual(device, monkeypatch):
    weight = torch.randn(64, 128, device=device)
    original = weight.clone()
    config = MDBFConfig(target_bits=1.5, envelope_rank=2, paths=2, admm_steps=1)
    actual = mdbf.encode_mdbf(weight, 16, config)
    assert torch.equal(weight, original)

    fit_path = mdbf._fit_path

    def preserve_residual(*args, consume):
        return fit_path(*args, consume=False)

    monkeypatch.setattr(mdbf, "_fit_path", preserve_residual)
    expected = mdbf.encode_mdbf(original, 16, config)
    for name in expected:
        assert torch.equal(actual[name], expected[name])


def test_mdbf_admm_iterations_release_previous_projection(device):
    generator = torch.Generator(device=device).manual_seed(51)
    matrix = torch.randn(8192, 256, generator=generator, device=device)
    fixed = torch.randn(256, 256, generator=generator, device=device)
    current = torch.randn(matrix.shape, generator=generator, device=device)

    def peak(iterations):
        config = MDBFConfig(envelope_rank=2, admm_inner_iters=iterations)
        rng = torch.Generator(device=device).manual_seed(52)
        return _peak_mib(
            device,
            lambda: mdbf._admm_update(matrix, fixed, current, config, rng),
            matrix, fixed, current,
        )

    # The last solve releases the 8 MiB cross product and 256 KiB factor.
    # Earlier solves retain them for reuse. Neither peak should include
    # a stale 8 MiB projection or its 2 MiB mask.
    # The final projection no longer overlaps the relaxed and dual planes.
    # Its peak now comes from the solve itself.
    limit = 47 if device.type == "cuda" else 40
    single = peak(1)
    repeated = peak(3)
    assert single < 38, f"MDBF final solve peaked at {single:.2f} MiB"
    assert repeated < limit + 8.25, f"MDBF repeated solves peaked at {repeated:.2f} MiB"


def test_mdbf_encode_bounded_peak_and_deterministic(device):
    generator = torch.Generator(device=device).manual_seed(9)
    weight = torch.randn(64, 128, generator=generator, device=device)
    rank = mdbf.mdbf_rank(64, 128, 1.5, 2, 1)
    config = MDBFConfig(target_bits=1.5, envelope_rank=2, paths=1, admm_steps=1)

    first = mdbf.encode_mdbf(weight, rank, config)
    second = mdbf.encode_mdbf(weight, rank, config)
    for name in first:
        assert torch.equal(first[name], second[name])

    reconstructed = 0
    for path in range(first["mdbf_u_row"].shape[0]):
        left = mdbf.decode_factor(
            first["mdbf_u_signs"][path],
            first["mdbf_u_row"][path],
            first["mdbf_u_rank"][path],
        )
        right = mdbf.decode_factor(
            first["mdbf_v_signs"][path],
            first["mdbf_v_row"][path],
            first["mdbf_v_rank"][path],
        )
        reconstructed = reconstructed + left @ right.T
    assert torch.isfinite(reconstructed).all()
    assert torch.linalg.vector_norm(reconstructed - weight.cpu()) < torch.linalg.vector_norm(weight.cpu())

    big_weight = torch.randn(1024, 2048, device=device) * 0.02
    big_rank = mdbf.mdbf_rank(1024, 2048, 1.5, 2, 1)
    big_config = MDBFConfig(
        target_bits=1.5, envelope_rank=2, paths=1, admm_steps=1
    )
    if device.type == "cuda":
        encode = measure_peak_memory(
            lambda: mdbf.encode_mdbf(big_weight, big_rank, big_config),
            baseline_matmul_shapes=[((1024, 2048), (2048, 979), torch.float32)],
            device=device,
        )
        encode.assert_within(88 * MIB, label="MDBF encode")
    else:
        peak = _peak_mib(
            device,
            lambda: mdbf.encode_mdbf(big_weight, big_rank, big_config),
            big_weight,
        )
        assert peak < 86.0, f"MDBF encode peak {peak:.1f} MiB exceeds 86 MiB"


def test_sinq_awq_candidate_proxy_tiling_and_bounds_peak(device, monkeypatch):
    generator = torch.Generator(device=device).manual_seed(188)
    weight = torch.randn(37, 128, generator=generator, device=device)
    x_mean = torch.rand(128, generator=generator, device=device) + 0.1
    scale = torch.rand(128, generator=generator, device=device) + 0.5

    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq._CANDIDATE_STEP_TILE_ELEMENTS",
        1 << 30,
        raising=False,
    )
    reference = _candidate_step_error_tensor(weight, x_mean, scale, 64, 15)
    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq._CANDIDATE_STEP_TILE_ELEMENTS",
        1024,
        raising=False,
    )
    tiled = _candidate_step_error_tensor(weight, x_mean, scale, 64, 15)
    assert torch.equal(tiled, reference)

    big_weight = torch.randn(2048, 4096, generator=generator, device=device) * 0.02
    big_x = torch.rand(4096, generator=generator, device=device) + 0.1
    big_scale = torch.rand(4096, generator=generator, device=scale.device) + 0.5
    peak = _peak_mib(
        device,
        lambda: _candidate_step_error_tensor(big_weight, big_x, big_scale, 128, 15),
        big_weight,
        big_x,
        big_scale,
    )
    assert peak < 12.0, f"A-SINQ proxy peak {peak:.1f} MiB exceeds 12 MiB"


def test_sinq_awq_weight_mean_tiling_and_bounds_peak(device, monkeypatch):
    generator = torch.Generator(device=device).manual_seed(189)
    weight = torch.randn(300, 512, generator=generator, device=device)

    def reference(source, group_size):
        columns = source.shape[1]
        effective = columns if group_size <= 0 else min(group_size, columns)
        tail = columns % effective
        if tail:
            prefix, suffix = source.split((columns - tail, tail), dim=1)
            chunks = [(prefix, effective), (suffix, suffix.shape[1])]
        else:
            chunks = [(source, effective)]
        means = []
        for chunk, size in chunks:
            blocks = chunk.float().abs().view(chunk.shape[0], -1, size)
            normalized = blocks / (blocks.amax(dim=2, keepdim=True) + 1e-6)
            means.append(normalized.reshape(chunk.shape).mean(dim=0))
        return torch.cat(means) if len(means) > 1 else means[0]

    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq._WEIGHT_MEAN_TILE_ELEMENTS",
        1 << 30,
        raising=False,
    )
    full = _awq_weight_mean(weight, 96)
    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq._WEIGHT_MEAN_TILE_ELEMENTS",
        2048,
        raising=False,
    )
    tiled = _awq_weight_mean(weight, 96)
    expected = reference(weight, 96)
    torch.testing.assert_close(full, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(tiled, expected, rtol=1e-5, atol=1e-6)

    big_weight = torch.randn(2048, 4096, generator=generator, device=device) * 0.02

    peak = _peak_mib(
        device,
        lambda: _awq_weight_mean(big_weight, 128),
        big_weight,
    )
    assert peak < 12.0, f"A-SINQ weight-mean peak {peak:.1f} MiB exceeds 12 MiB"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sinq_awq_weight_mean_tiles_half_precision(device, monkeypatch, dtype):
    generator = torch.Generator(device=device).manual_seed(190)
    weight = (
        torch.randn(300, 512, generator=generator, device=device) * 0.02
    ).to(dtype)

    def reference(source, group_size):
        blocks = source.float().abs().view(source.shape[0], -1, group_size)
        normalized = blocks / (blocks.amax(dim=2, keepdim=True) + 1e-6)
        return normalized.reshape(source.shape).mean(dim=0).to(dtype).float()

    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq._WEIGHT_MEAN_TILE_ELEMENTS",
        1 << 30,
        raising=False,
    )
    full = _awq_weight_mean(weight, 128)
    monkeypatch.setattr(
        "gptqmodel.quantization.sinq_awq._WEIGHT_MEAN_TILE_ELEMENTS",
        2048,
        raising=False,
    )
    tiled = _awq_weight_mean(weight, 128)
    expected = reference(weight, 128)
    torch.testing.assert_close(full, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(tiled, expected, rtol=1e-5, atol=1e-6)

    big_weight = (
        torch.randn(2048, 4096, generator=generator, device=device) * 0.02
    ).to(dtype)
    peak = _peak_mib(
        device,
        lambda: _awq_weight_mean(big_weight, 128),
        big_weight,
    )
    limit = 12.0 if device.type == "cpu" else 28.0
    assert peak < limit, (
        f"A-SINQ {dtype} weight-mean peak {peak:.1f} MiB exceeds {limit} MiB"
    )


@pytest.mark.parametrize("steps", [0, 1])
def test_mdbf_final_score_releases_dense_factors(device, monkeypatch, steps):
    project = mdbf._project
    decode = mdbf.decode_factor
    factors = []
    live = []

    def track_projection(*args):
        projected, parts = project(*args)
        factors.append(weakref.ref(projected))
        return projected, parts

    def track_score(*args):
        live.append(sum(ref() is not None for ref in factors))
        return decode(*args)

    monkeypatch.setattr(mdbf, "_project", track_projection)
    monkeypatch.setattr(mdbf, "decode_factor", track_score)
    config = MDBFConfig(target_bits=1.5, envelope_rank=2, paths=1, admm_steps=steps)
    mdbf.encode_mdbf(torch.randn(64, 128, device=device), 16, config)
    assert live == [2, 2] * steps + [0, 0]


def test_mdbf_truncated_svd_releases_basis_before_scaling(device):
    generator = torch.Generator(device=device).manual_seed(107)
    matrix = torch.randn(8192, 4096, generator=generator, device=device)

    def solve():
        return mdbf._truncated_svd(matrix, 512, generator)

    solve()  # Warm up solver and BLAS workspaces.
    peak = _peak_mib(device, solve, matrix)
    # The basis and unscaled left factor each take 16.25 MiB. Allow workspace,
    # but exclude overlap of both with the 24 MiB scaled results.
    assert peak < 55, f"MDBF truncated SVD peaked at {peak:.2f} MiB"


def test_mdbf_truncated_svd_releases_unscaled_left_factor(device):
    generator = torch.Generator(device=device).manual_seed(109)
    matrix = torch.randn(2048, 2048, generator=generator, device=device)
    # Track tensor storage independently of backend-specific solver workspaces.
    with _LiveBytesProbe((matrix,)) as probe:
        left, right = mdbf._truncated_svd(matrix, 128, generator)
    assert left.shape == right.shape == (2048, 128)
    # Each scaled output is 1 MiB and each unscaled factor is slightly larger.
    assert probe.peak < 4 * MIB


@pytest.mark.parametrize("singular", [False, True])
def test_mdbf_basis_releases_gram_before_solve_or_qr(device, singular):
    generator = torch.Generator(device=device).manual_seed(111)
    matrix = torch.randn(2048, 512, generator=generator, device=device)
    if singular:
        matrix[:, -1].zero_()
    # Count tensor storage independently of backend solver workspaces.
    with _LiveBytesProbe((matrix,)) as probe:
        basis = mdbf._orthonormal_basis(matrix)
    assert basis.shape == matrix.shape
    # The 4 MiB output can overlap one 1 MiB triangular factor, but not the Gram.
    assert probe.peak < 6 * MIB
