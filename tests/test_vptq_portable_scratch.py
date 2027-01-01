# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ portable packing and decoding scratch bounds.

The portable path must not keep a second full-size index, codebook, or FP32
weight temporary alive while it builds the result.  These tests measure the
live storage of tensors allocated by the operation and pin the bound so a full
copy cannot silently return.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.quantization.vptq import VPTQQuantResult
from gptqmodel.utils.vptq import (
    pack_vptq_indices,
    unpack_vptq_indices,
)
from tests.test_torch_weight_storage import state_tensors


class LiveBytes(TorchDispatchMode):
    """Peak live storage bytes for tensors allocated inside the block."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        self.peak = 0

    def _clean(self):
        for ptr, (ref, _) in list(self._refs.items()):
            if ref() is None:
                del self._refs[ptr]

    def _live(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._clean()

        def walk(value):
            if isinstance(value, torch.Tensor):
                yield value
            elif isinstance(value, (tuple, list)):
                for item in value:
                    yield from walk(item)

        for tensor in walk(result):
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._ignore or ptr in self._refs:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self._live())
        return result


def _packed_module(
    in_features=4096,
    out_features=4096,
    dtype=torch.float16,
    seed=6101,
):
    module = VPTQLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        vector_lens=(-1, 8),
        num_centroids=(-1, 4096),
        num_res_centroids=(-1, 16),
        npercent=0.0,
        group_size=-1,
        dtype=dtype,
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        module.centroids.weight.copy_(
            (torch.randn(module.centroids.weight.shape, generator=generator) * 0.1).to(
                dtype
            )
        )
        module.res_centroids.weight.copy_(
            (torch.randn(module.res_centroids.weight.shape, generator=generator) * 0.01).to(
                dtype
            )
        )
        main = torch.randint(
            0,
            module.num_centroids,
            (module.group_num, module.num_indices, module.group_size),
            generator=generator,
            dtype=torch.int64,
        )
        residual = torch.randint(
            0,
            module.num_res_centroids,
            (module.group_num, module.num_indices, module.group_size),
            generator=generator,
            dtype=torch.int64,
        )
        packed = torch.stack(
            [
                pack_vptq_indices(
                    main[group],
                    module.index_bits,
                    res_indices=residual[group],
                    res_bits=module.res_index_bits,
                )
                for group in range(module.group_num)
            ]
        )
        module.indices.copy_(packed)
    module._refresh_codebook_bound()
    module.optimized = True
    return module


def test_vptq_pack_does_not_widen_narrow_indices_full_size():
    """Packing int32 codes must widen only a bounded column block."""

    rows, columns = 512, 4096
    generator = torch.Generator().manual_seed(701)
    indices = torch.randint(
        0, 1 << 12, (rows, columns), generator=generator, dtype=torch.int32
    )
    residual = torch.randint(
        0, 1 << 4, (rows, columns), generator=generator, dtype=torch.int32
    )
    probe = LiveBytes(ignore=(indices, residual))
    with probe:
        packed = pack_vptq_indices(
            indices, 12, res_indices=residual, res_bits=4
        )
    # Each word holds two independent 12+4 bit pairs, even across blocks.
    expected = indices | (residual << 12)
    assert torch.equal(packed, expected[:, ::2] | (expected[:, 1::2] << 16))
    # Two fields fit exactly per word. Allow the int32 output and one
    # reusable int32 scratch block, plus a small margin for validation.
    assert packed.shape == (rows, columns * 16 // 32)
    assert packed.dtype == torch.int32
    assert probe.peak < 9 * 1024 * 1024, (
        f"pack_vptq_indices live peak {probe.peak / 2**20:.1f} MiB exceeded "
        "the bounded column-block budget"
    )


def test_vptq_unpack_reuses_extraction_scratch():
    """Unpacking must not hold a third full-size int64 field buffer."""

    packed = torch.randint(
        0,
        2**31 - 1,
        (1, 512, 2048),
        generator=torch.Generator().manual_seed(702),
        dtype=torch.int32,
    )
    probe = LiveBytes(ignore=(packed,))
    with probe:
        indices, residual = unpack_vptq_indices(
            packed, 12, 4096, res_bits=4
        )
    assert indices.shape == (1, 512, 4096)
    assert residual is not None and residual.shape == indices.shape
    # Both int64 outputs are 16 MiB each. A separate merged/field temporary
    # would raise the live peak to 64 MiB; the in-place split stays at ~40 MiB.
    assert probe.peak < 48 * 1024 * 1024, (
        f"unpack_vptq_indices live peak {probe.peak / 2**20:.1f} MiB exceeded "
        "two output fields"
    )


def test_vptq_unpack_windowed_bounds_large_peak():
    """A 16+8-bit windowed unpack must not stage two full int64 windows."""

    rows, num_elements = 1024, 4096
    generator = torch.Generator().manual_seed(703)
    main = torch.randint(
        0, 1 << 16, (rows, num_elements), generator=generator, dtype=torch.int64
    )
    residual = torch.randint(
        0, 1 << 8, (rows, num_elements), generator=generator, dtype=torch.int64
    )
    packed = pack_vptq_indices(
        main, 16, res_indices=residual, res_bits=8
    )
    probe = LiveBytes(ignore=(packed,))
    with probe:
        indices, res_indices = unpack_vptq_indices(
            packed, 16, num_elements, res_bits=8
        )
    assert torch.equal(indices, main)
    assert res_indices is not None and torch.equal(res_indices, residual)
    # The old two-word window staged two full int64 planes alongside the
    # int64 outputs (~96 MiB live). The bounded int32 window keeps the peak
    # under 88 MiB while both outputs stay int64.
    assert probe.peak < 88 * 1024 * 1024, (
        f"windowed unpack live peak {probe.peak / 2**20:.1f} MiB exceeded "
        "the bounded int32 window budget"
    )


def test_vptq_unpack_windowed_chunks_match_inputs():
    """Windowed unpack must cross row chunks without changing field values."""

    rows, num_elements = 600, 4096
    generator = torch.Generator().manual_seed(704)
    for index_bits, res_bits in ((16, 8), (7, 3)):
        main = torch.randint(
            0, 1 << index_bits, (rows, num_elements),
            generator=generator, dtype=torch.int64,
        )
        residual = torch.randint(
            0, 1 << res_bits, (rows, num_elements),
            generator=generator, dtype=torch.int64,
        )
        packed = pack_vptq_indices(
            main, index_bits, res_indices=residual, res_bits=res_bits
        )
        indices, res_indices = unpack_vptq_indices(
            packed, index_bits, num_elements, res_bits=res_bits
        )
        assert torch.equal(indices, main)
        assert res_indices is not None and torch.equal(res_indices, residual)

        # An int64 view of the packed words must stay immutable and decode
        # to the same values.
        packed64 = packed.to(torch.int64)
        indices64, res_indices64 = unpack_vptq_indices(
            packed64, index_bits, num_elements, res_bits=res_bits
        )
        assert torch.equal(indices64, main)
        assert torch.equal(res_indices64, residual)


def test_vptq_dequantize_bounds_residual_and_index_scratch():
    """A residual FP16 layer must not add a full FP32 residual weight copy."""

    module = _packed_module()
    state = state_tensors(module)
    probe = LiveBytes(ignore=state)
    with torch.inference_mode(), probe:
        weight = module.dequantize(dtype=torch.float16)
    assert weight.shape == (4096, 4096)
    assert weight.dtype == torch.float16
    # The 32 MiB output plus the 64 MiB main FP32 gather is the minimum live
    # set here. A full residual gather would add another 64 MiB (144 MiB total).
    assert probe.peak < 112 * 1024 * 1024, (
        f"dequantize live peak {probe.peak / 2**20:.1f} MiB exceeded the "
        "bounded residual-tile budget"
    )


def test_vptq_load_quant_result_bounds_finite_check_plane():
    """Packing must validate a large weight without a full-size bool mask."""

    module = VPTQLinear(
        bits=4,
        in_features=8,
        out_features=8,
        bias=False,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, -1),
        group_size=8,
        dtype=torch.float16,
    )
    generator = torch.Generator().manual_seed(7041)
    with torch.no_grad():
        module.centroids.weight.copy_(
            (torch.randn(module.centroids.weight.shape, generator=generator) * 0.1).half()
        )
        main = torch.randint(
            0,
            module.num_centroids,
            (module.num_indices, module.group_size),
            generator=generator,
            dtype=torch.int64,
        )
    quantized_weight = torch.zeros(4096, 4096, dtype=torch.float16)
    result = VPTQQuantResult(
        centroids={1: module.centroids.weight[0].clone()},
        indices={1: main.clone()},
        quantized_weight=quantized_weight,
    )
    probe = LiveBytes(ignore=(quantized_weight,))
    with torch.inference_mode(), probe:
        module.load_quant_result(result)
    # The 16 MiB boolean mask from `isfinite(weight).all()` becomes an 8 MiB
    # row chunk. The codebook/index copies stay far below the remaining 4 MiB.
    assert probe.peak < 12 * 1024 * 1024, (
        f"finite check live peak {probe.peak / 2**20:.1f} MiB exceeded the "
        "bounded chunk budget"
    )

    # The final row must still be validated, not only the first chunk.
    quantized_weight[-1, -1] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        module.load_quant_result(result)


@pytest.mark.parametrize("bits", [16, 24])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_vptq_unpack_residual_uses_private_shift(bits, dtype):
    rows, columns = 128, 1024
    codes = torch.arange(rows * columns).reshape(rows, columns) * 37 % (1 << bits)
    residual = (codes + 15) % 256
    packed = pack_vptq_indices(codes, bits, res_indices=residual, res_bits=8).to(dtype)
    original = packed.clone()
    probe = LiveBytes(ignore=(packed,))
    with probe:
        main, extra = unpack_vptq_indices(packed, bits, columns, res_bits=8)
    assert torch.equal(packed, original)
    assert torch.equal(main, codes)
    assert torch.equal(extra, residual)
    # Two INT64 fields, plus an INT32 gather and small offset vectors.
    assert probe.peak < 21 * codes.numel(), probe.peak


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_vptq_group_major_gather_materializes_one_weight(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    module = VPTQLinear(
        bits=4, in_features=1024, out_features=1021, group_size=128,
        vector_lens=(-1, 8), num_centroids=(-1, 4096), dtype=torch.float16,
    ).to(device)
    with torch.no_grad():
        module.centroids.weight.normal_()
        module.indices.random_()
        expected = module.dequantize(dtype=dtype)
        with LiveBytes(ignore=state_tensors(module)) as probe:
            actual = module._dequantize_cuda_group_major(dtype)
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)
    # Gathered FP16 vectors, the final matrix and a metadata allowance.
    assert probe.peak < (3 << 20) + actual.nbytes


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_vptq_codebook_bound_avoids_full_magnitude_copy(device, dtype):
    from gptqmodel.nn_modules.qlinear.vptq_torch import _codebook_absmax

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    weight = torch.full((2, 65536 * 8), -1.0, dtype=dtype, device=device)
    weight[0, -1] = -17
    weight[1, 0] = 16
    probe = LiveBytes(ignore=(weight,))
    with probe:
        bound = _codebook_absmax(weight)
    assert probe.peak < 1024
    assert torch.equal(bound, weight.abs().max().float())
    weight[1, 0] = float("inf")
    assert _codebook_absmax(weight).isposinf()
    weight[0, 0] = float("nan")
    assert _codebook_absmax(weight).isnan()


def test_vptq_pack_strided_halfwords_preserves_inputs_and_zero_padding():
    main = torch.tensor([[[1, 0], [1, 1], [0, 1]]], dtype=torch.int8).transpose(1, 2)
    residual = torch.tensor([[0, 32767, 7], [1, 32767, 0]], dtype=torch.int64).unsqueeze(0)
    before = main.clone(), residual.clone()
    packed = pack_vptq_indices(main, 1, res_indices=residual, res_bits=15)
    # The second entry sets every high bit. The last has no high partner.
    expected = torch.tensor([[[-65535, 14], [-65534, 1]]], dtype=torch.int32)
    assert torch.equal(packed, expected)
    assert torch.equal(main, before[0])
    assert torch.equal(residual, before[1])


@pytest.mark.parametrize("remainder", range(4))
def test_vptq_pack_byte_fields_without_wide_accumulator(remainder):
    rows, columns = 256, 4096 + remainder
    main = torch.arange(columns, dtype=torch.int32).remainder_(64).expand(rows, -1)
    residual = torch.full((rows, columns), 3, dtype=torch.int8)
    probe = LiveBytes(ignore=(main, residual))
    with probe:
        packed = pack_vptq_indices(main, 6, res_indices=residual, res_bits=2)
    # Each byte has both residual bits set, including the signed high byte.
    raw = bytes(192 | (i % 64) for i in range(columns))
    expected = torch.tensor([
        int.from_bytes(raw[i:i + 4].ljust(4, b"\x00"), "little", signed=True)
        for i in range(0, columns, 4)
    ], dtype=torch.int32)
    assert torch.equal(packed, expected.expand(rows, -1))
    assert probe.peak < 3 * 1024 * 1024


@pytest.mark.parametrize("remainder", range(8))
def test_vptq_pack_nibbles_without_wide_accumulator(remainder):
    rows, columns = 128, 4096 + remainder
    main = torch.arange(columns, dtype=torch.int32).remainder_(8).expand(rows, -1)
    residual = torch.ones((rows, columns), dtype=torch.int8)
    probe = LiveBytes(ignore=(main, residual))
    with probe:
        packed = pack_vptq_indices(main, 3, res_indices=residual, res_bits=1)
    # Every complete word reads 0xFEDCBA98, including the sign bit.
    expected = [0xFEDCBA98 - (1 << 32)] * (columns // 8)
    if remainder:
        expected.append(0xFEDCBA98 & ((1 << (4 * remainder)) - 1))
    assert torch.equal(packed, torch.tensor(expected, dtype=torch.int32).expand(rows, -1))
    assert probe.peak < 1024 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA allocation stats")
def test_vptq_load_cpu_indices_directly_into_cuda_buffer():
    module = VPTQLinear(
        bits=4,
        in_features=4096,
        out_features=1024,
        bias=False,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, -1),
        group_size=4096,
        dtype=torch.float16,
    ).cuda()
    indices = torch.arange(4096, dtype=torch.int32).remainder_(16).repeat(256, 1)
    result = VPTQQuantResult(
        centroids={1: torch.ones(16, 4, dtype=torch.float16)},
        indices={1: indices},
        quantized_weight=None,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    module.load_quant_result(result)
    torch.cuda.synchronize()
    scratch = torch.cuda.max_memory_allocated() - before
    assert torch.equal(module.indices[0].cpu(), pack_vptq_indices(indices, 4))
    assert scratch < module.indices.nbytes
