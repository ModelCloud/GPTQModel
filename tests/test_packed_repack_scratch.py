# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for bounded packed-weight repacking and validation."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from gptqmodel.nn_modules.qlinear import machete, machete_awq, swordfish
from gptqmodel.nn_modules.qlinear.machete import MacheteLinear
from gptqmodel.nn_modules.qlinear.machete_awq import (
    AwqMacheteLinear,
)
from gptqmodel.nn_modules.qlinear.machete_awq import (
    _awq_undo_interleave_order as machete_awq_order,
)
from gptqmodel.nn_modules.qlinear.machete_awq import (
    _undo_awq_interleave as undo_machete_awq,
)
from gptqmodel.nn_modules.qlinear.swordfish import (
    AwqSwordfishLinear,
)
from gptqmodel.nn_modules.qlinear.swordfish import (
    _awq_undo_interleave_order as swordfish_awq_order,
)
from gptqmodel.nn_modules.qlinear.swordfish import (
    _undo_awq_interleave as undo_swordfish_awq,
)
from gptqmodel.utils.machete import (
    pack_quantized_values_into_int32,
    scalar_types,
    unpack_quantized_values_into_int32,
)
from gptqmodel.utils.marlin import unpack_cols
from gptqmodel.utils.packed_repack import (
    permute_gptq_packed_rows,
    repack_awq_packed_to_gptq,
    validate_packed_narrow_products,
)
from gptqmodel.utils.packing_math import (
    validate_narrow_affine_products,
    validate_narrow_symmetric_products,
    zero_points_in_scale_dtype,
)


def _packed_word(value: int, bits: int) -> int:
    pack_factor = 32 // bits
    word = sum((value & ((1 << bits) - 1)) << (bits * lane) for lane in range(pack_factor))
    return word - 2**32 if word >= 2**31 else word


def _awq_packed_from_logical(logical: torch.Tensor, bits: int, order: tuple[int, ...]) -> torch.Tensor:
    pack_factor = 32 // bits
    inverse = [0] * pack_factor
    for logical_lane, source_lane in enumerate(order):
        inverse[source_lane] = logical_lane
    mask = (1 << bits) - 1
    packed = torch.zeros(
        (logical.shape[0], logical.shape[1] // pack_factor),
        dtype=torch.int32,
        device=logical.device,
    )
    for source_lane in range(pack_factor):
        logical_lane = inverse[source_lane]
        packed |= (logical[:, logical_lane::pack_factor] & mask) << (source_lane * bits)
    return packed


def _reference_permute_gptq(packed, qtype, perm):
    codes = unpack_quantized_values_into_int32(packed, qtype, packed_dim=0)
    return pack_quantized_values_into_int32(codes[perm], qtype, packed_dim=0)


def _reference_awq_repack(qweight, qtype, undo_fn):
    pack_factor = 32 // qtype.size_bits
    codes = unpack_cols(
        qweight,
        qtype.size_bits,
        qweight.shape[0],
        qweight.shape[1] * pack_factor,
    )
    codes = undo_fn(codes, qtype.size_bits)
    return pack_quantized_values_into_int32(codes, qtype, packed_dim=0)


@pytest.mark.parametrize(
    ("bits", "qtype"),
    (
        (4, scalar_types.uint4b8),
        (8, scalar_types.uint8b128),
    ),
)
def test_permute_gptq_packed_rows_matches_unpack_repack(bits, qtype):
    torch.manual_seed(0)
    rows, columns = 128, 24
    codes = torch.randint(0, 1 << bits, (rows, columns), dtype=torch.int32)
    packed = pack_quantized_values_into_int32(codes, qtype, packed_dim=0)
    perm = torch.randperm(rows, dtype=torch.int32)
    expected = _reference_permute_gptq(packed, qtype, perm)
    actual = permute_gptq_packed_rows(packed, qtype, perm, tile_bytes=128)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("bits", "qtype", "order", "undo_fn"),
    (
        (4, scalar_types.uint4, machete_awq_order(4), undo_machete_awq),
        (8, scalar_types.uint8, machete_awq_order(8), undo_machete_awq),
        (8, scalar_types.uint8, swordfish_awq_order(8), undo_swordfish_awq),
    ),
)
def test_repack_awq_packed_to_gptq_matches_reference(bits, qtype, order, undo_fn):
    torch.manual_seed(1)
    rows, columns = 96, 32
    logical = torch.randint(0, 1 << bits, (rows, columns), dtype=torch.int32)
    packed = _awq_packed_from_logical(logical, bits, order)
    expected = _reference_awq_repack(packed, qtype, undo_fn)
    actual = repack_awq_packed_to_gptq(packed, qtype, order, tile_bytes=256)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize(
    ("group_size", "tile_bytes"),
    ((4, 64), (16, 128), (32, 128)),
)
def test_validate_packed_narrow_products_matches_reference(dtype, bits, symmetric, group_size, tile_bytes):
    torch.manual_seed(2)
    rows, columns = 32, 8
    groups = 2 if group_size < rows else 1
    qtype = (
        scalar_types.uint4b8
        if bits == 4 and symmetric
        else scalar_types.uint4
        if bits == 4
        else scalar_types.uint8b128
        if symmetric
        else scalar_types.uint8
    )
    codes = torch.randint(0, 1 << bits, (rows, columns), dtype=torch.int32)
    packed = pack_quantized_values_into_int32(codes, qtype, packed_dim=0)
    scales = torch.full((groups, columns), 0.5, dtype=dtype)
    zeros = None
    if not symmetric:
        zeros = torch.randint(0, 1 << bits, (groups, columns), dtype=torch.int32).to(dtype)

    validate_packed_narrow_products(packed, qtype, scales, group_size, zeros=zeros, tile_bytes=tile_bytes)
    if symmetric:
        validate_narrow_symmetric_products(codes, qtype.bias, scales, group_size)
    else:
        validate_narrow_affine_products(codes, zeros, scales, group_size)

    bad_scales = scales.clone()
    bad_scales[0, 0] = torch.finfo(dtype).max
    bad_codes = codes.clone()
    bad_codes[0, 0] = 0 if symmetric else (1 << bits) - 1
    bad_zeros = zeros
    if not symmetric:
        bad_zeros = zeros.clone()
        bad_zeros[0, 0] = 0
    bad_packed = pack_quantized_values_into_int32(bad_codes, qtype, packed_dim=0)
    with pytest.raises(ValueError) as packed_exc:
        validate_packed_narrow_products(
            bad_packed,
            qtype,
            bad_scales,
            group_size,
            zeros=bad_zeros,
            tile_bytes=tile_bytes,
        )
    with pytest.raises(ValueError) as reference_exc:
        if symmetric:
            validate_narrow_symmetric_products(bad_codes, qtype.bias, bad_scales, group_size)
        else:
            validate_narrow_affine_products(bad_codes, bad_zeros, bad_scales, group_size)
    assert str(packed_exc.value) == str(reference_exc.value)


@pytest.mark.parametrize("bits", [4, 8])
def test_validate_packed_products_matches_partial_group_scope(bits):
    torch.manual_seed(3)
    rows, columns = 32, 4
    group_size = 4
    groups = 2
    qtype = scalar_types.uint4 if bits == 4 else scalar_types.uint8
    codes = torch.zeros((rows, columns), dtype=torch.int32)
    scales = torch.ones((groups, columns), dtype=torch.float16)
    scales[:, 0] = torch.finfo(torch.float16).max
    zeros = torch.zeros((groups, columns), dtype=torch.float16)
    trailing = codes.clone()
    trailing[groups * group_size :] = 2
    packed = pack_quantized_values_into_int32(trailing, qtype, packed_dim=0)
    validate_packed_narrow_products(packed, qtype, scales, group_size, zeros=zeros, tile_bytes=64)
    validate_narrow_affine_products(trailing, zeros, scales, group_size)


def _new_machete_module(cls, **kwargs):
    with patch.object(cls, "validate", classmethod(lambda klass, **kw: (True, None))):
        return cls(**kwargs)


@pytest.mark.parametrize("desc_act", [False, True])
@pytest.mark.parametrize("sym", [False, True])
def test_machete_post_init_preserves_prepack_input(desc_act, sym):
    module = _new_machete_module(
        MacheteLinear,
        bits=4,
        group_size=64,
        desc_act=desc_act,
        sym=sym,
        in_features=128,
        out_features=128,
        register_buffers=True,
    )
    torch.manual_seed(4)
    qweight = torch.randint(-(2**31), 2**31 - 1, (16, 128), dtype=torch.int32)
    module.qweight.data.copy_(qweight)
    module.scales.data.fill_(0.25)
    if not sym:
        module.qzeros.data.fill_(_packed_word(4, 4))
    perm = None
    if desc_act:
        g_idx = torch.tensor([0, 1] * 64, dtype=torch.int32)
        module.g_idx.data.copy_(g_idx)
        perm = torch.argsort(g_idx, stable=True).to(torch.int32)

    captured = {}

    def fake_prepack(weight, **kwargs):
        captured["weight"] = weight
        return weight.clone()

    with patch.object(machete, "machete_prepack_B", side_effect=fake_prepack):
        module.post_init()

    if perm is None:
        unpacked = unpack_quantized_values_into_int32(qweight, module.weight_type, packed_dim=0)
        expected = pack_quantized_values_into_int32(unpacked, module.weight_type, packed_dim=0)
    else:
        expected = _reference_permute_gptq(qweight, module.weight_type, perm)
    expected = expected.t().contiguous().t()
    assert torch.equal(captured["weight"], expected)
    assert captured["weight"].stride() == expected.stride()


@pytest.mark.parametrize("bits", [4, 8])
def test_awq_machete_post_init_preserves_prepack_input(bits):
    module = _new_machete_module(
        AwqMacheteLinear,
        bits=bits,
        group_size=128,
        desc_act=False,
        sym=False,
        in_features=128,
        out_features=128,
        register_buffers=True,
    )
    torch.manual_seed(5)
    pack_factor = 32 // bits
    qweight = torch.randint(-(2**31), 2**31 - 1, (128, 128 // pack_factor), dtype=torch.int32)
    module.qweight.data.copy_(qweight)
    module.scales.data.fill_(0.25)
    module.qzeros.data.fill_(_packed_word(0, bits))

    captured = {}

    def fake_prepack(weight, **kwargs):
        captured["weight"] = weight
        return weight.clone()

    with patch.object(machete_awq, "machete_prepack_B", side_effect=fake_prepack):
        module.post_init()

    expected = _reference_awq_repack(qweight, module.weight_type, undo_machete_awq).t().contiguous().t()
    assert torch.equal(captured["weight"], expected)
    assert captured["weight"].stride() == expected.stride()


def test_awq_swordfish_post_init_preserves_prepack_input():
    module = _new_machete_module(
        AwqSwordfishLinear,
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        in_features=128,
        out_features=128,
        register_buffers=True,
    )
    torch.manual_seed(6)
    qweight = torch.randint(-(2**31), 2**31 - 1, (128, 16), dtype=torch.int32)
    module.qweight.data.copy_(qweight)
    module.scales.data.fill_(0.25)
    module.qzeros.data.fill_(_packed_word(0, 4))

    captured = {}

    def fake_prepack(b_q_weight, size_k, size_n, num_bits):
        captured["weight"] = b_q_weight
        return b_q_weight.clone()

    with patch.object(swordfish, "swordfish_prepack_awq_B", side_effect=fake_prepack):
        module.post_init()

    assert torch.equal(captured["weight"], qweight)
    assert captured["weight"].is_contiguous()


def test_awq_swordfish_post_init_does_not_stage_a_gptq_plane(monkeypatch):
    module = _new_machete_module(
        AwqSwordfishLinear,
        bits=4,
        group_size=128,
        desc_act=False,
        sym=False,
        in_features=128,
        out_features=128,
        register_buffers=True,
    )
    qweight = torch.randint(
        -(2**31), 2**31 - 1, (128, 16), dtype=torch.int32
    )
    module.qweight.data.copy_(qweight)
    module.scales.data.fill_(0.25)
    module.qzeros.data.fill_(_packed_word(0, 4))
    captured = {}

    def fail_repack(*args, **kwargs):
        raise AssertionError(
            "AwqSwordfishLinear.post_init must not materialize a full GPTQ plane"
        )

    def fake_prepack(b_q_weight, size_k, size_n, num_bits):
        captured["weight"] = b_q_weight
        captured["shape"] = (size_k, size_n, num_bits)
        return b_q_weight.clone()

    monkeypatch.setattr(
        swordfish, "repack_awq_packed_to_gptq", fail_repack, raising=False
    )
    monkeypatch.setattr(
        swordfish, "swordfish_prepack_awq_B", fake_prepack, raising=False
    )
    module.post_init()

    assert torch.equal(captured["weight"], qweight)
    assert captured["shape"] == (128, 128, 4)


_CUDA_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for peak-memory regression",
)


def _peak_delta(device, fn):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    return result, torch.cuda.max_memory_allocated(device) - baseline


@_CUDA_SKIP
@pytest.mark.parametrize("bits", [4, 8])
def test_awq_repack_peak_memory_below_unpacked_path(bits):
    device = torch.device("cuda", torch.cuda.current_device())
    rows = columns = 2048
    pack_factor = 32 // bits
    qtype = scalar_types.uint4 if bits == 4 else scalar_types.uint8
    order = machete_awq_order(bits)
    torch.manual_seed(7)
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (rows, columns // pack_factor),
        dtype=torch.int32,
        device=device,
    )
    packed_bytes = qweight.numel() * qweight.element_size()

    def old_path():
        codes = unpack_cols(qweight, bits, rows, columns)
        codes = undo_machete_awq(codes, bits)
        return pack_quantized_values_into_int32(codes, qtype, packed_dim=0)

    old_packed, old_peak = _peak_delta(device, old_path)
    old_expected = old_packed.cpu()
    del old_packed
    torch.cuda.empty_cache()

    new_packed, new_peak = _peak_delta(
        device,
        lambda: repack_awq_packed_to_gptq(qweight, qtype, order),
    )
    assert torch.equal(new_packed.cpu(), old_expected)
    assert old_peak > pack_factor * packed_bytes
    # Result, one 1 MiB byte tile and one widened INT32 lane.
    assert new_peak <= packed_bytes + (1 << 20) + ((4 << 20) // pack_factor)
    assert new_peak * 2 < old_peak


@_CUDA_SKIP
def test_permute_gptq_peak_memory_below_unpacked_path():
    device = torch.device("cuda", torch.cuda.current_device())
    rows = columns = 2048
    bits = 4
    pack_factor = 32 // bits
    qtype = scalar_types.uint4
    torch.manual_seed(8)
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (rows // pack_factor, columns),
        dtype=torch.int32,
        device=device,
    )
    perm = torch.randperm(rows, dtype=torch.int32, device=device)
    packed_bytes = qweight.numel() * qweight.element_size()

    def old_path():
        codes = unpack_quantized_values_into_int32(qweight, qtype, packed_dim=0)
        codes = codes[perm]
        return pack_quantized_values_into_int32(codes, qtype, packed_dim=0).t().contiguous().t()

    old_packed, old_peak = _peak_delta(device, old_path)
    old_expected = old_packed.cpu()
    del old_packed
    torch.cuda.empty_cache()

    new_packed, new_peak = _peak_delta(
        device,
        lambda: permute_gptq_packed_rows(qweight, qtype, perm),
    )
    assert torch.equal(new_packed.cpu(), old_expected)
    assert old_peak > 8 * packed_bytes
    # One output and one gathered lane, with headroom for index vectors.
    assert new_peak <= 2 * packed_bytes + packed_bytes // 2
    assert new_peak * 2 < old_peak


@_CUDA_SKIP
def test_awq_swordfish_post_init_peak_excludes_gptq_staging():
    device = torch.device("cuda", torch.cuda.current_device())
    in_features = out_features = 4096
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features, out_features // 8),
        dtype=torch.int32,
        device=device,
    )
    packed_bytes = qweight.numel() * qweight.element_size()

    def fresh_module():
        module = _new_machete_module(
            AwqSwordfishLinear,
            bits=4,
            group_size=128,
            desc_act=False,
            sym=False,
            in_features=in_features,
            out_features=out_features,
            register_buffers=True,
        ).to(device)
        with torch.no_grad():
            module.qweight.copy_(qweight)
            module.scales.fill_(0.25)
            module.qzeros.zero_()
        return module

    def fake_prepack(*args, **kwargs):
        return torch.empty(
            (out_features // 64, in_features // 64, 512),
            dtype=torch.int32,
            device=device,
        )

    def run(module):
        with patch.object(
            swordfish, "swordfish_prepack_awq_B", side_effect=fake_prepack, create=True
        ), patch.object(swordfish, "swordfish_prepack_B", side_effect=fake_prepack):
            module.post_init()

    # The base path materializes a full GPTQ-packed plane plus the native
    # Marlin intermediate before the output block tensor (about 3x packed
    # bytes in native memory). The direct AWQ prepack allocates only the
    # output block tensor.
    warmup = fresh_module()
    run(warmup)
    del warmup
    module = fresh_module()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    run(module)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    assert peak < 2 * packed_bytes, (
        f"AWQ Swordfish post_init peak {peak / 1048576:.2f} MiB exceeds "
        f"2x packed weight ({2 * packed_bytes / 1048576:.2f} MiB)"
    )


@_CUDA_SKIP
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("symmetric", [True, False])
def test_narrow_validation_releases_decoded_tiles(bits, symmetric):
    qtype = {
        (4, True): scalar_types.uint4b8,
        (4, False): scalar_types.uint4,
        (8, True): scalar_types.uint8b128,
        (8, False): scalar_types.uint8,
    }[bits, symmetric]
    device = torch.device("cuda")
    packed = torch.full((512 // (32 // bits), 4096), -1, dtype=torch.int32, device=device)
    scales = torch.ones((1, 4096), dtype=torch.float16, device=device)
    zeros = None if symmetric else torch.ones_like(scales)
    _, peak = _peak_delta(
        device, lambda: validate_packed_narrow_products(packed, qtype, scales, 512, zeros=zeros)
    )
    # Two successive 4 MiB tiles. Affine validation also needs a half tile.
    assert peak < (5 if symmetric else 7) * (1 << 20), peak
    assert (packed == -1).all()
    scales[0, -1] = torch.finfo(scales.dtype).max
    with pytest.raises(ValueError, match="not finite"):
        validate_packed_narrow_products(packed, qtype, scales, 512, zeros=zeros)


@pytest.mark.parametrize("qtype", [scalar_types.uint4, scalar_types.uint8])
@pytest.mark.parametrize("packed_dim", [0, 1])
def test_unpack_signed_words_preserves_lane_order(qtype, packed_dim):
    bits = qtype.size_bits
    words = torch.tensor([[-1, -2147483648, 0], [0x12345678, -1985229329, 17]], dtype=torch.int32).t()
    original = words.clone()
    expected = [
        [(word >> shift) & ((1 << bits) - 1) for word in row for shift in range(0, 32, bits)]
        for row in original.movedim(packed_dim, -1).tolist()
    ]
    actual = unpack_quantized_values_into_int32(words, qtype, packed_dim)
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.int32).movedim(-1, packed_dim))
    assert torch.equal(words, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocator required")
@pytest.mark.parametrize("qtype", [scalar_types.uint4, scalar_types.uint8])
def test_unpack_zero_points_cuda_scratch(qtype):
    words = torch.full((256, 4096), -1, dtype=torch.int32, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    codes = unpack_quantized_values_into_int32(words, qtype, packed_dim=1)
    peak = torch.cuda.max_memory_allocated() - start
    assert peak <= codes.nbytes + 64 * 1024
    assert torch.all(codes == (1 << qtype.size_bits) - 1)


@_CUDA_SKIP
@pytest.mark.parametrize("bits", [4, 8])
def test_affine_validation_reuses_int32_tile(bits):
    qtype = scalar_types.uint4 if bits == 4 else scalar_types.uint8
    device = torch.device("cuda")
    packed = torch.full((512 // (32 // bits), 4096), -1, dtype=torch.int32, device=device)
    scales = torch.full((1, 4096), torch.finfo(torch.float16).max, dtype=torch.float16, device=device)
    # Every code differs by exactly one. A zero code in the final tile must overflow.
    zeros = torch.full((1, 8192), (1 << bits) - 2, dtype=torch.int32, device=device)[:, ::2]
    _, peak = _peak_delta(
        device, lambda: validate_packed_narrow_products(packed, qtype, scales, 512, zeros=zeros)
    )
    assert peak < 5 * (1 << 20), peak
    assert (packed == -1).all()
    assert (zeros == (1 << bits) - 2).all()
    packed[-1, -1] = 0
    with pytest.raises(ValueError, match="Scaled zero-point product is not finite"):
        validate_packed_narrow_products(packed, qtype, scales, 512, zeros=zeros)


@pytest.mark.parametrize("bits,expected", [(4, [0, 4, 1, 5, 2, 6, 3, 15]), (8, [16, 50, 84, 246])])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA_SKIP)])
def test_awq_machete_zero_order_and_scratch(bits, expected, device):
    words = torch.full((2048, 128), 0xF6543210 - 2**32, dtype=torch.int32, device=device).t()
    columns = words.size(1) * len(expected)

    def decode():
        return machete_awq._unpack_awq_zeros(words, bits, words.size(0), columns, words.device)

    if device == "cuda":
        actual, peak = _peak_delta(words.device, decode)
        assert peak <= actual.nbytes + 65536
    else:
        actual = decode()
    assert actual.shape == (128, columns)
    assert actual.dtype == torch.int32
    assert actual.is_contiguous()
    assert (actual.view(-1, len(expected)) == torch.tensor(expected, device=device)).all()
    assert (words == 0xF6543210 - 2**32).all()


@_CUDA_SKIP
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_machete_zero_point_conversion_peak_and_overflow(dtype):
    zeros = torch.full((257, 16384), 255, device="cuda", dtype=torch.int32)
    scales = torch.ones_like(zeros, dtype=dtype)
    converted, peak = _peak_delta(zeros.device, lambda: zero_points_in_scale_dtype(scales, zeros))
    assert peak < converted.nbytes + 10 * zeros.numel()
    assert converted.is_contiguous()
    assert converted.dtype == dtype
    assert (converted == 255).all()
    zeros[-1, -1] = torch.iinfo(torch.int32).max
    with pytest.raises(ValueError, match="Zero points cannot be stored exactly"):
        zero_points_in_scale_dtype(scales, zeros)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("sym", [False, True])
def test_machete_identity_act_order_validates_checkpoint_storage(bits, sym):
    module = _new_machete_module(
        MacheteLinear, bits=bits, group_size=64, desc_act=True, sym=sym,
        in_features=128, out_features=128, register_buffers=True,
    )
    module.qweight.data.random_(-(2**31), 2**31 - 1)
    module.scales.data.fill_(0.25)
    module.qzeros.data.zero_()
    # Negative indices normalize to the same contiguous groups.
    module.g_idx.data.copy_(torch.arange(128, dtype=torch.int32) // 64 - 2)
    original = module.qweight.detach()
    expected = original.clone()
    validate = machete.validate_packed_narrow_products

    def check_storage(packed, *args, **kwargs):
        assert packed.data_ptr() == original.data_ptr()
        return validate(packed, *args, **kwargs)

    def check_layout(packed, **kwargs):
        assert torch.equal(original, expected)
        assert torch.equal(packed, expected)
        assert packed.t().is_contiguous()
        return packed.t().clone()

    with patch.object(machete, "validate_packed_narrow_products", side_effect=check_storage) as checked, patch.object(
        machete, "machete_prepack_B", side_effect=check_layout
    ) as prepack:
        module.post_init()
    checked.assert_called_once()
    prepack.assert_called_once()
    assert module.input_perm.numel() == 0
@pytest.mark.parametrize("bits,qtype", ((4, scalar_types.uint4b8), (8, scalar_types.uint8b128)))
def test_permute_gptq_column_major_skips_transpose_copy(bits, qtype):
    torch.manual_seed(11)
    rows, columns = 128, 24
    codes = torch.randint(0, 1 << bits, (rows, columns), dtype=torch.int32)
    packed = pack_quantized_values_into_int32(codes, qtype, packed_dim=0)
    perm = torch.randperm(rows, dtype=torch.int32)
    expected = _reference_permute_gptq(packed, qtype, perm)
    row_major = permute_gptq_packed_rows(packed, qtype, perm, tile_bytes=128)
    column_major = permute_gptq_packed_rows(
        packed, qtype, perm, tile_bytes=128, column_major=True
    )
    assert torch.equal(row_major, expected)
    assert row_major.is_contiguous()
    assert row_major.stride() == (columns, 1)
    assert torch.equal(column_major, expected)
    assert column_major.stride() == (1, rows // (32 // bits))
    assert not column_major.is_contiguous()


@pytest.mark.parametrize(
    ("bits", "qtype", "order"),
    (
        (4, scalar_types.uint4, machete_awq_order(4)),
        (8, scalar_types.uint8, machete_awq_order(8)),
    ),
)
def test_repack_awq_column_major_skips_transpose_copy(bits, qtype, order):
    torch.manual_seed(12)
    rows, columns = 96, 32
    logical = torch.randint(0, 1 << bits, (rows, columns), dtype=torch.int32)
    packed = _awq_packed_from_logical(logical, bits, order)
    expected = _reference_awq_repack(packed, qtype, undo_machete_awq)
    row_major = repack_awq_packed_to_gptq(packed, qtype, order, tile_bytes=256)
    column_major = repack_awq_packed_to_gptq(
        packed, qtype, order, tile_bytes=256, column_major=True
    )
    assert torch.equal(row_major, expected)
    assert row_major.is_contiguous()
    assert row_major.stride() == (columns, 1)
    assert torch.equal(column_major, expected)
    assert column_major.stride() == (1, rows // (32 // bits))
    assert not column_major.is_contiguous()


@_CUDA_SKIP
@pytest.mark.parametrize("kind", ["gptq", "gptq_desc_act", "awq"])
def test_machete_post_init_releases_checkpoint_plane_before_prepack(kind):
    device = torch.device("cuda", torch.cuda.current_device())
    in_features, out_features = 4096, 11008
    bits = 4
    pack_factor = 32 // bits
    if kind == "awq":
        module = _new_machete_module(
            AwqMacheteLinear,
            bits=bits,
            group_size=128,
            desc_act=False,
            sym=False,
            in_features=in_features,
            out_features=out_features,
            register_buffers=True,
        )
        qweight = torch.randint(
            -(2**31),
            2**31 - 1,
            (in_features, out_features // pack_factor),
            dtype=torch.int32,
            device=device,
        )
        module.qweight.data.copy_(qweight.cpu())
        module.qzeros.data.zero_()
    else:
        module = _new_machete_module(
            MacheteLinear,
            bits=bits,
            group_size=128,
            desc_act=(kind == "gptq_desc_act"),
            sym=True,
            in_features=in_features,
            out_features=out_features,
            register_buffers=True,
        )
        qweight = torch.randint(
            -(2**31),
            2**31 - 1,
            (in_features // pack_factor, out_features),
            dtype=torch.int32,
            device=device,
        )
        module.qweight.data.copy_(qweight.cpu())
        if kind == "gptq_desc_act":
            module.g_idx.data.copy_(
                (torch.arange(in_features, dtype=torch.int32) // 128)
            )
    module.scales.data.fill_(0.25)
    module.qzeros.data.zero_()
    module = module.to(device)
    packed_bytes = qweight.numel() * qweight.element_size()
    captured = {}

    def fake_prepack(weight, **kwargs):
        captured["weight"] = weight
        return weight.contiguous()

    with patch.object(machete, "machete_prepack_B", side_effect=fake_prepack),             patch.object(machete_awq, "machete_prepack_B", side_effect=fake_prepack):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        module.post_init()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline

    assert captured["weight"].stride() == (1, captured["weight"].shape[0])
    assert peak <= packed_bytes + 12 * 1024 * 1024, (
        f"{kind} post_init peak {peak / 1048576:.2f} MiB exceeds "
        f"{packed_bytes / 1048576 + 12:.2f} MiB"
    )


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("layout", ["padded", "column_major_offset"])
def test_machete_strided_checkpoint_stages_only_prepack_layout(bits, layout):
    module = _new_machete_module(
        MacheteLinear, bits=bits, group_size=64, desc_act=False, sym=False,
        in_features=128, out_features=128, register_buffers=True,
    )
    rows, cols = module.qweight.shape
    storage = torch.arange(rows * (cols + 1), dtype=torch.int32)
    if layout == "padded":
        words = storage.view(rows, cols + 1)[:, 1:]
    else:
        words = storage[1:1 + rows * cols].view(cols, rows).t()
    module.qweight = torch.nn.Parameter(words, requires_grad=False)
    module.scales.data.fill_(0.25)
    module.qzeros.data.zero_()
    validate = machete.validate_packed_narrow_products

    def check_validation(packed, *args, **kwargs):
        assert packed.data_ptr() == words.data_ptr()
        return validate(packed, *args, **kwargs)

    def check_prepack(packed, **kwargs):
        assert torch.equal(packed, words)
        assert packed.stride() == (1, rows)
        assert packed.storage_offset() == 0
        return packed.contiguous()

    with patch.object(machete, "validate_packed_narrow_products", side_effect=check_validation) as checked, patch.object(
        machete, "machete_prepack_B", side_effect=check_prepack
    ) as prepack:
        module.post_init()
    checked.assert_called_once()
    prepack.assert_called_once()
