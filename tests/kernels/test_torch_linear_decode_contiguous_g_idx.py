# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TorchLinear must broadcast group metadata for contiguous ``g_idx``.

The canonical ``desc_act=False`` layout assigns row ``r`` to group
``r // group_size``. Decoding can then reshape the packed codes to
``[groups, group_size, out_features]`` and broadcast scales/zero points instead
of gathering them per row. Arbitrary permutations must keep the per-row gather.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.torch as torch_linear_module
from gptqmodel.nn_modules.qlinear import PackableQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear, _decode_248_weight
from gptqmodel.quantization import FORMAT


def _operands(
    bits: int,
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    device: torch.device = torch.device("cpu"),
    scales_dtype: torch.dtype = torch.float16,
    seed: int = 7,
):
    generator = torch.Generator().manual_seed(seed)
    pack_factor = 32 // bits
    maxq = (1 << bits) - 1
    dequant_dtype = torch.int16 if bits == 8 else torch.int8
    rows = (in_features + pack_factor - 1) // pack_factor
    num_groups = (in_features + group_size - 1) // group_size

    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (rows, out_features),
        generator=generator,
        dtype=torch.int32,
    ).to(device)
    zeros = torch.randint(
        0,
        maxq + 1,
        (num_groups, out_features),
        generator=generator,
        dtype=dequant_dtype,
    ).to(device)
    scales = (torch.rand(num_groups, out_features, generator=generator) * 0.02 + 1e-4).to(scales_dtype).to(device)
    g_idx = torch.arange(in_features, dtype=torch.int64, device=device) // group_size
    shifts = torch.arange(0, 32, bits, dtype=torch.int32).reshape(1, pack_factor, 1).to(device)
    return qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype


def _decode(
    qweight,
    zeros,
    g_idx,
    scales,
    shifts,
    *,
    pack_factor,
    maxq,
    dequant_dtype,
    in_features,
    decode_dtype,
    contiguous_group_size,
):
    return _decode_248_weight(
        qweight,
        zeros,
        g_idx,
        scales,
        pack_factor=pack_factor,
        wf_unsqueeze_neg_one=shifts,
        dequant_dtype=dequant_dtype,
        maxq=maxq,
        in_features=in_features,
        decode_dtype=decode_dtype,
        num_itr=1,
        contiguous_group_size=contiguous_group_size,
    )


def _unpack_codes(qweight, shifts, pack_factor, dequant_dtype, maxq, in_features, out_features):
    """Independent unpacker: one shift-and-mask pass per nibble position."""
    rows = []
    for shift in shifts.flatten().tolist():
        rows.append((qweight >> shift) & maxq)
    codes = torch.stack(rows, dim=1).reshape(qweight.shape[0] * pack_factor, out_features)
    return codes[:in_features].to(dequant_dtype)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize(
    "in_features,out_features,group_size",
    [
        (256, 64, 32),
        (17, 32, 32),  # padded final packing word and a partial group
        (48, 32, 32),  # trailing partial group
        (64, 64, 64),  # one full group (per-channel shape)
        (64, 64, 128),  # group larger than in_features
    ],
)
@pytest.mark.parametrize("decode_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_contiguous_group_broadcast_is_bitwise_equal_to_gather(
    bits, in_features, out_features, group_size, decode_dtype
):
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        bits, in_features, out_features, group_size
    )
    common = {
        "pack_factor": pack_factor,
        "maxq": maxq,
        "dequant_dtype": dequant_dtype,
        "in_features": in_features,
        "decode_dtype": decode_dtype,
    }
    gather = _decode(qweight, zeros, g_idx, scales, shifts, contiguous_group_size=None, **common)
    broadcast = _decode(
        qweight,
        zeros,
        g_idx,
        scales,
        shifts,
        contiguous_group_size=group_size,
        **common,
    )
    assert broadcast.dtype == decode_dtype
    assert torch.equal(broadcast, gather)


@pytest.mark.parametrize("decode_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_contiguous_group_broadcast_matches_independent_oracle(decode_dtype):
    bits = 4
    in_features, out_features, group_size = 128, 64, 32
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        bits, in_features, out_features, group_size
    )
    codes = _unpack_codes(qweight, shifts, pack_factor, dequant_dtype, maxq, in_features, out_features)

    # The gather path computes the subtraction in the working dtype (FP32 when
    # widening), then multiplies and rounds once to the decode dtype.
    if decode_dtype == scales.dtype:
        expected = scales[g_idx] * (codes - zeros[g_idx])
    else:
        work = torch.float32
        expected = (scales.to(work)[g_idx] * (codes - zeros.to(work)[g_idx])).to(decode_dtype)

    actual = _decode(
        qweight,
        zeros,
        g_idx,
        scales,
        shifts,
        pack_factor=pack_factor,
        maxq=maxq,
        dequant_dtype=dequant_dtype,
        in_features=in_features,
        decode_dtype=decode_dtype,
        contiguous_group_size=group_size,
    )
    assert torch.equal(actual, expected)


def _make_linear(g_idx, *, bits=4, group_size=32, in_features=128, out_features=64):
    generator = torch.Generator().manual_seed(13)
    num_groups = (in_features + group_size - 1) // group_size
    scales = (torch.rand(out_features, num_groups, generator=generator) * 0.05 + 0.01).to(torch.float16)
    zeros = torch.zeros((out_features, num_groups), dtype=torch.float32)
    weight = torch.randn(in_features, out_features, generator=generator) * 0.1
    linear = torch.nn.Linear(in_features, out_features, bias=False)
    linear.weight.data.copy_(weight.t())

    module = TorchLinear(
        bits=bits,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        pack_dtype=torch.int32,
        format=FORMAT.GPTQ_V2,
        compile=False,
    )
    module.pack_block(linear, scales, zeros, g_idx.clone())
    module.post_init()
    module.eval()
    return module


def test_contiguous_dispatch_and_permuted_fallback(monkeypatch):
    in_features, out_features, group_size = 128, 64, 32
    canonical = torch.arange(in_features, dtype=torch.int32) // group_size
    permuted = (torch.arange(in_features, dtype=torch.int32) // group_size + 1) % (in_features // group_size)

    calls = []
    original = torch_linear_module._decode_248_contiguous_weight

    def spy(*args, **kwargs):
        calls.append(kwargs["group_size"])
        return original(*args, **kwargs)

    monkeypatch.setattr(torch_linear_module, "_decode_248_contiguous_weight", spy)

    module = _make_linear(canonical, in_features=in_features, out_features=out_features, group_size=group_size)
    fast = module.dequantize_weight(num_itr=1)
    assert calls == [group_size]
    assert torch.equal(
        fast,
        PackableQuantLinear.dequantize_weight(module, num_itr=1),
    )

    module.g_idx.copy_(permuted)
    module._prepare_248_decode()
    assert module._decode_248_contiguous_group_stride() is None

    permuted_weight = module.dequantize_weight(num_itr=1)
    # The fast path must not run for a permuted g_idx, and the gather result
    # must follow the permuted group assignment rather than the canonical one.
    assert calls == [group_size]
    assert not torch.equal(permuted_weight, fast)
    assert torch.equal(
        permuted_weight,
        PackableQuantLinear.dequantize_weight(module, num_itr=1),
    )

    module.g_idx.copy_(canonical)
    restored = module.dequantize_weight(num_itr=1)
    assert calls == [group_size, group_size]
    assert torch.equal(restored, fast)


def test_contiguous_verdict_follows_g_idx_mutations():
    in_features, out_features, group_size = 128, 64, 32
    canonical = torch.arange(in_features, dtype=torch.int32) // group_size
    permuted = (torch.arange(in_features, dtype=torch.int32) // group_size + 1) % (in_features // group_size)

    module = _make_linear(canonical, in_features=in_features, out_features=out_features, group_size=group_size)
    donor = _make_linear(permuted, in_features=in_features, out_features=out_features, group_size=group_size)

    def verdict():
        module._prepare_248_decode()
        return module._decode_248_contiguous_group_stride()

    assert verdict() == group_size

    # In-place write bumps the tensor version and must invalidate the verdict.
    module.g_idx.copy_(permuted)
    assert verdict() is None

    # Restoring the canonical values restores the fast path.
    module.g_idx.copy_(canonical)
    assert verdict() == group_size

    # Direct buffer replacement and ``.data`` reassignment both change the
    # tensor key even though ``g_idx`` keeps its attribute name.
    module.g_idx = permuted.clone()
    assert verdict() is None
    module.g_idx = canonical.clone()
    assert verdict() == group_size
    module.g_idx.data = permuted.clone()
    assert verdict() is None

    # Checkpoint loads replace the packed state; the verdict must follow.
    module.load_state_dict(donor.state_dict())
    assert verdict() is None
    module.load_state_dict(
        _make_linear(canonical, in_features=in_features, out_features=out_features, group_size=group_size).state_dict()
    )
    assert verdict() == group_size

    module.clear_weight_cache()
    assert verdict() == group_size


@pytest.mark.parametrize("decode_dtype", [torch.float16, torch.bfloat16])
def test_module_forward_matches_gather_path(decode_dtype):
    in_features, out_features, group_size = 128, 64, 32
    canonical = torch.arange(in_features, dtype=torch.int32) // group_size
    module = _make_linear(canonical, in_features=in_features, out_features=out_features, group_size=group_size)
    module._triton_dequant_enabled = False
    x = torch.randn(4, in_features, dtype=decode_dtype)

    fast = module(x)
    original = module._decode_248_contiguous_group_stride
    module._decode_248_contiguous_group_stride = lambda: None
    try:
        slow = module(x)
    finally:
        module._decode_248_contiguous_group_stride = original
    assert torch.equal(fast, slow)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("decode_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_contiguous_group_broadcast_matches_gather_on_cuda(decode_dtype):
    bits = 4
    in_features, out_features, group_size = 4096, 512, 128
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        bits,
        in_features,
        out_features,
        group_size,
        device=torch.device("cuda:0"),
    )
    common = {
        "pack_factor": pack_factor,
        "maxq": maxq,
        "dequant_dtype": dequant_dtype,
        "in_features": in_features,
        "decode_dtype": decode_dtype,
    }
    gather = _decode(qweight, zeros, g_idx, scales, shifts, contiguous_group_size=None, **common)
    broadcast = _decode(
        qweight,
        zeros,
        g_idx,
        scales,
        shifts,
        contiguous_group_size=group_size,
        **common,
    )
    assert torch.equal(broadcast, gather)
