# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak-scratch regressions for W4A weight packing and INT4 nibble decode.

The CPU/checkpoint decode of packed GPTQ nibbles used to materialize stacked
full-size uint8 planes, and ``W4ANVFP4Linear.post_init`` converted the whole
weight at once through several full FP32 and INT64 planes.  These tests pin the
bounded scratch and bitwise parity against independent Torch oracles.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear, unpack_int4_codes
from gptqmodel.nn_modules.qlinear.w4a_nvfp4 import W4ANVFP4Linear


_MIB = 1024 * 1024
_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")


def _peak_bytes(fn) -> int:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    torch.cuda.empty_cache()
    return peak


def _shift_unpack_reference(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, dtype=torch.int64, device=packed.device) * 4
    return ((packed.to(torch.int64).unsqueeze(1) >> shifts.view(1, 8, 1)) & 15).reshape(
        packed.shape[0] * 8, packed.shape[1]
    )


def _balanced_e2m1_codes(value: torch.Tensor) -> torch.Tensor:
    """Map balanced base-4 digits in [-2, 2] to E2M1 codes independently."""
    table = torch.tensor((12, 10, 0, 2, 4), dtype=torch.uint8, device=value.device)
    return table[(value.to(torch.int64) + 2)]


def _expected_weight_both(qweight: torch.Tensor) -> torch.Tensor:
    """Independent packed E2M1 pair planes from packed GPTQ words."""
    rows, columns = qweight.shape[0] * 8, qweight.shape[1]
    codes = _shift_unpack_reference(qweight).to(torch.int16)
    centered = codes - 8
    high = torch.floor((centered + 2.0) / 4.0)
    low = centered - 4.0 * high
    low_codes = _balanced_e2m1_codes(low)
    high_codes = _balanced_e2m1_codes(high)
    low_bytes = (low_codes[0::2, :] | (low_codes[1::2, :] << 4)).to(torch.uint8)
    high_bytes = (high_codes[0::2, :] | (high_codes[1::2, :] << 4)).to(torch.uint8)
    assert low_bytes.shape == (rows // 2, columns)
    return torch.cat((low_bytes.T, high_bytes.T), dim=0).contiguous()


@_CUDA
@pytest.mark.parametrize("rows,out", [(256, 128), (512, 64)])
def test_unpack_int4_codes_matches_shift_oracle(rows, out):
    generator = torch.Generator(device="cuda").manual_seed(rows * 31 + out)
    packed = torch.randint(
        0, 2**31 - 1, (rows // 8, out), generator=generator, dtype=torch.int64, device="cuda"
    ).to(torch.int32)
    actual = unpack_int4_codes(packed)
    expected = _shift_unpack_reference(packed)
    assert torch.equal(actual.to(torch.int64), expected)


@_CUDA
def test_unpack_int4_codes_peak_is_one_byte_per_weight():
    k = n = 4096
    generator = torch.Generator(device="cuda").manual_seed(4109)
    packed = torch.randint(
        0, 2**31 - 1, (k // 8, n), generator=generator, dtype=torch.int64, device="cuda"
    ).to(torch.int32)
    peak = _peak_bytes(lambda: unpack_int4_codes(packed))
    # The old stacked decode held two full uint8 planes (2 B/weight).  The
    # in-place fill allocates only the returned uint8 plane (1 B/weight).
    assert peak < 3 * k * n // 2, f"nibble decode peaked at {peak / _MIB:.2f} MiB"


@_CUDA
@pytest.mark.skipif(getattr(torch, "float4_e2m1fn_x2", None) is None,
                    reason="NVFP4 dtype is unavailable")
@pytest.mark.parametrize("shape", [(128, 32), (256, 64), (4096, 1056)])
def test_nvfp4_post_init_weight_both_matches_oracle(monkeypatch, shape):
    k, n = shape
    monkeypatch.setattr(
        W4ANVFP4Linear, "validate", classmethod(lambda _cls, **kwargs: (True, None))
    )
    module = W4ANVFP4Linear(
        bits=4, group_size=128, sym=True, desc_act=False, in_features=k, out_features=n,
        bias=False,
    ).cuda().eval()
    generator = torch.Generator(device="cuda").manual_seed(k * 17 + n)
    module.qweight.copy_(torch.randint(
        0, 2**32, module.qweight.shape, generator=generator, dtype=torch.int64, device="cuda"
    ).to(torch.int32))
    module.qzeros.fill_(0x77777777)
    module.scales.fill_(0.125)
    module.activation_global_scale.fill_(0.03125)
    module.post_init()

    expected = _expected_weight_both(module.qweight)
    actual = module._weight_both.T.contiguous().view(torch.uint8)
    assert torch.equal(actual, expected)


@_CUDA
@pytest.mark.skipif(getattr(torch, "float4_e2m1fn_x2", None) is None,
                    reason="NVFP4 dtype is unavailable")
def test_nvfp4_post_init_packing_peak_is_bounded(monkeypatch):
    monkeypatch.setattr(
        W4ANVFP4Linear, "validate", classmethod(lambda _cls, **kwargs: (True, None))
    )
    k = n = 4096
    module = W4ANVFP4Linear(
        bits=4, group_size=128, sym=True, desc_act=False, in_features=k, out_features=n,
        bias=False,
    ).cuda().eval()
    module.qweight.fill_(0x99999999 - 2**32)
    module.qzeros.fill_(0x77777777)
    module.scales.fill_(0.125)
    module.activation_global_scale.fill_(0.03125)
    peak = _peak_bytes(module.post_init)
    # The unfixed whole-layer conversion peaked at 360 MiB (21.5 B/weight).
    # Allow 16 MiB retained planes plus less than 28 MiB of digit scratch.
    assert peak < 44 * _MIB, f"NVFP4 post_init peaked at {peak / _MIB:.2f} MiB"


@_CUDA
def test_strided_fp8_weight_operand_matches_and_stays_bounded():
    k = n = 4096
    layer = W4AFP8Linear(
        bits=4, group_size=128, sym=True, desc_act=False, in_features=k, out_features=n,
        bias=False,
    ).cuda().eval()
    storage = torch.empty((k // 8, n + 16), device="cuda", dtype=torch.int32)
    qweight = storage[:, :n]
    qweight.fill_(0x99999999 - 2**32)
    layer.qweight = qweight
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.125)
    layer.post_init()
    assert not layer.qweight.is_contiguous()

    peak = _peak_bytes(layer.fp8_weight_operand)
    assert peak < 20 * _MIB, f"strided weight operand peaked at {peak / _MIB:.2f} MiB"

    contiguous = W4AFP8Linear(
        bits=4, group_size=128, sym=True, desc_act=False, in_features=k, out_features=n,
        bias=False,
    ).cuda().eval()
    contiguous.qweight.copy_(qweight)
    contiguous.qzeros.fill_(0x77777777)
    contiguous.scales.fill_(0.125)
    contiguous.post_init()
    assert torch.equal(
        layer.fp8_weight_operand().view(torch.uint8),
        contiguous.fp8_weight_operand().view(torch.uint8),
    )


@_CUDA
def test_e4m3_unpack_bounds_lane_scratch():
    from gptqmodel.nn_modules.qlinear import w4a_cuda

    if w4a_cuda.IS_ROCM:
        pytest.skip("E4M3 unpack requires NVIDIA CUDA")
    packed = torch.randint(-(2**31), 2**31, (512, 2048), dtype=torch.int32, device="cuda")[:, ::2]
    out = torch.empty((1024, 4096), dtype=torch.float8_e4m3fn, device="cuda").t()
    peak = _peak_bytes(lambda: w4a_cuda.unpack_int4_to_e4m3(packed, out))
    expected = _shift_unpack_reference(packed).float() - 8
    assert torch.equal(out.float(), expected)
    # The portable CUDA path needs only one reusable INT32 lane.
    assert peak <= packed.nbytes
