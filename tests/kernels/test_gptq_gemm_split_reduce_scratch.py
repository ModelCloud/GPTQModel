# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ small-M split-K reduction scratch.

The split-K path used to allocate an FP32 ``(M, N)`` reduction plane between
the FP32 partial buffer and the visible output.  The reduce kernel now writes
the requested output dtype directly, so peak transient storage is the partial
buffer plus the visible output only.
"""

from __future__ import annotations

import pytest
import torch


pytest.importorskip("triton")

import gptqmodel.nn_modules.triton_utils.gptq_gemm as _gptq_gemm_mod
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils import arch


gptq_gemm = _gptq_gemm_mod.gptq_gemm
split_k_for = _gptq_gemm_mod.split_k_for


TOL = 2e-3
KIB = 1024


def _is_ada_host() -> bool:
    return torch.cuda.is_available() and torch.version.hip is None and arch.is_ada(0)


requires_ada = pytest.mark.skipif(not _is_ada_host(), reason="Ada (SM 8.9) CUDA GPU required")


@pytest.fixture(autouse=True)
def _arch_cache():
    arch.clear_arch_cache()
    yield
    arch.clear_arch_cache()


def _make_module(in_features, out_features, dtype, bits=4, group_size=128, desc_act=False):
    module = (
        TorchLinear(
            bits=bits,
            group_size=group_size,
            sym=True,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            pack_dtype=torch.int32,
            bias=False,
            format=FORMAT.GPTQ_V2,
            register_buffers=True,
        )
        .to(device="cuda", dtype=dtype)
        .eval()
    )
    module.optimize = lambda *args, **kwargs: None
    module.qzero_format(format=2)
    with torch.no_grad():
        module.qweight.copy_(torch.randint(-(2**31), 2**31, module.qweight.shape, device="cuda", dtype=torch.int32))
        module.qzeros.copy_(torch.randint(-(2**31), 2**31, module.qzeros.shape, device="cuda", dtype=torch.int32))
        module.scales.uniform_(0.001, 0.02)
        if desc_act:
            module.g_idx.copy_(module.g_idx[torch.randperm(in_features, device="cuda")])
            module.g_idx[0] = -1
    module.post_init()
    return module


def _decoded_weights(module):
    """Independent Torch decode of the packed GPTQ words."""

    pack_factor = 32 // module.bits
    maxq = (1 << module.bits) - 1
    group_index = module.g_idx.to(torch.int64)
    shifts = torch.arange(pack_factor, device=module.qweight.device, dtype=torch.int64) * module.bits
    codes = (module.qweight.to(torch.int64).unsqueeze(1) >> shifts[None, :, None]) & maxq
    codes = codes.reshape(module.in_features, module.out_features)
    zeros = (module.qzeros.to(torch.int64).unsqueeze(-1) >> shifts[None, None, :]) & maxq
    zeros = zeros.reshape(module.scales.shape[0], module.out_features)
    return (codes - zeros[group_index]).float() * module.scales[group_index].float()


def _oracle_fp64(x, module):
    return x.double() @ _decoded_weights(module).to(x.dtype).double()


def _dense_weight_candidates(module):
    shape = (module.in_features, module.out_features)
    found = []
    for name, value in vars(module).items():
        if not torch.is_tensor(value) or not value.is_floating_point():
            continue
        if value.dim() == 2 and tuple(value.shape) in (shape, (shape[1], shape[0])):
            found.append(f"{name}{tuple(value.shape)}")
    for name, value in module.named_buffers():
        if value.is_floating_point() and value.dim() == 2 and tuple(value.shape) in (shape, (shape[1], shape[0])):
            found.append(f"buffer:{name}{tuple(value.shape)}")
    return found


def _peak_bytes(fn, *, warmups=2):
    with torch.inference_mode():
        for _ in range(warmups):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak


@requires_ada
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [16, 64])
@pytest.mark.parametrize("out_dtype", [None, torch.float32])
def test_split_k_peak_does_not_allocate_fp32_reduction_plane(
    dtype,
    m,
    out_dtype,
):
    in_features, out_features = 4096, 11008
    module = _make_module(in_features, out_features, dtype)
    x = torch.randn(m, in_features, device="cuda", dtype=dtype)
    split_k = split_k_for(m, in_features)
    assert split_k > 1

    def run():
        return gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=out_dtype,
            bits=4,
            uniform_group=module._gptq_gemm_uniform_group,
        )

    peak = _peak_bytes(run)

    output_dtype = dtype if out_dtype is None else out_dtype
    partial_bytes = split_k * m * out_features * torch.float32.itemsize
    output_bytes = m * out_features * output_dtype.itemsize
    # The old path held the partials, an FP32 (M, N) sum plane and the cast
    # output together.  Allow allocator/launch metadata noise but stay well
    # below that FP32 plane, which is at least 688 KiB at this shape.
    limit = partial_bytes + output_bytes + 256 * KIB
    assert peak <= limit, (
        f"split-K peak {peak / KIB:.0f} KiB exceeds {limit / KIB:.0f} KiB "
        f"(partials {partial_bytes / KIB:.0f} KiB + output {output_bytes / KIB:.0f} KiB)"
    )


@requires_ada
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gated_fallback_releases_partials_before_cast(dtype):
    in_features, out_features, m = 4096, 4096, 16
    module = _make_module(in_features, out_features, dtype)
    x = torch.randn(m, in_features, device="cuda", dtype=dtype)
    split_k = split_k_for(m, in_features)
    assert split_k == 8

    def run():
        return gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=None,
            bits=4,
            uniform_group=module._gptq_gemm_uniform_group,
        )

    peak = _peak_bytes(run)
    partial_bytes = split_k * m * out_features * torch.float32.itemsize
    sum_bytes = m * out_features * torch.float32.itemsize
    # The base path also kept the activation-dtype cast plane (128 KiB here).
    limit = partial_bytes + sum_bytes + 64 * KIB
    assert peak <= limit, (
        f"fallback peak {peak / KIB:.0f} KiB exceeds {limit / KIB:.0f} KiB "
        f"(partials {partial_bytes / KIB:.0f} KiB + FP32 sum {sum_bytes / KIB:.0f} Kib)"
    )


_ORACLE_CASES = [
    (4096, 1040, 128, False, 4),
    (4096, 1040, 128, True, 4),
    (4096, 4096, 128, False, 4),
    (1024, 1024, 128, False, 4),
    (1024, 8192, 128, False, 4),
    (2048, 1024, 128, False, 8),
    (2048, 1024, 128, True, 2),
]


@requires_ada
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("in_features,out_features,group_size,desc_act,bits", _ORACLE_CASES)
@pytest.mark.parametrize("m", [2, 16, 32, 64])
def test_split_k_reduce_matches_oracle_and_is_deterministic(
    dtype,
    in_features,
    out_features,
    group_size,
    desc_act,
    bits,
    m,
):
    torch.manual_seed(4216)
    module = _make_module(
        in_features,
        out_features,
        dtype,
        bits=bits,
        group_size=group_size,
        desc_act=desc_act,
    )
    x = torch.randn(m, in_features, device="cuda", dtype=dtype)
    assert split_k_for(m, in_features) > 1

    with torch.inference_mode():
        accumulation = _oracle_fp64(x, module)
        raw = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=torch.float32,
            bits=bits,
            uniform_group=module._gptq_gemm_uniform_group,
        )
        visible = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=None,
            bits=bits,
            uniform_group=module._gptq_gemm_uniform_group,
        )
        again = gptq_gemm(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=None,
            bits=bits,
            uniform_group=module._gptq_gemm_uniform_group,
        )

    assert visible.dtype == dtype
    assert torch.equal(visible, raw.to(dtype))
    assert torch.equal(visible, again), "split-K reduction is not deterministic"
    drift = (raw.double() - accumulation).abs()
    torch.testing.assert_close(raw, accumulation.float(), rtol=TOL, atol=TOL)
    limit = 1e-3 + 1e-5 * accumulation.abs().max().item()
    assert drift.max().item() <= limit, f"FP32 accumulation drift {drift.max().item():.3e} exceeds {limit:.3e}"
    assert _dense_weight_candidates(module) == []


@pytest.mark.parametrize(
    ("output_dtype", "split_k", "m", "out_features", "expected"),
    [
        (torch.float16, 8, 2, 4096, False),
        (torch.float16, 8, 16, 4096, False),
        (torch.float16, 8, 31, 4096, False),
        (torch.float16, 8, 32, 4096, True),
        (torch.float16, 8, 64, 4096, True),
        (torch.float16, 8, 2, 8192, True),
        (torch.float16, 8, 64, 4095, False),
        (torch.float32, 8, 64, 11008, False),
        (torch.float64, 8, 64, 11008, True),
        (torch.float32, 4, 64, 4096, False),
        (torch.float64, 4, 64, 4096, True),
        (torch.float32, 2, 2, 8192, False),
        (torch.float16, 4, 64, 4096, True),
    ],
)
def test_split_reduce_eligibility(
    output_dtype,
    split_k,
    m,
    out_features,
    expected,
):
    eligibility = getattr(_gptq_gemm_mod, "_split_reduce_eligible", None)
    if eligibility is None:
        pytest.skip("split-reduce dispatch helper is absent on the base tree")
    assert eligibility(output_dtype, split_k, m, out_features) is expected
