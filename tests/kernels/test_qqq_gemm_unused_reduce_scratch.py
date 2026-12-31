# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""QQQ native GEMM skips its INT32 reduce buffer when `global_reduce` never runs.

`qqq_gemm.cu` only touches `C` inside `global_reduce`, which runs when an
output-column slice spans more than one threadblock.  For many prefill shapes
every threadblock owns whole column slices, so the per-call `M x N` INT32
buffer is pure transient scratch.  The native validator and the Python
allocator both size `C` to a one-row placeholder in that case.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear import qqq as qqq_module
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, QQQTorchLinear
from gptqmodel.utils.qqq import qqq_gemm, qqq_runtime_available, qqq_runtime_error
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024 * 1024


def _require_native_qqq():
    if not requires_nvidia_cuda():
        pytest.skip("NVIDIA CUDA required")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_runtime_available():
        pytest.skip(qqq_runtime_error() or "QQQ CUDA runtime unavailable")


def _cpu_module(in_features: int, out_features: int, group_size: int, monkeypatch):
    """Build a geometry-only module without probing the native runtime."""

    monkeypatch.setattr(QQQLinear, "cached_validate_once", classmethod(lambda cls: (True, None)))
    monkeypatch.setattr(QQQLinear, "validate_device", classmethod(lambda cls, device: None))
    monkeypatch.setattr(qqq_module, "qqq_runtime_available", lambda: True)
    return QQQLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
    )


def _build_pair(
    in_features: int,
    out_features: int,
    group_size: int,
    dtype: torch.dtype,
    seed: int = 20261231,
):
    """Build native and portable modules from the same checkpoint weights."""

    torch.manual_seed(seed)
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight.normal_(0, 0.03)
    native = QQQLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
    )
    portable = QQQTorchLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
    )
    if group_size == in_features or group_size == -1:
        scales = torch.rand(out_features, 1, dtype=torch.float16) * 0.02 + 0.01
        native.pack(linear, scales)
        portable.pack(linear, scales)
    else:
        groups = in_features // group_size
        scales = torch.rand(out_features, groups, dtype=torch.float16) * 0.02 + 0.01
        channels = torch.rand(out_features, dtype=torch.float32) * 0.002 + 0.001
        native.pack(linear, scales, channels)
        portable.pack(linear, scales, channels)
    native.post_init()
    portable.post_init()
    return native, portable


@pytest.mark.parametrize(
    ("rows", "in_features", "out_features", "group_size", "max_par", "sms", "expected"),
    [
        # Decode and mid-size prefill split column slices on a 128-SM GPU.
        (1, 4096, 14336, 128, 16, 128, True),
        (16, 4096, 14336, 128, 16, 128, True),
        (64, 4096, 14336, 128, 16, 128, True),
        (512, 4096, 14336, 128, 16, 128, True),
        # Large prefill gives every block whole columns on 128 SMs.
        (1024, 4096, 14336, 128, 16, 128, False),
        (2048, 4096, 14336, 128, 16, 128, False),
        (1024, 4096, 4096, 128, 16, 128, False),
        # Same shapes on a 170-SM GPU split the slices again.
        (1024, 4096, 11008, 128, 16, 170, True),
        (1024, 4096, 14336, 128, 16, 170, True),
        # A single k tile can never span two threadblocks.
        (128, 128, 128, 128, 16, 170, False),
        (1024, 64, 2048, -1, 16, 170, False),
        # Cross-device skip cell shared by 128-SM and 170-SM GPUs.
        (1024, 256, 2048, 128, 16, 170, False),
        # Invalid max_par must stay on the conservative path.
        (1024, 4096, 4096, 128, 0, 128, True),
    ],
)
def test_qqq_uses_global_reduce_geometry(rows, in_features, out_features, group_size, max_par, sms, expected):
    """The allocator and validator agree on when `C` is unreachable."""

    uses_global_reduce = getattr(qqq_module, "_qqq_uses_global_reduce", None)
    assert uses_global_reduce is not None, "geometry helper is missing"
    assert uses_global_reduce(rows, in_features, out_features, group_size, max_par, sms) is expected


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="NVIDIA CUDA required")
def test_reduce_scratch_placeholder_matches_launch_geometry(monkeypatch):
    """Prefill allocates one placeholder row; a split launch keeps live rows."""

    module = _cpu_module(4096, 4096, 128, monkeypatch)
    device = torch.device("cuda", torch.cuda.current_device())

    monkeypatch.setattr(qqq_module, "_cuda_multi_processor_count", lambda index: 128)
    # 256 rows split a column slice on 128 SMs; 1024 rows do not.
    assert module._reduce_scratch(device, rows=256).shape == (256, 4096)
    assert module._reduce_scratch(device, rows=1024).shape == (1, 4096)

    monkeypatch.setattr(qqq_module, "_cuda_multi_processor_count", lambda index: 170)
    assert module._reduce_scratch(device, rows=1024).shape == (1024, 4096)

    # The decode path is intentionally untouched even when a small K cannot
    # split a column slice: it never pays for the geometry check.
    small_k = _cpu_module(128, 128, 128, monkeypatch)
    assert small_k._reduce_scratch(device, rows=16).shape == (16, 128)
    # The prefill path starts at M > 64 and can still skip a full buffer.
    tiny_k = _cpu_module(64, 2048, -1, monkeypatch)
    assert tiny_k._reduce_scratch(device, rows=65).shape == (1, 2048)


@pytest.mark.cuda
def test_native_gemm_one_row_placeholder_matches_full_scratch_and_oracle():
    """The placeholder path is bitwise equal to full `C` and matches Torch."""

    _require_native_qqq()
    in_features, out_features, group_size = 64, 2048, -1
    rows = 1024
    native, portable = _build_pair(in_features, out_features, group_size, torch.bfloat16)
    native = native.cuda().eval()
    portable = portable.eval()

    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda")
    assert native._reduce_scratch(x.device, rows=rows).shape == (1, out_features)

    with torch.inference_mode():
        actual = native(x).cpu()
        expected = portable(x.cpu())

        quant_a, s1 = native.dynamic_quant(x)
        s1 = s1.reshape(rows, 1)
        minimal_c = torch.full((1, out_features), 0x5A5A5A5A, dtype=torch.int32, device="cuda")
        full_c = torch.empty(native.max_par * 64, out_features, dtype=torch.int32, device="cuda")
        minimal_out = torch.empty(rows, out_features, dtype=x.dtype, device="cuda")
        full_out = torch.empty_like(minimal_out)
        qqq_gemm(
            quant_a,
            native.B,
            minimal_c,
            minimal_out,
            s1,
            native.s_channel,
            native.s_group,
            native._split_k_locks(x.device),
            max_par=native.max_par,
        )
        qqq_gemm(
            quant_a,
            native.B,
            full_c,
            full_out,
            s1,
            native.s_channel,
            native.s_group,
            native._split_k_locks(x.device),
            max_par=native.max_par,
        )
        minimal_out = minimal_out.cpu()
    torch.cuda.synchronize()

    assert (minimal_c == 0x5A5A5A5A).all()
    assert torch.equal(minimal_out, full_out.cpu())
    assert torch.equal(actual, minimal_out)
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)
    relative = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
    assert relative < 1e-2, f"native QQQ diverged from QQQ_TORCH (rel={relative:.3e})"


@pytest.mark.cuda
def test_native_gemm_rejects_empty_placeholder_buffer():
    """A no-reduce launch still needs one valid row, not a zero-size buffer."""

    _require_native_qqq()
    in_features, out_features, rows = 64, 2048, 1024
    native, _ = _build_pair(in_features, out_features, -1, torch.bfloat16)
    native = native.cuda().eval()
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        quant_a, s1 = native.dynamic_quant(x)
        s1 = s1.reshape(rows, 1)
        out = torch.empty(rows, out_features, dtype=x.dtype, device="cuda")
        empty_c = torch.empty(0, out_features, dtype=torch.int32, device="cuda")
        with pytest.raises(RuntimeError, match="C must have shape"):
            qqq_gemm(
                quant_a,
                native.B,
                empty_c,
                out,
                s1,
                native.s_channel,
                native.s_group,
                native._split_k_locks(x.device),
                max_par=native.max_par,
            )


@pytest.mark.cuda
def test_native_prefill_peak_omits_unused_reduce_buffer():
    """A no-reduce prefill must not allocate the full `M x N` INT32 buffer."""

    _require_native_qqq()
    in_features, out_features, rows = 64, 2048, 1024
    native, _ = _build_pair(in_features, out_features, -1, torch.bfloat16)
    native = native.cuda().eval()
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda")

    with torch.inference_mode():
        native(x)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = native(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
    del out

    # The full `C` buffer would add 1024 * 2048 * 4 = 8 MiB.  The output is
    # 4 MiB and the INT8 codes are 64 KiB.
    assert peak < 6 * MIB, f"transient peak {peak / MIB:.2f} MiB includes an unused reduce buffer"
