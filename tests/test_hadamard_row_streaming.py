# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Row-streamed Hadamard scratch bounds and bitwise parity."""

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.rotation import hadamard_utils as had
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live tensor storage allocated during one CPU call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self._peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _live(self):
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
        self._peak = max(self._peak, self._live())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _cpu_peak_extra_mib(fn, ignore=()):
    probe = _LiveBytesProbe(ignore)
    with probe, torch.inference_mode():
        fn()
    return probe._peak / MIB


def _cuda_peak_extra_mib(fn):
    with torch.inference_mode():
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    return (peak - baseline) / MIB


def _legacy_torch_hadamard(x, scale):
    """Full-plane widened butterfly replaced by the row-streamed path."""
    n = x.shape[-1]
    original_dtype = x.dtype
    compute_dtype = torch.float32 if original_dtype in (torch.float16, torch.bfloat16) else original_dtype
    if x.device.type == "cpu" and original_dtype in (torch.bfloat16, torch.float32):
        min_value, max_value = torch.aminmax(x)
        bound = torch.finfo(torch.float32).max / n
        if not (-bound <= min_value.item() and max_value.item() <= bound):
            compute_dtype = torch.float64
    work = torch.empty(x.shape, dtype=compute_dtype, device=x.device)
    work.copy_(x)
    rows = work.numel() // n
    had._inplace_walsh_butterfly(work.view(rows, n), rows, n, 1)
    scale_tensor = torch.as_tensor(scale, device=x.device, dtype=compute_dtype)
    work.mul_(scale_tensor)
    if compute_dtype == original_dtype:
        return work
    return work.to(original_dtype)


def _legacy_mixed(X, hadK, K, *, portable=False):
    """Full-plane mixed-width formulation replaced by row tiles."""
    n = X.shape[-1]
    scale = had._online_hadamard_scale(n, torch.get_default_dtype())
    transform = had._TorchHadamardTransform.hadamard_transform if portable else had._hadamard_with_grad
    if K == 1:
        return transform(X.contiguous(), scale)
    original = X.reshape(-1, K, n // K).contiguous()
    transformed = transform(original, scale)
    with torch.autocast(transformed.device.type, enabled=False):
        factor = hadK.to(transformed)
        result = factor @ transformed
        del transformed
        if X.dtype in (torch.float16, torch.bfloat16, torch.float32):
            if (
                X.device.type == "cuda"
                and torch.version.hip is None
                and not (torch.is_grad_enabled() and X.requires_grad)
            ):
                try:
                    from gptqmodel_torch.hadamard_cuda import repair_mixed_output
                except ImportError:
                    pass
                else:
                    repaired = repair_mixed_output(original, factor, result, scale)
                    if repaired is not None:
                        return repaired.reshape(X.shape)
            if X.device.type in ("cpu", "cuda"):
                result = had._repair_mixed_fallback(original, factor, result, scale)
    return result.reshape(X.shape)


def test_portable_cpu_peak_is_bounded():
    x = torch.randn(4096, 4096, dtype=torch.float16)
    peak = _cpu_peak_extra_mib(
        lambda: had._TorchHadamardTransform.hadamard_transform(x, 1 / 64),
        ignore=(x,),
    )
    assert peak <= 80.0, f"portable CPU Hadamard peak {peak:.1f} MiB exceeds 80 MiB"


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_portable_cuda_peak_is_bounded(dtype):
    x = torch.randn(4096, 4096, dtype=torch.float32).to(device="cuda", dtype=dtype)
    peak = _cuda_peak_extra_mib(lambda: had._TorchHadamardTransform.hadamard_transform(x, 1 / 64))
    assert peak <= 80.0, f"portable CUDA Hadamard peak {peak:.1f} MiB exceeds 80 MiB"


def test_mixed_cpu_peak_is_bounded():
    x = torch.randn(2048, 11008, dtype=torch.bfloat16)
    hadK, K = had.get_hadK(11008)
    peak = _cpu_peak_extra_mib(
        lambda: had.matmul_hadU_cuda(x, hadK, K, portable=True),
        ignore=(x,),
    )
    assert peak <= 80.0, f"mixed CPU Hadamard peak {peak:.1f} MiB exceeds 80 MiB"


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_mixed_cuda_peak_is_bounded():
    x = torch.randn(4096, 11008, dtype=torch.bfloat16, device="cuda")
    hadK, K = had.get_hadK(11008)
    peak = _cuda_peak_extra_mib(lambda: had.matmul_hadU_cuda(x, hadK, K))
    assert peak <= 150.0, f"mixed CUDA Hadamard peak {peak:.1f} MiB exceeds 150 MiB"


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_apply_exact_had_cuda_peak_is_bounded():
    linear = torch.nn.Linear(11008, 4096, bias=False, dtype=torch.float16, device="cuda")
    peak = _cuda_peak_extra_mib(lambda: had.apply_exact_had_to_linear(linear, had_dim=-1, output=False))
    assert peak <= 220.0, f"apply_exact_had CUDA peak {peak:.1f} MiB exceeds 220 MiB"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_portable_row_tiles_match_full_plane_bitwise(dtype):
    torch.manual_seed(61)
    x = torch.randn(4096, 4096, dtype=torch.float32).to(dtype)
    scale = 1 / 64
    actual = had._TorchHadamardTransform.hadamard_transform(x, scale)
    expected = _legacy_torch_hadamard(x, scale)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("device", "dtype", "rows", "width"),
    [
        ("cpu", torch.bfloat16, 2048, 11008),
        ("cpu", torch.float32, 1024, 11008),
        ("cpu", torch.float16, 2048, 11008),
        ("cuda", torch.float16, 4096, 11008),
        ("cuda", torch.bfloat16, 4096, 11008),
        ("cuda", torch.float32, 4096, 11008),
    ],
)
def test_mixed_row_tiles_match_full_plane_bitwise(device, dtype, rows, width):
    if device == "cuda" and not requires_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    torch.manual_seed(67 + rows)
    x = torch.randn(rows, width, dtype=torch.float32).to(device=device, dtype=dtype)
    hadK, K = had.get_hadK(width)
    portable = device == "cpu"
    actual = had.matmul_hadU_cuda(x, hadK, K, portable=portable)
    expected = _legacy_mixed(x, hadK, K, portable=portable)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed_non_contiguous_input_matches_full_plane(device):
    if device == "cuda" and not requires_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    torch.manual_seed(73)
    rows, width = 4096, 11008
    backing = torch.randn(width, rows, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    x = backing.T
    assert not x.is_contiguous()
    hadK, K = had.get_hadK(width)
    portable = device == "cpu"
    actual = had.matmul_hadU_cuda(x, hadK, K, portable=portable)
    expected = _legacy_mixed(x, hadK, K, portable=portable)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_mixed_overflow_repair_matches_full_plane_bitwise():
    width, rows = 11008, 4096
    factor, order = had.get_hadK(width)
    inner = width // order
    row = (factor[0].double() * 2.0**15).repeat_interleave(inner)
    x = row.to(device="cuda", dtype=torch.float16).unsqueeze(0).repeat(rows, 1)
    factor_cuda = factor.to(device="cuda", dtype=torch.float16)
    actual = had.matmul_hadU_cuda(x, factor_cuda, order)
    expected = _legacy_mixed(x, factor_cuda, order)
    assert not torch.isfinite(actual).all()
    assert torch.equal(actual, expected)
