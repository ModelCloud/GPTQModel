# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise dense GB10 host copies, including the EXL3 solver fallbacks."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize
from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import block_ldl, finalize_capture_H
from gptqmodel.utils.p2p import copy_tensor_to, safe_module_to, safe_move_to


class PinnedD2HOnly(TorchDispatchMode):
    """Observe the destination before ATen can enter a pageable CUDA copy."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten._to_copy.default and args[0].is_cuda:
            if getattr(kwargs.get("device"), "type", None) == "cpu":
                # ATen can select pinned storage implicitly for nonblocking
                # D2H. Inspect that result when the allocation is implicit.
                if kwargs.get("non_blocking"):
                    result = func(*args, **kwargs)
                    assert result.is_pinned(), "pageable nonblocking CUDA to CPU allocation"
                    return result
                assert kwargs.get("pin_memory"), "pageable CUDA to CPU allocation"
        if func == torch.ops.aten.copy_.default:
            dst, src = args[:2]
            if src.is_cuda and dst.device.type == "cpu":
                assert dst.is_pinned(), "pageable CUDA to CPU destination"
        return func(*args, **kwargs)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")


@pytest.fixture
def gb10(monkeypatch):
    # Exercise the routing policy on every CUDA runner.
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA GB10")


@pytest.mark.parametrize("fail_solver", [None, "cholesky", "inv"])
def test_block_ldl_host_copy(gb10, monkeypatch, fail_solver):
    generator = torch.Generator().manual_seed(0)
    basis = torch.randn(64, 64, generator=generator)
    hessian = basis @ basis.T + torch.eye(64) * 0.5
    gpu = hessian.cuda()
    failures = []
    if fail_solver:
        real_dispatch = quantize.linalg_dispatch

        def fail_on_gpu(name, *args, **kwargs):
            tensor = args[0] if args else None
            if name == fail_solver and tensor is not None and tensor.is_cuda:
                failures.append(name)
                raise torch.OutOfMemoryError("out of memory")
            return real_dispatch(name, *args, **kwargs)

        monkeypatch.setattr(quantize, "linalg_dispatch", fail_on_gpu)

    with PinnedD2HOnly():
        factor, host = block_ldl(gpu, 16, False)
    assert failures == ([fail_solver] if fail_solver else [])
    assert torch.equal(hessian, host)
    assert factor.is_cuda and torch.isfinite(factor).all()


def test_finalize_uncalibrated_hessian(gb10):
    data = {"H": torch.eye(128, device="cuda"), "count": 0, "finalized": False}
    with PinnedD2HOnly():
        fallback, host, factor, _, diag = finalize_capture_H(data, {}, False)
    assert fallback and factor is None and host is data["H"]
    torch.testing.assert_close(host, torch.eye(128) * 1.025)
    torch.testing.assert_close(diag.cpu(), torch.full((128,), 1.025))


def test_shared_transfer_entry_points(gb10):
    base = torch.arange(35, dtype=torch.float32).reshape(5, 7).T
    gpu = base.cuda().requires_grad_()
    dst = torch.empty_like(base)
    module = torch.nn.Linear(5, 7, bias=False)
    module.weight = torch.nn.Parameter(gpu.detach())
    with PinnedD2HOnly():
        host = safe_move_to(gpu, "cpu", dtype=torch.float64)
        async_host = safe_move_to(gpu.detach(), "cpu", non_blocking=True)
        assert copy_tensor_to(dst, gpu.detach()) is dst
        safe_module_to(module, "cpu")
    for result in (dst, host, async_host, module.weight):
        torch.testing.assert_close(result, base.to(result.dtype))
        assert result.stride() == base.stride() and not result.is_pinned()
    host.sum().backward()
    torch.testing.assert_close(gpu.grad, torch.ones_like(gpu))


@pytest.mark.parametrize("recover", [False, True])
def test_pinned_allocation_failure(gb10, monkeypatch, recover):
    gpu = torch.arange(129, device="cuda")
    original = torch.empty
    attempts = []

    def limited(size, *args, **kwargs):
        if kwargs.get("pin_memory"):
            attempts.append(size)
            if not recover or size > 64:
                raise torch.OutOfMemoryError("test pinned allocation failure")
        return original(size, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", limited)
    with PinnedD2HOnly():
        if recover:
            host = safe_move_to(gpu, "cpu")
            assert torch.equal(host, torch.arange(129))
        else:
            with pytest.raises(RuntimeError, match="pinned"):
                safe_move_to(gpu, "cpu")
    assert len(attempts) >= 2


def test_other_gpu_uses_native_host_copy(monkeypatch):
    from gptqmodel_torch import host as host_impl

    seen = []

    def device_name(device):
        seen.append(device)
        return "NVIDIA GeForce RTX 4090"

    def unexpected(*args, **kwargs):
        pytest.fail("an unaffected GPU entered GB10 staging")

    monkeypatch.setattr(torch.cuda, "get_device_name", device_name)
    monkeypatch.setattr(host_impl, "to_cpu_pinned_staged", unexpected)
    gpu = torch.arange(12, device="cuda")
    assert torch.equal(safe_move_to(gpu, "cpu"), torch.arange(12))
    assert seen == [gpu.device]


def test_reused_buffer_respects_current_stream(gb10):
    from gptqmodel.utils.host import to_cpu_pinned_staged

    staging = {}
    streams = {}
    expected = torch.arange(119).reshape(7, 17)
    for stream in (torch.cuda.Stream(), torch.cuda.Stream()):
        with torch.cuda.stream(stream), PinnedD2HOnly():
            src = (expected.cuda() + 1).T
            result = to_cpu_pinned_staged(src, staging=staging, streams=streams, chunk_bytes=72)
        assert streams[src.device] == stream
        assert result.stride() == src.stride()
        assert torch.equal(result, (expected + 1).T)
        assert not result.is_pinned()


def test_offload_and_placement_round_trip(gb10, tmp_path):
    from gptqmodel.weight_loader.device import send_to_device
    from gptqmodel.weight_loader.store import OffloadedWeightsLoader, offload_state_dict
    from gptqmodel.weight_loader.tensors import set_module_tensor_to_device

    expected = torch.arange(15, dtype=torch.float32).reshape(3, 5).T
    gpu = expected.cuda()
    module = torch.nn.Module()
    module.register_buffer("weight", gpu)
    with PinnedD2HOnly():
        nested = send_to_device({"weight": gpu}, "cpu:0")
        set_module_tensor_to_device(module, "weight", "cpu")
        offload_state_dict(str(tmp_path), {"weight": gpu})
    assert torch.equal(nested["weight"], expected)
    assert torch.equal(module.weight, expected)
    assert torch.equal(OffloadedWeightsLoader(save_folder=str(tmp_path))["weight"], expected)
