# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel's offload hooks never flush the device cache.

Accelerate's ``AlignDevicesHook`` moved tensors with ``clear_cache=True``,
which emptied the accelerator cache on every offloaded forward; that is unsafe
and slow while GPT-QModel drives offloaded modules from several threads.
GPT-QModel no longer uses Accelerate: its own ``gptqmodel.weight_loader`` hooks
move tensors without ever calling ``clear_device_cache``.
"""

import torch
from torch import nn

import gptqmodel.weight_loader as weight_loader
import gptqmodel.weight_loader.device as wl_device
import gptqmodel.weight_loader.hooks as wl_hooks
from gptqmodel.weight_loader import (
    AlignDevicesHook,
    SequentialHook,
    attach_align_device_hook,
    cpu_offload_with_hook,
    disk_offload,
    remove_hook_from_submodules,
)


def _forbid_cache_flush(monkeypatch):
    calls = []

    def recorder(*args, **kwargs):
        calls.append((args, kwargs))

    # Every name the package could reach the flush through.
    monkeypatch.setattr(wl_device, "clear_device_cache", recorder)
    monkeypatch.setattr(weight_loader, "clear_device_cache", recorder)
    for backend_name in ("cuda", "xpu", "mps", "npu"):
        backend = getattr(torch, backend_name, None)
        if backend is not None and hasattr(backend, "empty_cache"):
            monkeypatch.setattr(backend, "empty_cache", recorder)
    return calls


def _record_moves(monkeypatch):
    calls = []
    original = wl_hooks.set_module_tensor_to_device

    def recorder(module, name, device, *args, **kwargs):
        calls.append(name)
        return original(module, name, device, *args, **kwargs)

    monkeypatch.setattr(wl_hooks, "set_module_tensor_to_device", recorder)
    return calls


def _tiny():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3)).eval()


def test_set_module_tensor_to_device_has_no_cache_flush_switch():
    import inspect

    assert "clear_cache" not in inspect.signature(weight_loader.set_module_tensor_to_device).parameters


def test_offload_hook_moves_every_tensor_without_clearing_the_cache(monkeypatch):
    flushes = _forbid_cache_flush(monkeypatch)
    moves = _record_moves(monkeypatch)
    model = _tiny()
    x = torch.randn(2, 4)
    reference = model(x)

    attach_align_device_hook(model, execution_device=torch.device("cpu"), offload=True)
    assert model[0].weight.device.type == "meta"
    assert torch.equal(model(x), reference)
    remove_hook_from_submodules(model)
    assert model[0].weight.device.type == "cpu"
    assert torch.equal(model(x), reference)

    # init (to meta), pre_forward (onload), post_forward (to meta) and detach
    # (restore) all moved tensors, and none flushed the device cache.
    assert len(moves) >= 4 * 4
    assert not flushes


def test_disk_offload_uses_the_weight_loader_hook(tmp_path, monkeypatch):
    flushes = _forbid_cache_flush(monkeypatch)
    model = _tiny()
    x = torch.randn(2, 4)
    reference = model(x)

    disk_offload(model, str(tmp_path), execution_device=torch.device("cpu"), offload_buffers=True)
    hooks = [m._hf_hook for m in model.modules() if hasattr(m, "_hf_hook")]
    flat = [inner for hook in hooks for inner in (hook.hooks if isinstance(hook, SequentialHook) else (hook,))]
    assert flat and all(type(hook) is AlignDevicesHook for hook in flat)
    assert torch.equal(model(x), reference)
    assert not flushes


def test_cpu_offload_chain_never_flushes(monkeypatch):
    flushes = _forbid_cache_flush(monkeypatch)
    first, second = nn.Linear(4, 4), nn.Linear(4, 4)
    _, hook_first = cpu_offload_with_hook(first, execution_device="cpu")
    _, hook_second = cpu_offload_with_hook(second, execution_device="cpu", prev_module_hook=hook_first)
    second(first(torch.randn(1, 4)))
    hook_second.offload()
    assert not flushes
