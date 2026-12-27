# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Auto-GC must leave the calling thread's CUDA state untouched (#9609).

``MemTracker.free()`` can trigger a backend cache release from whichever
thread releases the tensor. That release used to call
``torch.cuda.set_device(target)`` and never restore the caller's thread-local
current device, so later ``torch.empty(device="cuda")`` calls on the same
thread allocated on the wrong GPU.
"""

import pytest
import torch

from gptqmodel.utils.memory import MemTracker, _run_backend_gc


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="two CUDA devices are required to observe the device change",
)


def test_auto_gc_restores_the_calling_thread_device():
    caller = 0
    target = 1
    torch.cuda.set_device(caller)
    stream_before = torch.cuda.current_stream(caller).cuda_stream
    tracker = MemTracker(auto_gc_bytes=1)
    # A tensor on another GPU is what routes this free through the target
    # device's cache release.
    tensor = torch.zeros(16, device=torch.device("cuda", target))
    try:
        tracker.free(tensor)

        assert tracker._gc_total_count == 1, "the public free path did not run auto-GC"
        assert torch.cuda.current_device() == caller, (
            "auto-GC left the calling thread pinned to the GC'd device"
        )
        assert torch.cuda.current_stream(caller).cuda_stream == stream_before
    finally:
        torch.cuda.set_device(caller)


def test_backend_gc_restores_the_device_when_empty_cache_raises(monkeypatch):
    caller = 0
    target = 1
    torch.cuda.set_device(caller)

    def fail():
        raise RuntimeError("simulated cache-release failure")

    monkeypatch.setattr(torch.cuda, "empty_cache", fail)
    try:
        assert _run_backend_gc(torch.device("cuda", target)) is False
        assert torch.cuda.current_device() == caller
    finally:
        torch.cuda.set_device(caller)
