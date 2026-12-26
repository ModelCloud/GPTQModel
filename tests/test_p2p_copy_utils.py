# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""GIL-safe peer-copy helpers built on top of ``gptqmodel.utils.p2p``.

The fast path deliberately avoids ``torch.cuda.comm.*``: on free-threaded
``PYTHON_GIL=0`` builds ``broadcast_coalesced`` has hung and returned torn
copies on both ROCm and CUDA. These tests cover the replacement, the module
and nested-input moves that use it, and the one-time degraded warning.
"""

import gc
import os
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path

import pytest
import torch

from gptqmodel.utils import p2p as p2p_mod
from gptqmodel.utils.looper_helpers import move_module_to_device, move_nested_to_device
from gptqmodel.utils.p2p import (
    P2P_NOT_APPLICABLE,
    broadcast_module_to_device,
    clear_p2p_cache,
    enable_peer_access,
    p2p_all_enabled,
    p2p_move_nested,
    peer_copy_batch,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP required")


class _RecordingLog:
    def __init__(self):
        self.warnings = []
        self.infos = []
        self.debugs = []

    def warning(self, message, *args, **kwargs):
        self.warnings.append((message, args))

    def warn(self, message, *args, **kwargs):
        self.warnings.append((message, args))

    def info(self, message, *args, **kwargs):
        self.infos.append((message, args))

    def debug(self, message, *args, **kwargs):
        self.debugs.append((message, args))


@pytest.fixture(autouse=True)
def reset_p2p_state(monkeypatch):
    previous = p2p_mod.get_p2p_config()
    p2p_mod.configure_p2p(None)
    clear_p2p_cache()
    monkeypatch.setattr(p2p_mod, "_WARNED_DEGRADED", False)
    recorder = _RecordingLog()
    monkeypatch.setattr(p2p_mod, "log", recorder)
    yield recorder
    p2p_mod.configure_p2p(previous)
    clear_p2p_cache()


def _require_two_gpus():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 CUDA devices")


def _require_p2p(src=0, dst=1):
    _require_two_gpus()
    if p2p_mod._raw_peer_copy_unsafe():
        pytest.skip("raw peer copies are unsafe with this allocator")
    status = enable_peer_access([src, dst])
    if not status.can_copy(src, dst):
        pytest.skip("P2P is not enabled on this host for %s->%s" % (src, dst))
    return status


def _require_p2p_both_ways(src=0, dst=1):
    status = _require_p2p(src, dst)
    if not status.can_copy(dst, src):
        pytest.skip("P2P is not enabled on this host for %s->%s" % (dst, src))
    return status


def _require_nested_p2p():
    if p2p_mod._rocm_nested_peer_disabled():
        pytest.skip("nested VMM peer copies are disabled on ROCm")


def test_p2p_all_enabled_matches_status():
    _require_p2p_both_ways()
    assert p2p_all_enabled([0, 1]) is True


def test_degraded_p2p_warns_once_with_actionable_reason(monkeypatch, reset_p2p_state):
    _require_two_gpus()
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda src, dst: False)

    first = enable_peer_access([0, 1])
    second = enable_peer_access([0, 1])

    assert first.can_copy(0, 1) is False
    assert second.can_copy(0, 1) is False
    assert len(reset_p2p_state.warnings) == 1

    message, args = reset_p2p_state.warnings[0]
    rendered = message % args
    assert "motherboard compatibility" in rendered
    assert "BIOS compatibility" in rendered
    assert "hardware compatibility" in rendered
    assert "speed may be sub-optimal" in rendered


def test_concurrent_degraded_probe_warns_once(monkeypatch, reset_p2p_state):
    _require_two_gpus()
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda src, dst: False)

    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(lambda _: enable_peer_access([0, 1]), range(32)))

    assert all(status.can_copy(0, 1) is False for status in statuses)
    assert len(reset_p2p_state.warnings) == 1


def test_peer_copy_batch_roundtrip():
    _require_p2p(0, 1)

    sources = [torch.randn(1024, 1024, device="cuda:0") for _ in range(3)]
    targets = [torch.empty_like(source, device="cuda:1") for source in sources]

    assert peer_copy_batch(sources, targets) is True
    torch.cuda.current_stream(1).synchronize()
    for source, target in zip(sources, targets):
        torch.testing.assert_close(source.cpu(), target.cpu(), rtol=0, atol=0)


def test_peer_copy_batch_rejects_heterogeneous_groups():
    _require_two_gpus()
    first = torch.randn(8, device="cuda:0")
    second = torch.randn(8, device="cuda:1")
    targets = [
        torch.empty_like(first, device="cuda:1"),
        torch.empty_like(first, device="cuda:1"),
    ]
    assert peer_copy_batch([first, second], targets) is False
    assert peer_copy_batch([], []) is False


def test_peer_copy_batch_rejects_non_contiguous():
    _require_p2p(0, 1)

    source = torch.randn(64, 64, device="cuda:0").t()
    target = torch.empty(64, 64, device="cuda:1")
    assert not source.is_contiguous()
    assert peer_copy_batch([source], [target]) is False


def test_move_module_to_device_roundtrip():
    _require_p2p(0, 1)

    module = torch.nn.Linear(16, 8).to("cuda:0")
    expected_weight = module.weight.detach().clone()
    expected_bias = module.bias.detach().clone()

    move_module_to_device(module, torch.device("cuda:1"))

    assert module.weight.device == torch.device("cuda:1")
    assert module.bias.device == torch.device("cuda:1")
    assert module.weight.requires_grad is True
    assert module.bias.requires_grad is True
    torch.testing.assert_close(module.weight, expected_weight.to("cuda:1"))
    torch.testing.assert_close(module.bias, expected_bias.to("cuda:1"))


def test_broadcast_module_to_device_rejects_non_contiguous():
    _require_p2p(0, 1)

    module = torch.nn.Linear(16, 8).to("cuda:0")
    module.weight = torch.nn.Parameter(module.weight.data.t())
    assert not module.weight.is_contiguous()

    # The peer-copy path moves raw storage, so it must refuse instead of
    # silently transposing the weights.
    assert broadcast_module_to_device(module, torch.device("cuda:1")) is False
    assert module.weight.device == torch.device("cuda:0")


def test_module_move_is_visible_from_another_stream():
    _require_p2p(0, 1)

    module = torch.nn.Linear(256, 128).to("cuda:0")
    expected = module.weight.detach().clone()
    assert broadcast_module_to_device(module, torch.device("cuda:1")) is True

    other = torch.cuda.Stream(device=1)
    with torch.cuda.stream(other):
        observed = float(module.weight.sum().item())
    assert observed == pytest.approx(float(expected.sum().item()), rel=1e-5)


def test_p2p_move_nested_is_ordered_on_destination_stream():
    """A read on the destination device must see the copy without a sync.

    HIP binds a stream to the *current* device's context. Issuing the peer copy
    while the source device was current placed the work on the source queue, so
    the destination stream -- and therefore ``Tensor.cpu()`` -- never waited for
    it. The first, smallest leaf was then reliably read as uninitialised
    memory. ``torch.cuda.synchronize(target)`` did not fix it; synchronising the
    source did, which is what pinned the copy to the wrong queue.
    """
    _require_nested_p2p()
    _require_p2p(0, 1)

    for _ in range(5):
        values = {
            "ids": torch.arange(8 * 512, device="cuda:0").reshape(8, 512) % 32000,
            "hidden": [torch.full((256, 256), float(i), device="cuda:0") for i in range(4)],
        }
        moved = p2p_move_nested(values, torch.device("cuda:1"))

        assert moved is not P2P_NOT_APPLICABLE
        # Deliberately no synchronize(): the destination stream is already ordered.
        assert torch.equal(moved["ids"].cpu(), values["ids"].cpu())
        for observed, expected in zip(moved["hidden"], values["hidden"]):
            assert torch.equal(observed.cpu(), expected.cpu())


def _small_leaves(count: int = 5):
    """Leaves in the peer-copy win region: 256 KiB each, comfortably over 1 MiB."""
    return [torch.randn(256, 256, device="cuda:0") for _ in range(count)]


def test_p2p_move_nested_coalesces_multiple_tensors():
    _require_nested_p2p()
    _require_p2p(0, 1)

    values = _small_leaves()
    moved = p2p_move_nested(values, torch.device("cuda:1"))

    assert moved is not P2P_NOT_APPLICABLE
    for observed, expected in zip(moved, values):
        assert observed.device == torch.device("cuda:1")
        torch.testing.assert_close(observed.cpu(), expected.cpu())


def test_p2p_move_nested_skips_non_contiguous():
    _require_p2p(0, 1)

    base = torch.randn(256, 256, device="cuda:0")
    values = _small_leaves(4) + [base.t()]
    assert not values[-1].is_contiguous()
    assert p2p_move_nested(values, torch.device("cuda:1")) is P2P_NOT_APPLICABLE


def test_p2p_move_nested_falls_back_when_rocm_nested_is_disabled(monkeypatch):
    """ROCm disables the small VMM batch shape that can fault the GPU."""

    monkeypatch.setattr(torch.version, "hip", "test")
    p2p_mod.configure_p2p(p2p_mod.P2PConfig(use_rocm_nested_peer_copy=False))
    values = _small_leaves()
    assert p2p_move_nested(values, torch.device("cuda:1")) is P2P_NOT_APPLICABLE


def test_p2p_move_nested_skips_autograd():
    _require_p2p(0, 1)

    values = [
        torch.randn(256, 256, device="cuda:0", requires_grad=True) for _ in range(5)
    ]
    assert p2p_move_nested(values, torch.device("cuda:1")) is P2P_NOT_APPLICABLE


def test_p2p_move_nested_skips_large_leaves():
    """Large leaves stay on ``.to()``: the peer path is measurably slower there."""
    _require_p2p(0, 1)

    values = [torch.randn(1024, 512, device="cuda:0") for _ in range(5)]
    assert p2p_move_nested(values, torch.device("cuda:1")) is P2P_NOT_APPLICABLE


def _alive_without_gc(make_call, iterations: int = 8, shape=(1024, 1024)) -> int:
    """Count inputs still alive after the call result is dropped, with the GC off.

    ``move_nested_to_device`` runs ``p2p_move_nested`` for every batch of every
    forward. If the helpers form a reference cycle that holds the traversed
    tensor list, each batch's activations stay alive until a generational
    collection happens to run. Cyclic GC is disabled here so the count is
    deterministic instead of timing dependent.
    """

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        alive = 0
        for _ in range(iterations):
            value = torch.randn(*shape, device="cuda:0")
            ref = weakref.ref(value)
            moved = make_call(value)
            assert moved is not P2P_NOT_APPLICABLE
            del moved, value
            alive += int(ref() is not None)
        return alive
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()


_ISOLATED_MEMORY_CHECK = """
import gc
import weakref

import torch

from gptqmodel.utils.p2p import P2P_NOT_APPLICABLE, p2p_move_nested


device = torch.device("cuda:0")
shape = (1024, 1024)

# A first pass can make more import-time cycles unreachable.
gc.collect()
gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize(device)
baseline = torch.cuda.memory_allocated(device)

was_enabled = gc.isenabled()
gc.disable()
try:
    for _ in range(8):
        value = torch.randn(*shape, device=device)
        ref = weakref.ref(value)
        moved = p2p_move_nested({"h": value}, device)
        assert moved is not P2P_NOT_APPLICABLE
        del moved, value
        assert ref() is None
finally:
    if was_enabled:
        gc.enable()

torch.cuda.synchronize(device)
after = torch.cuda.memory_allocated(device)
assert after == baseline, f"retained {after - baseline} bytes after nested move"
"""


def _assert_nested_move_releases_memory():
    """Check retained allocations in a fresh process.

    A shared pytest process holds unrelated cycles from earlier tests. Their
    collection can lower ``torch.cuda.memory_allocated`` between the baseline
    and final sample, so the allocation check runs where nothing else owns
    device memory.
    """

    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = repo_root if not pythonpath else repo_root + os.pathsep + pythonpath
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_ISOLATED_MEMORY_CHECK)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]


def test_p2p_move_nested_does_not_pin_inputs_until_gc():
    """Nested moves must not leave a closure cycle holding the traversed tensors.

    Regression for the quantization-pipeline leak: the nested ``_walk``/``_rebuild``
    closures kept every replay batch's hidden state alive on the source device.
    The traversed tensors have to die as soon as the caller drops the result, with
    no ``gc.collect()`` and with cyclic GC disabled.
    """

    # ROCm disables the nested peer path entirely, so the traversal never runs there.
    _require_nested_p2p()
    device = torch.device("cuda:0")

    # Same-device input: the walk still runs, and the value is returned as-is.
    assert _alive_without_gc(lambda value: p2p_move_nested({"h": value}, device)) == 0
    # Nothing may remain allocated for the dropped batches ("flat across layers").
    # Verify that in isolation so unrelated frees cannot mask retained storage.
    _assert_nested_move_releases_memory()


def test_p2p_move_nested_does_not_pin_peer_copies_until_gc():
    """The peer-copy fast path must release both sides without a cyclic GC."""

    _require_nested_p2p()
    _require_p2p(0, 1)

    # ``min_bytes`` needs several leaves, so every call moves a small batch.
    def _move_batch(value):
        batch = [value] + [value.clone() for _ in range(4)]
        return p2p_move_nested(batch, torch.device("cuda:1"))

    assert _alive_without_gc(_move_batch, shape=(256, 256)) == 0

    values = _small_leaves()
    moved = p2p_move_nested(values, torch.device("cuda:1"))
    assert moved is not P2P_NOT_APPLICABLE
    for observed, expected in zip(moved, values):
        assert observed.device == torch.device("cuda:1")
        torch.testing.assert_close(observed.cpu(), expected.cpu())


def test_p2p_nested_helpers_are_module_level():
    """Guard against re-nesting the traversal helpers into closure cycles."""

    walk = p2p_mod._p2p_walk_tensors
    rebuild = p2p_mod._p2p_rebuild
    assert walk.__qualname__ == "_p2p_walk_tensors"
    assert rebuild.__qualname__ == "_p2p_rebuild"
    assert walk.__closure__ is None
    assert rebuild.__closure__ is None

    collected = []
    walk({"a": [torch.zeros(2, device="cuda:0")], "b": (torch.ones(2, device="cuda:0"),)}, collected)
    assert [tensor.tolist() for tensor in collected] == [[0.0, 0.0], [1.0, 1.0]]

    replacements = {id(collected[0]): torch.full((2,), 7.0, device="cuda:0")}
    rebuilt = rebuild({"a": [collected[0]], "b": (collected[1],)}, replacements)
    assert rebuilt["a"][0].tolist() == [7.0, 7.0]
    assert rebuilt["b"][0] is collected[1]


def test_move_nested_to_device_cpu_fallback():
    _require_two_gpus()
    values = {"hidden": torch.randn(8, device="cuda:0")}
    moved = move_nested_to_device(values, torch.device("cpu"))
    assert moved["hidden"].device == torch.device("cpu")
    assert p2p_move_nested(values, torch.device("cpu")) is P2P_NOT_APPLICABLE


def test_p2p_moves_are_thread_safe():
    _require_p2p_both_ways()
    _require_nested_p2p()

    from concurrent.futures import ThreadPoolExecutor

    def _work(_index):
        module = torch.nn.Linear(64, 32).to("cuda:0")
        expected_weight = module.weight.detach().clone()
        expected_bias = module.bias.detach().clone()
        move_module_to_device(module, torch.device("cuda:1"))
        assert module.weight.device == torch.device("cuda:1")
        torch.testing.assert_close(module.weight, expected_weight.to("cuda:1"))
        torch.testing.assert_close(module.bias, expected_bias.to("cuda:1"))

        values = _small_leaves()
        moved = p2p_move_nested(values, torch.device("cuda:1"))
        assert moved is not P2P_NOT_APPLICABLE
        for source, result in zip(values, moved):
            torch.testing.assert_close(source.cpu(), result.cpu())

        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        assert 0 <= free_bytes <= total_bytes
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(_work, range(4)))


def test_p2p_fast_path_does_not_use_torch_cuda_comm(monkeypatch):
    """Guard the GIL=0 fix: torch.cuda.comm.* hangs or tears under threads."""

    _require_p2p_both_ways()
    _require_nested_p2p()

    import torch.cuda.comm as cuda_comm

    def _forbidden(*args, **kwargs):
        raise AssertionError("the P2P fast path must not call torch.cuda.comm")

    monkeypatch.setattr(cuda_comm, "broadcast_coalesced", _forbidden)
    monkeypatch.setattr(cuda_comm, "broadcast", _forbidden)
    monkeypatch.setattr(cuda_comm, "reduce_add", _forbidden)

    module = torch.nn.Linear(32, 16).to("cuda:0")
    assert broadcast_module_to_device(module, torch.device("cuda:1")) is True
    assert module.weight.device == torch.device("cuda:1")

    values = _small_leaves()
    moved = p2p_move_nested(values, torch.device("cuda:1"))
    assert moved is not P2P_NOT_APPLICABLE
    for source, result in zip(values, moved):
        torch.testing.assert_close(source.cpu(), result.cpu(), rtol=0, atol=0)


def test_mover_fallbacks_are_ordered_and_thread_safe():
    """Exercise shipped movers even when the allocator withholds raw copies."""
    _require_two_gpus()
    if p2p_mod._rocm_peer_link_unusable():
        pytest.skip("a native allocator is required for direct-copy coverage")
    if not all(torch.cuda.can_device_access_peer(src, 1 - src) for src in (0, 1)):
        pytest.skip("two usable peer directions are required")
    p2p_mod.configure_p2p(p2p_mod.P2PConfig(mode="on"))
    status = enable_peer_access([0, 1])
    assert status.can_copy(0, 1) and status.can_copy(1, 0)

    from concurrent.futures import ThreadPoolExecutor

    def work(index):
        src, dst = index % 2, 1 - index % 2
        torch.cuda.set_device(src)
        source_stream = torch.cuda.Stream(device=src)
        target_stream = torch.cuda.Stream(device=dst)
        with torch.cuda.stream(source_stream), torch.cuda.stream(target_stream):
            expected = torch.arange(1024 * 1024, dtype=torch.int32) + index
            source = expected.to(f"cuda:{src}")
            copied = torch.empty_like(source, device=f"cuda:{dst}")
            p2p_mod.copy_tensor_to(copied, source, status)
            assert torch.equal(copied.cpu(), expected)

            values = {"ids": source[:8192], "hidden": [source, source[16384:32768]]}
            moved = move_nested_to_device(values, torch.device("cuda", dst))
            assert torch.equal(moved["ids"].cpu(), expected[:8192])
            assert torch.equal(moved["hidden"][0].cpu(), expected)
            assert torch.equal(moved["hidden"][1].cpu(), expected[16384:32768])

            module = torch.nn.Linear(64, 32, bias=False)
            with torch.no_grad():
                module.weight.fill_(index + 1)
            module.to(f"cuda:{src}")
            move_module_to_device(module, torch.device("cuda", dst))
            assert torch.equal(module.weight.cpu(), torch.full((32, 64), float(index + 1)))
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(work, range(32)))


def test_nested_copy_opt_in_uses_runtime_when_safe():
    """The explicit ROCm option works only with a raw-copy-safe allocator."""
    _require_p2p_both_ways()
    p2p_mod.configure_p2p(p2p_mod.P2PConfig(mode="on", use_rocm_nested_peer_copy=True))
    values = _small_leaves()
    moved = p2p_move_nested(values, torch.device("cuda:1"))
    assert moved is not P2P_NOT_APPLICABLE
    for source, target in zip(values, moved):
        assert torch.equal(target.cpu(), source.cpu())
