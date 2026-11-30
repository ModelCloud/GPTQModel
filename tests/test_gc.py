import gc
import os
import threading
import time
import traceback
from queue import Queue

import pytest

from gptqmodel.utils import safe as safe_module


# ``gptqmodel.utils.safe`` re-exports the stdlib ``gc`` module under the name
# ``gc`` because it does ``import gc`` at module scope, so
# ``from gptqmodel.utils.safe import gc`` hands back the *stdlib* module. The
# thread-safe wrapper is ``GC = ThreadSafe(gc)``, whose ``collect`` holds a
# shared lock. Importing the wrong name made the "safe" node call the raw
# ``gc.collect()`` and therefore exercise the same path as the "unsafe" node.
safe_gc = safe_module.GC


torch = pytest.importorskip("torch", reason="requires PyTorch")


_THREAD_COUNT = min(4, max(2, (os.cpu_count() or 2)))
_ITERATIONS = 8
_ALLOCATION_BYTES = 32 * 1024
_BARRIER_TIMEOUT_S = 5
# A full ``gc.collect()`` walks every tracked object: ~0.4 s per call in a
# process that has imported torch (~5.7e5 objects), so one worker's
# ``_ITERATIONS`` loop costs several seconds before any host contention. The
# loop is therefore budgeted per iteration instead of being bounded by a
# wall-clock assertion, which used to turn a slow-but-healthy run into a
# failure (24.7 s measured under load against a 30 s limit). A real deadlock is
# still caught, by the join deadline below.
_PER_ITERATION_BUDGET_S = 5
_JOIN_BUDGET_S = 60 + _THREAD_COUNT * _ITERATIONS * _PER_ITERATION_BUDGET_S


def _worker(barrier: threading.Barrier, safe: bool, errors: Queue) -> None:
    try:
        try:
            barrier.wait(timeout=_BARRIER_TIMEOUT_S)
        except threading.BrokenBarrierError:
            # Threads that could not rendezvous in time reduce the overlap this
            # test aims for, but they are not a failure: the assertion is that
            # concurrent collection does not crash. Carry on unsynchronized.
            pass
        for _ in range(_ITERATIONS):
            t = torch.empty(_ALLOCATION_BYTES, dtype=torch.uint8)
            del t
            if safe:
                safe_gc.collect()
            else:
                gc.collect()
    except Exception:  # pragma: no cover - stress test safeguard
        # Preserve the traceback so the failing test shows context from worker threads.
        errors.put(traceback.format_exc())


def test_multithreaded_gc_collect_unsafe():
    """Raw ``gc.collect()`` from several threads must not crash.

    This node used to be ``@pytest.mark.xfail`` with no ``reason`` and no
    ``strict``. It xpassed on every supported build, so it proved nothing:
    a non-strict xfail that always passes is a silent no-op. There is no
    known-broken build to document, so it is now a plain assertion -- if a
    future build really does crash, this fails loudly instead of being
    recorded as an expected failure.
    """
    barrier = threading.Barrier(_THREAD_COUNT)
    errors: Queue = Queue()

    threads = [
        threading.Thread(
            target=_worker, args=(barrier, False, errors), name=f"gc-worker-{i}", daemon=True
        )
        for i in range(_THREAD_COUNT)
    ]
    for thread in threads:
        thread.start()

    deadline = time.monotonic() + _JOIN_BUDGET_S
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            print("thread did not finish")
            pytest.fail(f"GC stress worker {thread.name} did not finish")

    if not errors.empty():
        failures = []
        while not errors.empty():
            failures.append(errors.get())
        pytest.fail("GC stress worker raised:\n" + "\n".join(failures))


def test_multithreaded_gc_collect_safe():
    """``ThreadSafe(gc).collect()`` from several threads must not crash."""
    barrier = threading.Barrier(_THREAD_COUNT)
    errors: Queue = Queue()

    threads = [
        threading.Thread(
            target=_worker, args=(barrier, True, errors), name=f"gc-worker-{i}", daemon=True
        )
        for i in range(_THREAD_COUNT)
    ]
    for thread in threads:
        thread.start()

    deadline = time.monotonic() + _JOIN_BUDGET_S
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            pytest.fail(f"GC stress worker {thread.name} did not finish")

    if not errors.empty():
        failures = []
        while not errors.empty():
            failures.append(errors.get())
        pytest.fail("GC stress worker raised:\n" + "\n".join(failures))


def test_the_safe_node_exercises_the_locked_wrapper():
    """Guard against re-importing the stdlib module instead of the wrapper.

    ``gptqmodel.utils.safe`` does ``import gc`` at module scope, so
    ``from gptqmodel.utils.safe import gc`` resolves to the stdlib module and
    both stress nodes silently test the same raw path. The "safe" node only
    means something while ``safe_gc`` is the lock-wrapped ``GC``.
    """

    assert safe_gc is not gc, (
        "safe_gc must be gptqmodel.utils.safe.GC (the ThreadSafe wrapper), "
        "not the stdlib gc module; otherwise both stress nodes test the same "
        "raw gc.collect() path"
    )
    assert safe_gc.collect is not gc.collect
    # Drive the wrapper and record how many calls are inside the underlying
    # ``collect`` at once. A shared lock means the peak depth is 1; the stdlib
    # module (no lock) would overlap.
    depth = 0
    peak = 0
    counter = threading.Lock()
    real_collect = gc.collect

    def instrumented_collect(*args, **kwargs):
        nonlocal depth, peak
        with counter:
            depth += 1
            peak = max(peak, depth)
        try:
            # Widen the window so an unserialized call would be observed.
            for _ in range(50_000):
                pass
            return real_collect(*args, **kwargs)
        finally:
            with counter:
                depth -= 1

    # The wrapper proxies the stdlib module, so patching ``gc.collect`` is what
    # the wrapped callable resolves to.
    gc.collect = instrumented_collect
    try:
        barrier = threading.Barrier(4)

        def worker():
            barrier.wait(timeout=_BARRIER_TIMEOUT_S)
            for _ in range(3):
                safe_gc.collect()

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=_JOIN_BUDGET_S)
            assert not thread.is_alive()
    finally:
        gc.collect = real_collect

    assert peak == 1, f"ThreadSafe(gc).collect() calls overlapped (peak depth {peak})"
