import gc
import os
import threading
import time
import traceback
from queue import Queue

import pytest

from gptqmodel.utils.safe import gc as safe_gc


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


@pytest.mark.xfail
def test_multithreaded_gc_collect_unsafe():
    """Stress test that repeated gc.collect calls do not crash under threading."""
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
    """Stress test that repeated gc.collect calls do not crash under threading."""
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
