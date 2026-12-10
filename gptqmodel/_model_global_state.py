# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Process-global model state coordination, independent of the model loader."""

import threading


class _ModelGlobalStateLock:
    """Process-wide reader/writer lock for torch's global default dtype.

    transformers' ``from_pretrained``/``from_config`` saves, sets and restores
    ``torch.set_default_dtype``; dynamo's ``preserve_global_state`` does the
    same around every trace, and its ``GLOBAL_STATE`` guard re-reads the dtype
    on every compiled call. A compiled call that re-traces inside a load's bf16
    window would restore bf16 after the load restored fp32 (or trip
    ``assert_loaded_model_state``, #5127/#5209), so it may not overlap that
    window.

    Compiled calls only read the process state: they take :meth:`reader` and
    run concurrently with each other. Model construction changes it: it takes
    the writer (also via ``with``), which excludes every in-flight compiled
    call but holds for the construction window only, not for the rest of a
    load. The lock is re-entrant on both sides for the owning thread: a load
    may execute compiled code while it owns the writer, and a compiled call may
    nest into another compiled call.

    A compiled call is not always read-only. Inductor traces lazily, on the
    first call for a shape, and AOTAutograd's ``make_fx`` patches
    ``torch.nn.Module.__call__``/``__getattr__`` process-wide for the duration
    of the trace. Such a call mutates process-global torch state, so it takes
    :meth:`exclusive` instead: the writer excludes every eager forward, whose
    model entry points hold :meth:`reader`. A call served from dynamo's cache
    stays on the shared side and keeps running concurrently.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._readers = 0
        self._writer = None
        self._writer_depth = 0
        self._waiting_writers = 0
        # Serializes reader-to-writer upgrades. Only the thread that owns it
        # waits for the writer; every other upgrader has already dropped its
        # readers before queueing here, so no two upgraders wait on each other.
        self._upgrade_lock = threading.Lock()
        self._local = threading.local()

    def __enter__(self):
        self.acquire_write()
        return self

    def __exit__(self, *_exc):
        self.release_write()
        return False

    def reader(self):
        """Return a context manager holding shared access for one compiled call."""

        return _ModelGlobalStateReader(self)

    def exclusive(self):
        """Return a context manager holding the writer for one possible trace.

        The caller may already hold the shared side, as a compiled call nested
        in a model forward does. The upgrade drops that hold first and restores
        it on exit, so the trace excludes every eager forward and the rest of
        the call stays concurrent.
        """

        return _ModelGlobalStateExclusive(self)

    def holds_reader(self) -> bool:
        """Whether the calling thread currently holds the shared side."""

        return bool(getattr(self._local, "read_depth", 0))

    def holds_writer(self) -> bool:
        """Whether the calling thread currently owns the exclusive side."""

        return self._writer == threading.get_ident()

    def _acquire_reader(self) -> bool:
        """Take the shared side; return False when this thread owns the writer."""

        ident = threading.get_ident()
        if self._writer == ident:
            # A load thread running compiled code is already exclusive; taking
            # a reader here would deadlock against its own writer.
            return False

        depth = getattr(self._local, "read_depth", 0)
        with self._condition:
            if depth == 0:
                # Writer preference: once a load is waiting, new calls queue
                # behind it instead of starving it with a stream of readers.
                while self._writer is not None or self._waiting_writers:
                    self._condition.wait()
            self._readers += 1
        self._local.read_depth = depth + 1
        return True

    def _release_reader(self) -> None:
        self._local.read_depth -= 1
        with self._condition:
            self._readers -= 1
            if self._readers == 0:
                self._condition.notify_all()

    def _acquire_writer_for_compile(self) -> int:
        """Take the writer for a call that may trace; return the readers dropped.

        A non-zero return value means the calling thread held that many shared
        holds. They are released before waiting: an upgrader that kept its
        reader while waiting for the writer would deadlock against another
        upgrader doing the same. They are restored when the writer is released.
        """

        ident = threading.get_ident()
        if self._writer == ident:
            self._writer_depth += 1
            return 0

        depth = getattr(self._local, "read_depth", 0)
        if depth == 0:
            self.acquire_write()
            return 0

        with self._condition:
            self._readers -= depth
            self._local.read_depth = 0
            if self._readers == 0:
                self._condition.notify_all()

        try:
            self._upgrade_lock.acquire()
            try:
                self.acquire_write()
            except BaseException:
                self._upgrade_lock.release()
                raise
        except BaseException:
            self._reacquire_readers(depth)
            raise
        return depth

    def _release_writer_for_compile(self, depth: int) -> None:
        """Release the compile writer and restore the readers it displaced."""

        if depth == 0:
            self.release_write()
            return

        # Drop the writer and re-add the readers in one critical section. A
        # separate release/re-acquire pair would let a load's dtype window slip
        # between them, and the restored reader would then run inside it.
        with self._condition:
            self._writer_depth -= 1
            if self._writer_depth == 0:
                self._writer = None
            self._readers += depth
            self._local.read_depth = depth
            self._condition.notify_all()
        self._upgrade_lock.release()

    def _reacquire_readers(self, depth: int) -> None:
        """Restore ``depth`` shared holds after a failed upgrade."""

        with self._condition:
            while self._writer is not None or self._waiting_writers:
                self._condition.wait()
            self._readers += depth
        self._local.read_depth = depth

    def acquire_write(self):
        ident = threading.get_ident()
        with self._condition:
            if self._writer == ident:
                self._writer_depth += 1
                return
            if getattr(self._local, "read_depth", 0):
                # Upgrading a reader to a writer can deadlock against another
                # reader; the compiled path never needs it, so fail loudly
                # instead of hanging a load.
                raise RuntimeError(
                    "model global-state lock cannot upgrade a reader to a writer"
                )
            self._waiting_writers += 1
            try:
                while self._writer is not None or self._readers:
                    self._condition.wait()
            finally:
                self._waiting_writers -= 1
            self._writer = ident
            self._writer_depth = 1

    def release_write(self):
        with self._condition:
            self._writer_depth -= 1
            if self._writer_depth == 0:
                self._writer = None
                self._condition.notify_all()


class _ModelGlobalStateReader:
    """One compiled call's shared hold on :class:`_ModelGlobalStateLock`.

    A plain object instead of a generator-based context manager: the compiled
    proxies enter this on every forward, so the per-call cost matters.
    """

    __slots__ = ("_lock", "_held")

    def __init__(self, lock: _ModelGlobalStateLock):
        self._lock = lock
        self._held = False

    def __enter__(self):
        self._held = self._lock._acquire_reader()
        return self

    def __exit__(self, *_exc):
        if self._held:
            self._held = False
            self._lock._release_reader()
        return False


class _ModelGlobalStateExclusive:
    """One possible trace's exclusive hold on :class:`_ModelGlobalStateLock`.

    ``__enter__`` upgrades a reader hold (or takes the writer when the caller
    has none) and ``__exit__`` puts the reader hold back.
    """

    __slots__ = ("_lock", "_read_depth")

    def __init__(self, lock: _ModelGlobalStateLock):
        self._lock = lock
        self._read_depth = 0

    def __enter__(self):
        self._read_depth = self._lock._acquire_writer_for_compile()
        return self

    def __exit__(self, *_exc):
        self._lock._release_writer_for_compile(self._read_depth)
        return False


_MODEL_GLOBAL_STATE_LOCK = _ModelGlobalStateLock()
_WRITE_GUARDS_READY = False


def model_global_state_lock() -> _ModelGlobalStateLock:
    """Return the shared reader/writer lock for model-global torch state."""

    return _MODEL_GLOBAL_STATE_LOCK


def enable_write_guards() -> None:
    """Enable writers for global setting switches once the loader is ready."""

    global _WRITE_GUARDS_READY
    _WRITE_GUARDS_READY = True


def model_global_state_lock_for_write() -> _ModelGlobalStateLock | None:
    """Return the shared lock after bootstrap permits settings writers."""

    return model_global_state_lock() if _WRITE_GUARDS_READY else None
