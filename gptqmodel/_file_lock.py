# SPDX-License-Identifier: Apache-2.0
"""Exclusive process locks for checkpoint writers and kernel cache generation."""

import errno
import os
import time
from pathlib import Path


if os.name == "nt":
    import msvcrt

    def _try_lock(fd: int) -> None:
        # The descriptor stays at offset zero; Windows permits locking past EOF.
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    try:
        import fcntl
    except ImportError:  # pragma: no cover - POSIX hosts provide fcntl
        fcntl = None

    def _try_lock(fd: int) -> None:
        if fcntl is None:
            raise OSError(errno.ENOSYS, "file locking requires the fcntl module")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        if fcntl is None:
            raise OSError(errno.ENOSYS, "file locking requires the fcntl module")
        fcntl.flock(fd, fcntl.LOCK_UN)


class FileLock:
    """Hold an exclusive lock on a persistent file, with a bounded wait."""

    def __init__(self, path: Path, *, timeout: float):
        self.path = path
        self.timeout = timeout
        self._handle = None

    def acquire(self):
        if self._handle is not None:
            raise RuntimeError(f"Lock already held: {self.path}")
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        handle = os.fdopen(os.open(self.path, flags, 0o644), "r+b", buffering=0)
        try:
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    _try_lock(handle.fileno())
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"Timed out acquiring {self.path}") from exc
                    time.sleep(min(0.05, remaining))
            self._handle = handle
        except BaseException:
            handle.close()
            raise

    def release(self):
        handle = self._handle
        if handle is not None:
            try:
                _unlock(handle.fileno())
            finally:
                self._handle = None
                handle.close()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()
