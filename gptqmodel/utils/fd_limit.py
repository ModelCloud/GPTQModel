# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: modelcloud.ai@gmail.com
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""File-descriptor lifetime helpers for the weight loader's mappings.

Python's ``mmap`` duplicates the file descriptor it maps unless the caller
passes ``trackfd=False`` (Python 3.13+), and the duplicate stays open until the
mapping is closed. The loader keeps zero-copy tensor views of a checkpoint or
offload file for the whole run, so on older interpreters the default would
retain one descriptor per mapped file and exhaust ``RLIMIT_NOFILE`` on a large
MoE. ``map_file_window`` asks for an untracked mapping when the interpreter
supports it; ``ensure_nofile_limit`` is the fallback for the interpreters that
do not.
"""

from __future__ import annotations

import mmap


try:
    import resource
except ImportError:  # Windows has no POSIX resource limits.
    resource = None

from .logger import setup_logger


log = setup_logger()


def _trackfd_supported() -> bool:
    """Return whether ``mmap.mmap`` accepts ``trackfd`` (Python 3.13+)."""

    try:
        mapping = mmap.mmap(-1, 1, trackfd=False)
    except (TypeError, ValueError):
        return False
    mapping.close()
    return True


TRACKFD_SUPPORTED = _trackfd_supported()

# An offload run of a 64-expert MoE needs several thousand descriptors. If the
# hard limit cannot reach this, the fallback warns instead of pretending the
# default soft limit is enough.
_MIN_NOFILE = 4096

_raised = False
_warned = False


def map_file_window(
    fd: int,
    length: int,
    *,
    offset: int = 0,
    access: int = mmap.ACCESS_COPY,
) -> mmap.mmap:
    """Map one file window without retaining a descriptor where supported."""

    if TRACKFD_SUPPORTED:
        return mmap.mmap(fd, length, offset=offset, access=access, trackfd=False)
    return mmap.mmap(fd, length, offset=offset, access=access)


def ensure_nofile_limit() -> None:
    """Raise the soft ``RLIMIT_NOFILE`` to the hard limit on old interpreters.

    ``trackfd=False`` removes the per-mapping descriptor on Python 3.13+; on
    3.11/3.12 the loader cannot avoid one descriptor per long-lived mapping, so
    give the run the whole hard limit. Only ever raises the soft limit, never
    lowers it, and warns once when even the hard limit is too small.
    """

    if TRACKFD_SUPPORTED or resource is None:
        return

    global _raised, _warned

    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return
    target = hard
    if hard == resource.RLIM_INFINITY:
        target = max(soft, 65536)
    if soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (OSError, ValueError):
            pass
        else:
            if not _raised:
                _raised = True
                log.debug(
                    "Raised RLIMIT_NOFILE soft limit %s -> %s for file-backed weights",
                    soft,
                    target,
                )
    if target < _MIN_NOFILE and not _warned:
        _warned = True
        log.warning(
            "RLIMIT_NOFILE hard limit is %s; disk offload/loading of a large "
            "MoE may need more file descriptors. Raise it with `ulimit -n`.",
            target,
        )
