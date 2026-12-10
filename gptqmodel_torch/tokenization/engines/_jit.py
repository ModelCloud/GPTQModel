# Adapted for GPT-QModel from Tokenicer 0.0.30.
# SPDX-License-Identifier: Apache-2.0
"""Lazy, ABI-specific JIT cache for the CPU tokenizer kernels."""

import hashlib
import importlib.util
import logging
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from threading import Lock

from . import _kernels
from .config import EngineConfig


_lock = Lock()
_backend = None


@contextmanager
def _build_lock(path):
    # Keep the inode in place so waiters and new builders lock the same file.
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        if os.name == "nt":
            import errno
            import msvcrt
            import time

            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.05)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _native():
    root = Path(__file__).parent
    builder = root / "_build.py"
    digest = hashlib.sha256(builder.read_bytes())
    digest.update((root / "_kernels.py").read_bytes())
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    # Co-installed distributions load extensions in separate Python package namespaces.
    for value in (__package__, suffix, sys.version, platform.machine(), sysconfig.get_platform(), version("Cython"),
                  version("setuptools"), *(os.getenv(k, "") for k in ("CC", "CFLAGS", "CPPFLAGS", "LDFLAGS", "ARCHFLAGS"))):
        digest.update(b"\0" + value.encode())
    cache = Path.home() / ".cache" / "gptqmodel" / "tokenization" / "jit" / digest.hexdigest()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / ("_gptqmodel_tokenizer_native" + suffix)
    with _build_lock(cache / "build.lock"):
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as build:
                result = subprocess.run([sys.executable, "-I", str(builder.resolve())], cwd=build,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if result.returncode:
                    raise RuntimeError(result.stdout[-4000:])
                os.replace(Path(build) / target.name, target)
    spec = importlib.util.spec_from_file_location(f"{__package__}._gptqmodel_tokenizer_native", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._python_byte_pair_merge_small = _kernels._byte_pair_merge_small
    return module


def kernels(config: EngineConfig):
    """Disabled engines bypass even an already-loaded native backend."""
    global _backend
    if not config.jit:
        return _kernels
    with _lock:
        if _backend is None:
            try:
                _backend = _native()
            except (ImportError, OSError, RuntimeError) as exc:
                logging.getLogger(__name__).warning("Tokenizer JIT unavailable, using Python kernels: %s", exc)
                _backend = _kernels
        return _backend
