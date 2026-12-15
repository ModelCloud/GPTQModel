# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Logger factory for the ports.

Ports used ``transformers.utils.logging.get_logger``. That module installs
``warning_once`` onto the stdlib ``logging.Logger`` class process-wide; GPT-QModel
must not patch another library, so this module returns a small wrapper with the
same helpers instead.

``get_logger(name)`` binds a logger to ``name`` and adds ``warning_once`` /
``info_once`` (each message is emitted once per logger instance).
``getLogger`` is the plain stdlib lookup.
"""

from __future__ import annotations

import functools
import logging as _stdlib_logging


class _PortLogger:
    """A stdlib logger with the framework's ``*_once`` helpers."""

    __slots__ = ("_logger",)

    def __init__(self, logger):
        self._logger = logger

    @functools.lru_cache(maxsize=None)
    def warning_once(self, *args, **kwargs):
        self._logger.warning(*args, **kwargs)

    @functools.lru_cache(maxsize=None)
    def info_once(self, *args, **kwargs):
        self._logger.info(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._logger, name)

    def __repr__(self):
        return f"<PortLogger {self._logger.name!r}>"


def get_logger(name: str | None = None) -> _PortLogger:
    """Return a logger bound to ``name`` with the ``*_once`` helpers."""

    return _PortLogger(_stdlib_logging.getLogger(name))


getLogger = _stdlib_logging.getLogger

__all__ = ["getLogger", "get_logger"]
