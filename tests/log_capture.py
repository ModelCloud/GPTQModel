# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Capture GPT-QModel's own log output in tests.

``gptqmodel.utils.logger.setup_logger()`` returns a proxy over ``LogBar``.
``LogBar`` subclasses ``logging.Logger``, but it routes its messages through two
very different paths, and only one of them is visible to pytest's ``caplog``:

* ``log.warning(...)`` is the *inherited* ``logging.Logger.warning``, so the
  record goes through ``handle()`` and pytest's ``LogCaptureHandler`` — which
  pytest attaches directly to the ``logbar`` logger — records it.
* ``log.warn``, ``log.info``, ``log.error``, ``log.critical``, ``log.debug`` and
  their ``.once`` variants are logbar proxies whose ``__call__`` invokes
  ``LogBar._process`` and prints straight to the terminal. They never touch
  ``logging``, so ``caplog`` records nothing for them.

A ``caplog`` assertion about a ``log.warn``/``log.info``/``log.error`` message
is therefore silently vacuous: ``assert "..." not in caplog.text`` can never
fail, and ``assert "..." in caplog.text`` can never pass. Use
``capture_log()`` instead whenever a test needs to observe a GPT-QModel message
at any level::

    with capture_log() as logs:
        do_the_thing()
    assert logs.messages(level="WARN") == []
    assert "using configured plain-quantization fallback" in logs.text

``capture_log()`` records both paths, so it does not depend on which method the
production code happens to call, and its own test asserts that a message is
captured at every level.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Iterator, List, Optional, Tuple

from logbar import LogBar

from gptqmodel.utils.logger import setup_logger


_LEVEL_ALIASES = {
    "WARN": "WARN",
    "WARNING": "WARN",
    "INFO": "INFO",
    "ERROR": "ERROR",
    "CRITICAL": "CRITICAL",
    "FATAL": "CRITICAL",
    "DEBUG": "DEBUG",
    "NOTSET": "NOTSET",
}


def _canonical_level(level) -> str:
    """Normalize a logbar ``LEVEL`` enum, an int or a ``levelname`` string."""

    name = str(level).upper()
    # ``LEVEL.WARN`` -> ``WARN``; ``logging.WARNING`` -> ``WARNING``.
    name = name.rsplit(".", 1)[-1]
    return _LEVEL_ALIASES.get(name, name)


class CapturedLog:
    """Records GPT-QModel log messages as ``(level, message)`` pairs."""

    def __init__(self) -> None:
        self.entries: List[Tuple[str, str]] = []

    def add(self, level, message: str) -> None:
        self.entries.append((_canonical_level(level), message))

    @property
    def records(self) -> List[Tuple[str, str]]:
        return list(self.entries)

    @property
    def text(self) -> str:
        """Every captured message, one per line, for substring assertions."""

        return "\n".join(message for _, message in self.entries)

    def messages(self, level: Optional[str] = None) -> List[str]:
        """Captured messages, optionally filtered by level (e.g. ``"WARN"``).

        ``level`` is normalized, so ``"WARN"`` and ``"WARNING"`` are the same
        filter and both match messages emitted through either log path.
        """

        if level is None:
            return [message for _, message in self.entries]
        wanted = _canonical_level(level)
        return [message for label, message in self.entries if label == wanted]

    def clear(self) -> None:
        self.entries.clear()


class _CapturingHandler(logging.Handler):
    """Bridge records from the ``log.warning`` path into a ``CapturedLog``."""

    def __init__(self, captured: CapturedLog) -> None:
        super().__init__()
        self._captured = captured

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._captured.add(record.levelname, record.getMessage())
        except Exception:  # noqa: BLE001 - a handler must never break the caller
            self.handleError(record)


def _format_message(logger: LogBar, msg, args) -> str:
    """Format like logbar does, falling back to plain ``%`` interpolation."""

    formatter = getattr(logger, "_format_message", None)
    if callable(formatter):
        try:
            return formatter(msg, args)
        except Exception:  # noqa: BLE001 - fall back rather than fail the test
            pass
    if args:
        try:
            return str(msg) % args
        except Exception:  # noqa: BLE001
            return " ".join([str(msg), *(str(arg) for arg in args)])
    return str(msg)


@contextlib.contextmanager
def capture_log() -> Iterator[CapturedLog]:
    """Record every GPT-QModel log message emitted inside the block.

    Captures both the ``logging``-backed ``log.warning`` path and the
    ``LogBar._process`` path used by ``log.info``/``log.warn``/``log.error``/
    ``log.critical``/``log.debug`` and their ``.once`` variants.
    """

    captured = CapturedLog()
    logger = setup_logger()._logger

    handler = _CapturingHandler(captured)
    logger.addHandler(handler)
    previous_level = logger.level
    # ``log.info`` is dropped by ``_process`` when the logger is above INFO, so
    # lower the level for the duration of the block to observe every call.
    logger.setLevel(logging.DEBUG)

    original_process = LogBar._process

    def _process(self, level, msg, *args, **kwargs):
        captured.add(level, _format_message(self, msg, args))
        return original_process(self, level, msg, *args, **kwargs)

    LogBar._process = _process
    try:
        yield captured
    finally:
        LogBar._process = original_process
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


__all__ = ["CapturedLog", "capture_log"]
