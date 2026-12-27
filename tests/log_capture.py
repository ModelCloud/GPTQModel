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

It also refuses to hand back a capture it cannot prove is wired: the second
path relies on a private logbar funnel (``LogBar._process``), so a logbar
upgrade that moves that funnel would make every ``capture_log()`` assertion
silently vacuous again. ``_verify_funnel()`` probes one proxy call before the
block starts and raises if the probe is not recorded.

One caveat that is *correct* rather than a defect: ``log.warn.once`` and
``log.info.once`` de-duplicate **before** ``_process`` is reached, and the
``history`` set lives on the shared logger for the whole session. A ``.once``
message already emitted earlier in the session is therefore not re-captured
inside a later block — that is the real "it did not warn again" answer, but it
does mean a ``.once`` assertion depends on session order. Prefer a unique
marker string in a test that asserts on a ``.once`` message.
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


_PROBE_MESSAGE = "log-capture funnel probe"
# Every proxy ``LogBar._init_instance_state`` installs. ``warning`` is absent on
# purpose: it is the inherited ``logging.Logger.warning`` and needs no wrapper.
_PROXY_METHODS = ("debug", "info", "warn", "error", "critical")


def _verify_funnel(logger: LogBar, sink, probing, captured: CapturedLog) -> None:
    """Fail loudly when logbar stops routing its proxies through ``_process``.

    ``capture_log()`` depends on a private logbar funnel: every ``log.info`` /
    ``log.warn`` / ``log.error`` / ``log.critical`` / ``log.debug`` call and its
    ``.once`` variant reaches ``LogBar._process``. If a logbar upgrade moves
    that funnel, the wrapper installed below would never run, and every
    assertion written against ``capture_log()`` would silently pass again —
    exactly the failure mode this helper exists to remove.

    Each proxy is probed separately, so a partial re-route (one method moved to
    a new funnel) is caught too. Probes are recorded into a throwaway buffer and
    return before the real emitter runs, so they neither print nor mutate the
    logger.
    """

    probe = CapturedLog()
    sink[0] = probe
    probing[0] = True
    missed = []
    try:
        for name in _PROXY_METHODS:
            seen = len(probe.entries)
            getattr(logger, name)(f"{_PROBE_MESSAGE} via {name}")
            if len(probe.entries) == seen:
                missed.append(name)
    finally:
        probing[0] = False
        sink[0] = captured
    if missed:
        raise RuntimeError(
            "capture_log() cannot observe logbar messages: "
            f"`logger.{'/`logger.'.join(missed)}` did not reach `LogBar._process`, so "
            "logbar's internal logging funnel has changed. Every `capture_log()` "
            "assertion would silently pass; update tests/log_capture.py to wrap the "
            "new funnel."
        )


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
    # ``sink[0]`` is normally ``captured``; ``_verify_funnel`` points it at a
    # throwaway buffer for the probe. ``probing[0]`` makes the probe return
    # before the real emitter runs.
    sink = [captured]
    probing = [False]

    def _process(self, level, msg, *args, **kwargs):
        sink[0].add(level, _format_message(self, msg, args))
        if probing[0]:
            return None
        return original_process(self, level, msg, *args, **kwargs)

    LogBar._process = _process
    try:
        _verify_funnel(logger, sink, probing, captured)
        yield captured
    finally:
        LogBar._process = original_process
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


__all__ = ["CapturedLog", "capture_log"]
