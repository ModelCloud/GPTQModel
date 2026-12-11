# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pin the gptqmodel log-capture contract and keep ``caplog`` honest.

``LogBar`` subclasses ``logging.Logger`` but sends most of its messages through
``LogBar._process``, which prints directly and never reaches ``logging``. Only
``log.warning`` takes the inherited ``logging.Logger.warning`` path. A
``caplog`` assertion about a ``log.warn``/``log.info``/``log.error`` message is
therefore silently vacuous — it can never fail — which is how
``tests/test_fp8_load_no_copy_5584.py`` lost the assertion it meant to keep.

These tests:

* prove ``capture_log()`` observes every level through both emit paths,
* pin the ``caplog`` blind spot so the trap is documented rather than folklore,
* prove the ``"Failed to inspect"`` assertion in the FP8 test can now fail,
* fail if a new ``caplog`` assertion targets a message that only ``_process``
  emits.
"""

import ast
import logging
from pathlib import Path

import pcre
import pytest

from gptqmodel.utils.logger import setup_logger
from tests.log_capture import capture_log


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
PACKAGE = ROOT / "gptqmodel"

# ``log.warn``/``log.info``/``log.error``/``log.critical``/``log.debug`` and
# their ``.once`` variants all call ``LogBar._process``. ``warning`` is
# deliberately absent: it is the inherited ``logging.Logger.warning``.
PROCESS_METHODS = {"warn", "info", "error", "critical", "debug"}
LOGGER_ATTRS = {"log", "logger"}


def test_capture_log_sees_every_gptqmodel_level():
    """``capture_log()`` must observe both emit paths at every level."""

    log = setup_logger()
    with capture_log() as logs:
        log.debug("CAPTURE_PROBE_ALPHA")
        log.info("CAPTURE_PROBE_BETA")
        log.warn("CAPTURE_PROBE_GAMMA")
        log.warn.once("CAPTURE_PROBE_DELTA")
        log.warning("CAPTURE_PROBE_EPSILON")
        log.error("CAPTURE_PROBE_ZETA")
        log.critical("CAPTURE_PROBE_ETA")

    for marker in (
        "CAPTURE_PROBE_ALPHA",
        "CAPTURE_PROBE_BETA",
        "CAPTURE_PROBE_GAMMA",
        "CAPTURE_PROBE_DELTA",
        "CAPTURE_PROBE_EPSILON",
        "CAPTURE_PROBE_ZETA",
        "CAPTURE_PROBE_ETA",
    ):
        assert marker in logs.text, f"capture_log() missed {marker}"

    assert "CAPTURE_PROBE_GAMMA" in logs.messages(level="WARN")
    assert "CAPTURE_PROBE_EPSILON" in logs.messages(level="WARNING")
    assert "CAPTURE_PROBE_ZETA" in logs.messages(level="ERROR")


def test_capture_log_does_not_invent_messages():
    """The capture must be empty when nothing logs, so negatives can fail."""

    with capture_log() as logs:
        pass

    assert logs.text == ""
    assert logs.messages(level="WARN") == []


@pytest.mark.parametrize("broken", ["info", "warn", "debug"])
def test_capture_log_refuses_a_broken_funnel(monkeypatch, broken):
    """A logbar upgrade that moves the funnel must fail loudly, not silently.

    ``capture_log()`` wraps the private ``LogBar._process``. If the proxies stop
    routing through it, the wrapper never runs and every ``capture_log()``
    assertion would go back to being silently vacuous. The helper probes every
    proxy on entry, so a partial re-route (just one method) has to raise too.
    """

    # ``setup_logger()`` returns the proxy; ``capture_log()`` wraps the shared
    # ``LogBar`` behind it, so the bypass has to be installed there.
    log = setup_logger()._logger

    class _Bypass:
        """Stand-in for a proxy that no longer calls ``_process``."""

        def __init__(self, logger):
            self.logger = logger

        def __call__(self, *_args, **_kwargs):
            return None

        def once(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(log, broken, _Bypass(log), raising=True)

    with pytest.raises(RuntimeError, match=rf"cannot observe logbar messages.*`logger\.{broken}`"):
        with capture_log():
            pass


def test_caplog_cannot_see_the_process_path(caplog):
    """Pin the blind spot: this is why ``capture_log()`` exists."""

    log = setup_logger()
    with caplog.at_level(logging.DEBUG):
        log.warn("CAPLOG_PROBE_ALPHA")
        log.info("CAPLOG_PROBE_BETA")
        log.warning("CAPLOG_PROBE_GAMMA")

    # The two ``_process`` messages are invisible to ``caplog``; only the
    # ``logging``-backed ``warning`` reaches it.
    assert "CAPLOG_PROBE_ALPHA" not in caplog.text
    assert "CAPLOG_PROBE_BETA" not in caplog.text
    assert "CAPLOG_PROBE_GAMMA" in caplog.text


def test_failed_to_inspect_warning_is_observable(tmp_path, monkeypatch):
    """Non-vacuity for the FP8 remap-scratch assertion.

    A shard that ``safe_open`` cannot read must surface through
    ``capture_log()``. Without this the ``not in logs.text`` check in
    ``test_fp8_load_no_copy_5584.py`` would pass even if the scratch filter
    regressed and the stray file were read.
    """

    import gptqmodel.utils.model as gm

    broken = tmp_path / "broken.safetensors"
    broken.write_bytes(b"\x00" * 8 + b'{"model.embed_tokens.weight": {"dtype": "BF16"')

    def boom(*_args, **_kwargs):
        raise OSError("simulated unreadable shard")

    monkeypatch.setattr(gm, "safe_open", boom)

    with capture_log() as logs:
        result = gm.is_embeddings_module_quantized(
            str(tmp_path), "model.embed_tokens", "lm_head"
        )

    assert result == (False, False)
    assert "Failed to inspect" in logs.text


def _literal_text(node):
    """Static text of a constant or an f-string, or ``None``.

    ``log.warn(f"Failed to inspect {path}: {exc}")`` is an ``ast.JoinedStr``,
    not an ``ast.Constant``, so the literal parts have to be joined back
    together or the guard silently misses every f-string message.
    """

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = [
            value.value
            for value in node.values
            if isinstance(value, ast.Constant) and isinstance(value.value, str)
        ]
        return "".join(parts) if parts else None
    return None


def _process_based_names(tree):
    """Module-level names bound to a logbar proxy.

    A handful of modules bind ``log`` to a real ``logging`` logger
    (``logging.getLogger(__name__)``); those records *are* visible to
    ``caplog``, so their messages must not be flagged.
    """

    names = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if "setup_logger" not in ast.unparse(node.value):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in LOGGER_ATTRS:
                names.add(target.id)
    return names


def _process_format_strings():
    """Every literal a ``_process``-based gptqmodel log call emits."""

    messages = set()
    for path in PACKAGE.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        process_names = _process_based_names(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            # ``log.warn.once(...)`` nests one more Attribute level.
            if isinstance(func, ast.Attribute) and func.attr == "once":
                func = func.value
            if not isinstance(func, ast.Attribute) or func.attr not in PROCESS_METHODS:
                continue
            owner = func.value
            # ``log.warn(...)`` -> ``Name('log')``;
            # ``self.logger.warn(...)`` -> ``Attribute(attr='logger')``.
            if isinstance(owner, ast.Name):
                if owner.id not in process_names:
                    continue
            elif isinstance(owner, ast.Attribute):
                # ``self.log``/``self.logger`` default to ``setup_logger()``.
                if owner.attr not in LOGGER_ATTRS:
                    continue
            else:
                continue
            if not node.args:
                continue
            text = _literal_text(node.args[0])
            if text:
                messages.add(text)
    return messages


def _caplog_literals(path):
    """String literals on any line of ``path`` that also mentions ``caplog``."""

    literals = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
    ):
        if "caplog" not in line:
            continue
        for literal in pcre.findall(r"""["']([^"'\n]{8,})["']""", line):
            literals.append((lineno, literal))
    return literals


def test_no_caplog_assertion_targets_a_process_emitted_message():
    """``caplog`` cannot observe ``_process`` messages, so those assertions lie.

    The FP8 remap-scratch test used to assert ``"Failed to inspect" not in
    caplog.text`` while the message is emitted through ``log.warn`` — it passed
    unconditionally. This scan fails if that pattern comes back.
    """

    process_messages = _process_format_strings()
    assert process_messages, "expected to find _process-based log calls to guard against"

    offenders = []
    for path in sorted(TESTS.rglob("test_*.py")):
        for lineno, literal in _caplog_literals(path):
            if any(literal in message for message in process_messages):
                offenders.append(
                    f"{path.relative_to(ROOT)}:{lineno}: {literal!r} is emitted through "
                    "LogBar._process, which caplog cannot observe; use tests.log_capture"
                )

    assert not offenders, "caplog assertions that can never fail:\n" + "\n".join(offenders)
