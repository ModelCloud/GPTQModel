# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned logger factory used by modeling ports."""

import ast
import logging as stdlib_logging
from pathlib import Path

from gptqmodel.models.ports.runtime import logging as port_logging
from gptqmodel.models.ports.runtime.logging import _PortLogger


class _Collector(stdlib_logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _capture(name):
    logger = port_logging.get_logger(name)
    stdlib_logger = stdlib_logging.getLogger(name)
    stdlib_logger.setLevel(stdlib_logging.DEBUG)
    handler = _Collector()
    stdlib_logger.addHandler(handler)
    return logger, handler


def test_get_logger_delegates_to_the_stdlib_logger():
    logger, handler = _capture("gptqmodel.test.runtime_logging.delegate")
    try:
        assert isinstance(logger, _PortLogger)
        assert logger.name == "gptqmodel.test.runtime_logging.delegate"
        logger.warning("value=%s", 7)
        assert [record.getMessage() for record in handler.records] == ["value=7"]
    finally:
        stdlib_logging.getLogger("gptqmodel.test.runtime_logging.delegate").removeHandler(handler)


def test_warning_once_emits_each_distinct_message_once():
    logger, handler = _capture("gptqmodel.test.runtime_logging.warning_once")
    try:
        logger.warning_once("first %s", 1)
        logger.warning_once("first %s", 1)
        logger.warning_once("second")
        assert [record.getMessage() for record in handler.records] == ["first 1", "second"]
    finally:
        stdlib_logging.getLogger("gptqmodel.test.runtime_logging.warning_once").removeHandler(handler)


def test_info_once_emits_each_distinct_message_once():
    logger, handler = _capture("gptqmodel.test.runtime_logging.info_once")
    try:
        logger.info_once("only once")
        logger.info_once("only once")
        assert [record.getMessage() for record in handler.records] == ["only once"]
    finally:
        stdlib_logging.getLogger("gptqmodel.test.runtime_logging.info_once").removeHandler(handler)


def test_get_logger_alias_is_the_stdlib_lookup():
    assert port_logging.getLogger is stdlib_logging.getLogger


def test_modeling_code_does_not_import_logging_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            if node.module == "transformers.utils.logging":
                offenders.append(f"{path}:{node.lineno}")
            elif node.module == "transformers.utils":
                for alias in node.names:
                    if alias.name == "logging":
                        offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
