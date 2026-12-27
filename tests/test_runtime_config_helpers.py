# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned config validators and chat-template helper."""

import ast
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import _get_template_variables as framework_template_variables
from transformers.utils.type_validators import interval as framework_interval

from gptqmodel.models.ports.runtime import _get_template_variables, interval


INTERVAL_CASES = (
    ({"min": 0.0, "max": 1.0}, [(-0.1, False), (0.0, True), (0.5, True), (1.0, True), (1.1, False)]),
    (
        {"min": 0.0, "max": 1.0, "exclude_min": True, "exclude_max": True},
        [(0.0, False), (0.5, True), (1.0, False)],
    ),
    ({"min": 2}, [(-100, False), (1, False), (2, True), (100, True)]),
    ({"max": 5}, [(-1000, True), (5, True), (6, False)]),
)


@pytest.mark.parametrize("kwargs, values", INTERVAL_CASES)
def test_interval_matches_the_framework(kwargs, values):
    ours = interval(**kwargs)(default=0.02)
    theirs = framework_interval(**kwargs)(default=0.02)
    assert ours.default == theirs.default == 0.02
    ours_validator = ours.metadata["validator"][0]
    theirs_validator = theirs.metadata["validator"][0]
    for value, valid in values:
        for validator in (ours_validator, theirs_validator):
            if valid:
                validator(value)
            else:
                with pytest.raises(ValueError):
                    validator(value)


@pytest.mark.parametrize(
    "chat_template",
    [
        None,
        "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        "{{ messages | length }} {{ tools | default([]) }}",
        "{% if add_generation_prompt %}{{ 'x' | tojson }}{% endif %}",
    ],
)
def test_template_variables_match_the_framework(chat_template):
    assert _get_template_variables(chat_template) == framework_template_variables(chat_template)


def test_ports_do_not_import_config_helpers_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            if not node.module.startswith("transformers.utils"):
                continue
            for alias in node.names:
                if alias.name in {"interval", "_get_template_variables"}:
                    offenders.append(f"{path}:{node.lineno} {alias.name}")
    assert offenders == []
