# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned constants and small file helpers used by the ports."""

import ast
from pathlib import Path

import pytest
import transformers.utils as framework_utils
import transformers.utils.constants as framework_constants

from gptqmodel.models.ports.runtime import constants, io


def test_image_constants_match_the_framework():
    for name in (
        "IMAGENET_DEFAULT_MEAN",
        "IMAGENET_DEFAULT_STD",
        "IMAGENET_STANDARD_MEAN",
        "IMAGENET_STANDARD_STD",
        "OPENAI_CLIP_MEAN",
        "OPENAI_CLIP_STD",
    ):
        assert getattr(constants, name) == getattr(framework_constants, name), name


def test_processor_file_names_match_the_framework():
    for name in ("IMAGE_PROCESSOR_NAME", "PROCESSOR_NAME", "VIDEO_PROCESSOR_NAME"):
        assert getattr(constants, name) == getattr(framework_utils, name), name


def test_safe_load_json_file_reads_json_and_reports_invalid_content(tmp_path):
    valid = tmp_path / "config.json"
    valid.write_text('{"model_type": "demo"}', encoding="utf-8")
    assert io.safe_load_json_file(str(valid)) == {"model_type": "demo"}

    invalid = tmp_path / "broken.json"
    invalid.write_text("{not json", encoding="utf-8")
    with pytest.raises(OSError, match="not a valid JSON file"):
        io.safe_load_json_file(str(invalid))


MOVED_NAMES = {
    "IMAGENET_DEFAULT_MEAN",
    "IMAGENET_DEFAULT_STD",
    "IMAGENET_STANDARD_MEAN",
    "IMAGENET_STANDARD_STD",
    "IMAGE_PROCESSOR_NAME",
    "OPENAI_CLIP_MEAN",
    "OPENAI_CLIP_STD",
    "PROCESSOR_NAME",
    "VIDEO_PROCESSOR_NAME",
    "safe_load_json_file",
    "add_start_docstrings",
    "to_py_obj",
}


def test_ports_do_not_import_migrated_helpers_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            if not node.module.startswith("transformers"):
                continue
            for alias in node.names:
                if alias.name in MOVED_NAMES:
                    offenders.append(f"{path}:{node.lineno} {alias.name}")
    assert offenders == []
