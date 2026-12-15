# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned configuration seam preserves framework config identity."""

import ast
from pathlib import Path

import transformers.configuration_utils as framework

from gptqmodel.models.ports import runtime


def test_configuration_seam_preserves_framework_identity():
    assert runtime.PreTrainedConfig is framework.PreTrainedConfig
    assert runtime.PretrainedConfig is framework.PreTrainedConfig
    assert runtime.SubConfigSpec is framework.SubConfigSpec
    assert runtime.classproperty is framework.classproperty
    assert runtime.remap_legacy_layer_types is framework.remap_legacy_layer_types


def test_ports_do_not_import_configuration_utils_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        if "gptqmodel/models/ports/runtime/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.configuration_utils":
                offenders.append(f"{path}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module == "transformers":
                for alias in node.names:
                    if alias.name in {"PreTrainedConfig", "PretrainedConfig", "SubConfigSpec"}:
                        offenders.append(f"{path}:{node.lineno}:{alias.name}")
    assert offenders == []
