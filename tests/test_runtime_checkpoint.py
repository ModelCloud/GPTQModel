# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The checkpoint-conversion seam keeps modeling code off framework imports."""

import ast
from pathlib import Path

import transformers.conversion_mapping as framework_conversion
import transformers.core_model_loading as framework_core

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import checkpoint


_SEAM_NAMES = (
    "Chunk",
    "Concatenate",
    "ConversionOps",
    "Interleave",
    "MergeModulelist",
    "PrefixChange",
    "Split",
    "Transpose",
    "WeightConverter",
    "WeightRenaming",
    "apply_renamings",
    "build_glob_alternation",
    "get_checkpoint_conversion_mapping",
    "register_checkpoint_conversion_mapping",
)


def test_checkpoint_seam_reexports_the_framework_objects():
    for name in _SEAM_NAMES:
        assert hasattr(checkpoint, name), name
        assert hasattr(runtime, name), name
        framework_object = getattr(framework_core, name, None)
        if framework_object is None:
            framework_object = getattr(framework_conversion, name)
        assert getattr(checkpoint, name) is framework_object, name
        assert getattr(runtime, name) is framework_object, name


def test_modeling_code_imports_checkpoint_conversions_from_the_runtime():
    offenders = []
    seam = Path("gptqmodel/models/ports/runtime/checkpoint.py").resolve()
    for root in ("gptqmodel/models", "gptqmodel/utils"):
        for path in sorted(Path(root).rglob("*.py")):
            if path.resolve() == seam:
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.module is None:
                    continue
                if node.module in ("transformers.core_model_loading", "transformers.conversion_mapping"):
                    offenders.append(f"{path}:{node.lineno} {node.module}")
    assert offenders == []
