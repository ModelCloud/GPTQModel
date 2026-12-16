# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The configuration seam preserves framework identity and owns small helpers."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import transformers.configuration_utils as framework

from gptqmodel.models.ports import runtime


def test_configuration_seam_preserves_framework_config_identity():
    assert runtime.PreTrainedConfig is framework.PreTrainedConfig
    assert runtime.PretrainedConfig is framework.PreTrainedConfig
    assert runtime.SubConfigSpec is framework.SubConfigSpec


def test_framework_config_accepts_the_runtime_subconfig_spec():
    """A package copy of SubConfigSpec would be re-wrapped and break subconfigs."""

    class ChildConfig(framework.PreTrainedConfig):
        model_type = "runtime_seam_child"

    class ParentConfig(framework.PreTrainedConfig):
        sub_configs_defaults = {"child_config": runtime.SubConfigSpec(config_class=ChildConfig)}

    assert ParentConfig.sub_configs == {"child_config": ChildConfig}


def test_package_classproperty_evaluates_on_the_class():
    class Model:
        name = "demo"

        @runtime.classproperty
        def label(cls):
            return f"model:{cls.name}"

    assert Model.label == "model:demo"
    assert Model().label == "model:demo"


@pytest.mark.parametrize(
    "layer_types",
    [
        [],
        ["full_attention", "linear_attention", "indexed_attention", "other"],
        ["attention", "mamba", "deepseek_sparse_attention", "qwen_sparse_attention", "minimax_m3_sparse"],
    ],
)
def test_remap_legacy_layer_types_matches_framework(layer_types):
    assert runtime.remap_legacy_layer_types(layer_types) == framework.remap_legacy_layer_types(layer_types)


def test_remap_legacy_layer_types_updates_config_in_place():
    config = SimpleNamespace(layer_types=["attention", "mamba"], mtp_layer_types=["attention"])
    assert runtime.remap_legacy_layer_types(config=config) is None
    assert config.layer_types == ["full_attention", "linear_attention"]
    assert config.mtp_layer_types == ["full_attention"]

    with pytest.raises(ValueError, match="exactly one"):
        runtime.remap_legacy_layer_types(["attention"], config=SimpleNamespace())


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
