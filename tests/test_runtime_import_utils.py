# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned availability checks and ``GeneralInterface``."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
import transformers.utils.import_utils as framework
from transformers.utils.generic import GeneralInterface as FrameworkGeneralInterface

from gptqmodel.models.ports.runtime import generic, import_utils


AVAILABILITY_CHECKS = (
    "is_flash_attn_2_available",
    "is_torch_available",
    "is_torch_distributed_available",
    "is_vision_available",
    "is_torchvision_available",
    "is_torchvision_v2_available",
    "is_torch_xpu_available",
    "is_torch_flex_attn_available",
    "is_torchdynamo_exporting",
    "is_timm_available",
    "is_mistral_common_available",
    "is_mlx_available",
    "is_num2words_available",
    "is_soundfile_available",
)


@pytest.mark.parametrize("name", AVAILABILITY_CHECKS)
def test_availability_matches_the_framework(name):
    assert getattr(import_utils, name)() == getattr(framework, name)(), name


def test_platform_and_versioned_availability_matches_the_framework():
    assert import_utils.is_rocm_platform() == framework.is_rocm_platform()
    assert import_utils.is_torchcodec_available() == framework.is_torchcodec_available()
    for version in ("0.0.0", "0.29.0", "99.0.0"):
        assert import_utils.is_torchvision_greater_or_equal(version) == framework.is_torchvision_greater_or_equal(
            version
        )
        assert import_utils.is_torchcodec_greater_or_equal(version) == framework.is_torchcodec_greater_or_equal(
            version
        )
    for decode in ("image", "audio", "video"):
        assert import_utils.is_torchcodec_usable(decode) == framework.is_torchcodec_usable(decode)


@pytest.mark.parametrize("version", ["2.0.0", "2.6.0", "99.0.0"])
def test_torch_version_comparisons_match_the_framework(version):
    for accept_dev in (False, True):
        assert import_utils.is_torch_greater_or_equal(version, accept_dev) == framework.is_torch_greater_or_equal(
            version, accept_dev
        )
        assert import_utils.is_torch_less_or_equal(version, accept_dev) == framework.is_torch_less_or_equal(
            version, accept_dev
        )


def test_requires_wraps_functions_and_marks_classes():
    @import_utils.requires(backends=("torch",))
    def add(a, b):
        return a + b

    assert add(1, 2) == 3
    assert add.__backends == ("torch",)

    class Processor:
        pass

    assert import_utils.requires(backends=("vision",))(Processor) is Processor
    assert Processor.__backends == ("vision",)

    with pytest.raises(ValueError, match="Unknown backend"):
        import_utils.requires(backends=("missing",))


def test_requires_backends_accepts_available_backends():
    import_utils.requires_backends(object(), ["torch", "vision"])
    with pytest.raises(ValueError, match="Unknown backend"):
        import_utils.requires_backends(object(), ["missing"])


def test_general_interface_matches_the_framework():
    ours = generic.GeneralInterface()
    theirs = FrameworkGeneralInterface()

    for interface in (ours, theirs):
        interface["shared"] = 1
    assert list(ours.keys()) == list(theirs.keys()) == ["shared"]
    assert len(ours) == len(theirs)

    class Registry(generic.GeneralInterface):
        _global_mapping = {}

    class FrameworkRegistry(FrameworkGeneralInterface):
        _global_mapping = {}

    Registry.register("registered", lambda: "ok")
    FrameworkRegistry.register("registered", lambda: "ok")
    assert Registry().valid_keys() == FrameworkRegistry().valid_keys()
    local = Registry()
    local["registered"] = lambda: "override"
    assert local["registered"]() == "override"
    del local["registered"]
    assert local["registered"]() == "ok"


def test_config_format_is_independent_of_installed_versions(monkeypatch):
    from gptqmodel_torch.runtime import import_utils as leaf

    monkeypatch.setattr(leaf, "_package_version", lambda name: "99.0.0")
    assert import_utils.config_format_version() == "5.26.0"


def test_torch_and_numpy_type_helpers():
    assert generic.is_torch_device(torch.device("cpu"))
    assert not generic.is_torch_device("cpu")
    assert generic.is_torch_dtype("float32")
    assert generic.is_torch_dtype(torch.float32)
    assert not generic.is_torch_dtype("not_a_dtype")
    assert generic.is_torch_tensor(torch.zeros(1))
    assert not generic.is_torch_tensor([0])
    assert generic.is_numpy_array(np.zeros(1))
    assert not generic.is_numpy_array([0])


MOVED_NAMES = set(AVAILABILITY_CHECKS) | {
    "GeneralInterface",
    "is_numpy_array",
    "is_torch_device",
    "is_torch_dtype",
    "is_torch_tensor",
    "requires",
    "requires_backends",
}


def test_ports_do_not_import_availability_helpers_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            if not node.module.startswith("transformers.utils"):
                continue
            for alias in node.names:
                if alias.name in MOVED_NAMES:
                    offenders.append(f"{path}:{node.lineno} {alias.name}")
    assert offenders == []
