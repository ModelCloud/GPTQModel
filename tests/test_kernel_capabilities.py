# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import FrozenInstanceError

import pytest
import torch

from gptqmodel import KERNEL_FEATURE, KERNEL_TRAIT, Flash4Attn, GPTQModel
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear import GroupedQuantLinear, PackedGroupedQuantLinear, WeightOnlyQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.importer import _supports_pack_api, get_kernel_inventory
from scripts.kernel_capabilities import DOC, markdown


def test_inventory_contract():
    kernels = get_kernel_inventory()
    assert kernels
    for kernel in kernels:
        caps = kernel.capabilities()
        assert {"TRAITS", "SUPPORTS", "CONSTRAINTS"} <= vars(kernel).keys()
        assert not any(key.startswith("SUPPORTS_") for key in vars(kernel))
        for trait, base in ((KERNEL_TRAIT.GROUPED, GroupedQuantLinear),
                            (KERNEL_TRAIT.PACKED_GROUPED, PackedGroupedQuantLinear),
                            (KERNEL_TRAIT.WEIGHT_ONLY, WeightOnlyQuantLinear)):
            assert caps.has_trait(trait) == issubclass(kernel, base), kernel
        assert caps.supports_feature(KERNEL_FEATURE.BACKEND_SELECTION)
        assert kernel.supports(KERNEL_FEATURE.RAW_PACKING) == _supports_pack_api(kernel), kernel
        assert caps.constraints.devices and caps.constraints.bits


def test_matrix_is_current():
    assert DOC.read_text() == markdown()


def test_discovery_and_immutability():
    caps = GPTQModel.kernel_capabilities("torch")
    assert caps == TorchLinear.capabilities()
    assert TorchLinear in GPTQModel.list_kernels(
        supports=[KERNEL_FEATURE.RAW_PACKING], traits=[KERNEL_TRAIT.GROUPED],
        bits=4, device="cpu", dtype=torch.float16,
    )
    assert not GPTQModel.list_kernels(bits=99)
    assert DEVICE.CPU in caps.constraints.devices
    with pytest.raises(TypeError):
        caps.constraints.formats[FORMAT.GPTQ] = 0
    with pytest.raises(FrozenInstanceError):
        caps.constraints.bits = (99,)


def test_compatibility_collects_independent_failures():
    report = GPTQModel.compatibility("llama", backend="torch", device="cpu", dtype=torch.float16)
    assert report.compatible and report.kernel is TorchLinear
    report = GPTQModel.compatibility("unknown_arch", backend="torch", device="cpu", bits=13)
    assert not report.compatible
    assert [i.component for i in report.issues] == ["model", "kernel"]
    assert "unknown_arch" in report.explain()
    assert "bits" in report.explain()

def test_attn_rejection_is_separate_from_kernel_selection():
    report = GPTQModel.compatibility(
        "llama", backend="torch", attn=Flash4Attn(), device="cpu", dtype=torch.float16,
    )
    assert report.kernel is TorchLinear
    assert not report.compatible
    assert [issue.component for issue in report.issues] == ["attn"]
