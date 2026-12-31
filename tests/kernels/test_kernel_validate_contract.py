# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The shared kernel ``validate()`` contract.

``verify_supports_params`` checks the ``TRAITS, SUPPORTS, CONSTRAINTS`` declarations against both
template bases (``BaseQuantLinear`` and, for grouped kernels,
``GroupedQuantLinear``) and keeps one message per template.
``GroupedQuantLinear._validate`` checks every ``dynamic`` rule for
group_size, then sym, then desc_act, and each field keeps its own message.
``BaseQuantLinear.validate`` runs the runtime probe before any kernel-specific
check that lives in a ``_validate`` override.
"""

from dataclasses import replace

import pytest
import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear import GroupedQuantLinear
from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVTritonLinear
from gptqmodel.nn_modules.qlinear.machete import MacheteLinear
from gptqmodel.nn_modules.qlinear.swordfish import AwqSwordfishLinear, SwordfishLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.utils.importer import iter_quant_linear_kernels


def _grouped_stand_in(name, **overrides):
    return type(name, (GroupedQuantLinear,), {
        "TRAITS": TorchLinear.TRAITS,
        "SUPPORTS": TorchLinear.SUPPORTS - {KERNEL_FEATURE.BACKEND_SELECTION},
        "CONSTRAINTS": replace(TorchLinear.CONSTRAINTS, **overrides),
    })


def test_every_discovered_kernel_declares_its_supports_contract():
    kernels = list(iter_quant_linear_kernels())
    assert kernels
    for cls in kernels:
        cls.verify_supports_params()


def test_base_template_requires_own_declaration():
    cls = type("NoDeclarations", (TorchLinear,), {})
    with pytest.raises(ValueError, match="NoDeclarations.TRAITS"):
        cls.verify_supports_params()


def test_grouped_template_reports_its_own_missing_declarations():
    cls = _grouped_stand_in("NoSym", sym=(), desc_act=())
    with pytest.raises(ValueError, match="grouped constraints"):
        cls.verify_supports_params()


def test_none_declaration_is_rejected_before_grouped_templates():
    with pytest.raises(ValueError, match="devices"):
        _grouped_stand_in("NoneDevices", devices=None, sym=())


def test_validate_raises_for_an_incomplete_kernel():
    cls = _grouped_stand_in("NoGroupSize", group_sizes=())
    with pytest.raises(ValueError, match="grouped constraints"):
        cls.validate(bits=4, group_size=128, desc_act=False, sym=True, pack_dtype=torch.int32)


_RESTRICTED = {"group_sizes": (-1, 128), "sym": (True,), "desc_act": (False,)}


@pytest.mark.parametrize(
    ("dynamic", "expected"),
    [
        (
            {"a": {}, "b": {"group_size": 32}},
            "only supports `(-1, 128)` group_size: actual group_size = `32` for layer `b`",
        ),
        (
            {"a": {"sym": False}, "b": {"group_size": 128}},
            "only supports sym `(True,)`: actual sym = `False` for layer `a`",
        ),
        (
            {"a": {"desc_act": True}},
            "only supports desc_act `(False,)`: actual desc_act = `True` for layer `a`",
        ),
        # Fields are checked in order across all layers: a group_size violation
        # on a later layer wins over a sym violation on an earlier one.
        (
            {"a": {"sym": False}, "b": {"group_size": 32}},
            "only supports `(-1, 128)` group_size: actual group_size = `32` for layer `b`",
        ),
        (
            {"a": {"desc_act": True}, "b": {"sym": False}},
            "only supports sym `(True,)`: actual sym = `False` for layer `b`",
        ),
        ({"a": {"group_size": -1}, "b": {}}, None),
    ],
)
def test_grouped_dynamic_rules_keep_field_specific_messages(dynamic, expected):
    cls = _grouped_stand_in("RestrictedGrouped", **_RESTRICTED)
    ok, err = cls.validate(
        bits=4, group_size=128, desc_act=False, sym=True, in_features=256, out_features=256,
        pack_dtype=torch.int32, dtype=torch.float16, dynamic=dynamic, device=DEVICE.CPU,
    )
    if expected is None:
        assert (ok, err) == (True, None)
        return
    assert ok is False
    assert isinstance(err, NotImplementedError)
    assert str(err) == f"{cls} {expected}"


@pytest.mark.parametrize("cls", [MacheteLinear, SwordfishLinear, AwqSwordfishLinear, AwqGEMVTritonLinear])
def test_runtime_probe_runs_before_kernel_specific_checks(cls, monkeypatch):
    # in/out features that every one of these kernels rejects in its own checks
    kwargs = {"bits": 4, "group_size": 128, "desc_act": False, "sym": True, "in_features": 4100,
              "out_features": 4100, "pack_dtype": torch.int32, "dtype": torch.float16, "device": None}
    monkeypatch.setattr(cls, "cached_validate_once", classmethod(lambda kernel: (True, None)))
    ok, err = cls.validate(**kwargs)
    assert ok is False and "probe" not in str(err)

    monkeypatch.setattr(cls, "cached_validate_once", classmethod(lambda kernel: (False, ImportError("probe"))))
    ok, err = cls.validate(**kwargs)
    assert ok is False
    assert isinstance(err, ImportError) and str(err) == "probe"
