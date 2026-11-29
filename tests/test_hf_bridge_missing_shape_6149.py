# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #6149: the HF bridge must not return a kernel it cannot validate.

Transformers/Optimum call ``hf_select_quant_linear{,_v2}`` once per checkpoint,
before any layer exists, and do not pass ``in_features``/``out_features``. With
no shape the bridge cannot check a grouped kernel's ``in_features %
group_size == 0`` contract. ``MarlinLinear`` has the highest AUTO rank, so the
old shape-blind path returned it even for SmolLM2 (hidden 576,
``group_size=128``) and its constructor crashed during layer replacement.

The bridge now refuses that unvalidatable selection with an actionable
``ValueError``. A caller that supplies the width keeps the previous selection,
and ``group_size=-1`` has no partial-group contract, so it still needs no
shape.
"""

from __future__ import annotations

import pytest

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.utils import importer
from gptqmodel.utils.backend import BACKEND


pytestmark = [pytest.mark.cpu]


@pytest.fixture
def marlin_auto(monkeypatch):
    """A deterministic Marlin-vs-Torch AUTO registry on any host.

    Marlin outranks the portable Torch kernel and its real ``validate`` (the
    ``in_features``/``group_size`` contract) still runs, but the device gate is
    stubbed so the selection logic is testable without CUDA.
    """

    monkeypatch.setattr(MarlinLinear, "SUPPORTS_DEVICES", [DEVICE.ALL], raising=False)
    monkeypatch.setattr(
        MarlinLinear, "cached_validate_once", classmethod(lambda cls: (True, None))
    )
    monkeypatch.setattr(
        MarlinLinear, "validate_device", classmethod(lambda cls, _device: None)
    )
    monkeypatch.setattr(
        importer,
        "AUTO_BACKEND_KERNEL_MAPPING",
        {
            METHOD.GPTQ: {
                FORMAT.GPTQ: {
                    BACKEND.MARLIN: MarlinLinear,
                    BACKEND.GPTQ_TORCH: TorchLinear,
                }
            }
        },
        raising=False,
    )
    importer.clear_validation_cache()
    yield
    importer.clear_validation_cache()


def _select(bridge: str, *, group_size: int = 128, **overrides):
    """Drive the bridge the way Transformers/Optimum does: no layer shape."""

    kwargs = {
        "bits": 4,
        "group_size": group_size,
        "desc_act": False,
        "sym": True,
        "device_map": {"": "cuda:0"},
        "pack": False,
    }
    kwargs.update(overrides)
    if bridge == "v1":
        return importer.hf_select_quant_linear(
            checkpoint_format="gptq",
            **kwargs,
        )
    return importer.hf_select_quant_linear_v2(
        format="gptq",
        quant_method="gptq",
        **kwargs,
    )


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_missing_in_features_refuses_unvalidatable_marlin(marlin_auto, bridge):
    """The shape-blind answer used to be Marlin, which rejects a partial group."""

    with pytest.raises(ValueError) as excinfo:
        _select(bridge)

    message = str(excinfo.value)
    assert "in_features" in message
    assert "out_features" in message
    assert "MarlinLinear" in message
    assert "group_size" in message
    # Name the upstream caller that currently omits the shape.
    assert "GptqQuantizer" in message
    # The remedy is explicit, not just "pass a shape".
    assert "GPTQModel.load" in message


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_out_features_alone_does_not_prove_the_group_contract(marlin_auto, bridge):
    """``in_features`` drives the partial-group check; ``out_features`` cannot."""

    with pytest.raises(ValueError, match="in_features"):
        _select(bridge, out_features=576)


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_supplied_in_features_keeps_the_previous_selection(marlin_auto, bridge):
    """A divisible width still selects Marlin; a partial group still skips it."""

    assert _select(bridge, in_features=896, out_features=896) is MarlinLinear
    assert _select(bridge, in_features=576, out_features=576) is TorchLinear


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_group_size_minus_one_still_returns_marlin(marlin_auto, bridge):
    """Per-channel encoding has no partial-group contract, so no shape is needed."""

    assert _select(bridge, group_size=-1) is MarlinLinear


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_a_shape_safe_kernel_needs_no_shape(marlin_auto, bridge):
    """A group size Marlin cannot encode falls through to the auto-padding kernel."""

    assert _select(bridge, group_size=16) is TorchLinear
