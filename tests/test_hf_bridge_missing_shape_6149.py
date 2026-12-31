# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #6149: the HF bridge must not return a kernel it cannot validate.

Transformers/Optimum call ``hf_select_quant_linear{,_v2}`` once per checkpoint,
before any layer exists, and do not pass ``in_features``/``out_features``. With
no shape the bridge cannot check a grouped kernel's ``in_features %
group_size == 0`` contract. ``MarlinLinear`` has the highest AUTO rank, so the
old shape-blind path returned it even for SmolLM2 (hidden 576,
``group_size=128``) and its constructor crashed during layer replacement.

The first guard refused that selection with a ``ValueError``. That also refused
every group-aligned checkpoint and broke plain-HF loading (#6326). An AUTO
selection without a width now returns a per-layer dispatcher: a partial group
still gets the portable auto-padding Torch kernel, while a group-aligned width
keeps the AUTO kernel (#6336). A caller that supplies the width keeps the
previous selection, and ``group_size=-1`` has no partial-group contract, so it
still needs no shape.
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

    from dataclasses import replace
    monkeypatch.setattr(MarlinLinear, "CONSTRAINTS", replace(MarlinLinear.CONSTRAINTS, devices=[DEVICE.ALL]))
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
def test_missing_in_features_dispatches_per_layer(marlin_auto, bridge):
    """A shape-blind AUTO call must build both aligned and partial-group layers.

    Transformers/Optimum always omit the width. Returning Marlin could crash on
    a partial group, but raising breaks every plain-HF load (#6326). The
    portable Torch kernel pads a partial group, so it builds both cases; the
    aligned width keeps the faster AUTO kernel instead of downgrading every
    layer (#6336).
    """

    selected = _select(bridge)

    assert selected.kernel_for_width(896) is MarlinLinear
    assert selected.kernel_for_width(576) is TorchLinear


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_out_features_alone_does_not_prove_the_group_contract(marlin_auto, bridge):
    """``in_features`` drives the partial-group check; ``out_features`` cannot."""

    selected = _select(bridge, out_features=576)

    # The width is still unknown at construction time, so the safe kernel wins.
    assert selected.kernel_for_width(None) is TorchLinear
    assert selected.kernel_for_width(576) is TorchLinear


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
