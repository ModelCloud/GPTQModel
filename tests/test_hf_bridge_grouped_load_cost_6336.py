# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #6336: a shape-blind grouped GPTQ load must not downgrade every layer.

#6327 fixed #6149 by returning the portable auto-padding Torch kernel for a
shape-blind AUTO selection. Transformers/Optimum never pass ``in_features``,
so that fallback applied to every layer of every grouped checkpoint: Marlin
(CUDA) and ``TorchCpuAvx512Linear`` (CPU) were replaced by ``TorchLinear`` even
for group-aligned models. On CUDA that costs 1.3-2.5x decode and 1.5-2x
prefill throughput; on CPU the portable Torch kernel also runs
``torch.compile`` for every layer during ``post_init``, so the load itself
gets slower as the layer count grows.

The bridge now returns a per-layer dispatcher: the already-selected AUTO
kernel for widths whose group is complete, and the pre-selected auto-padding
kernel only for a partial group. These tests pin the structural contract --
one dispatcher, two kernel selections per checkpoint independent of the layer
count, and no re-selection per module -- instead of a wall-clock threshold.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear, marlin_import_exception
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
        return importer.hf_select_quant_linear(checkpoint_format="gptq", **kwargs)
    return importer.hf_select_quant_linear_v2(
        format="gptq",
        quant_method="gptq",
        **kwargs,
    )


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_shape_blind_selection_is_a_per_layer_dispatcher(marlin_auto, bridge):
    """A group-aligned width must keep the AUTO kernel; a partial group may not."""

    selected = _select(bridge)

    # Not a blanket downgrade to the auto-padding kernel...
    assert selected is not TorchLinear
    assert selected is not MarlinLinear
    # ...and not a blanket Marlin selection either: both widths are buildable.
    assert selected.kernel_for_width(128) is MarlinLinear
    assert selected.kernel_for_width(896) is MarlinLinear
    assert selected.kernel_for_width(576) is TorchLinear
    # Without a width the bridge cannot prove the group is complete.
    assert selected.kernel_for_width(None) is TorchLinear


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_kernel_selection_is_constant_per_checkpoint_not_per_layer(
    monkeypatch, marlin_auto, bridge
):
    """#6336: the expensive selection runs once, not once per replaced layer."""

    calls = []
    real_select = importer.select_quant_linear

    def recording_select(**kwargs):
        calls.append(kwargs.get("backend"))
        return real_select(**kwargs)

    monkeypatch.setattr(importer, "select_quant_linear", recording_select)

    selected = _select(bridge)
    # AUTO plus the one pre-selected auto-padding fallback.
    assert len(calls) == 2

    for width in range(128, 128 * 33, 128):
        assert selected.kernel_for_width(width) is MarlinLinear
    for width in (100, 576, 704, 960):
        assert selected.kernel_for_width(width) is TorchLinear

    # Per-layer decisions reuse both classes; they never re-run selection.
    assert len(calls) == 2


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_dispatcher_isinstance_covers_both_built_kernels(marlin_auto, bridge):
    """Optimum's ``isinstance``/``get_layers`` must see the real layers."""

    selected = _select(bridge)

    assert isinstance(object.__new__(MarlinLinear), selected)
    assert isinstance(object.__new__(TorchLinear), selected)
    assert not isinstance(torch.nn.Module(), selected)


@pytest.mark.parametrize("bridge", ["v1", "v2"])
def test_dispatcher_respects_out_features_divisibility(monkeypatch, marlin_auto, bridge):
    """The AUTO kernel's declared width contract must route a layer away.

    ``PackedGroupedQuantLinear.validate`` enforces
    ``CONSTRAINTS.out_features_divisible_by`` (the CPU AVX512 kernel requires a
    32-aligned ``out_features``) as well as the partial-group rule. A
    shape-blind bridge selection cannot check it, so the per-layer dispatcher
    must: otherwise a model with an intermediate width of 1744 crashes during
    layer replacement instead of using the portable Torch kernel.
    """

    from dataclasses import replace
    monkeypatch.setattr(MarlinLinear, "CONSTRAINTS", replace(MarlinLinear.CONSTRAINTS, out_features_divisible_by=[32]))
    selected = _select(bridge)

    assert selected.kernel_for_width(128, 896) is MarlinLinear
    assert selected.kernel_for_width(128, 1744) is TorchLinear


@pytest.mark.parametrize("bridge", ["v1", "v2"])
@pytest.mark.skipif(
    marlin_import_exception is not None,
    reason="constructing the AUTO kernel needs the Marlin CUDA extension",
)
def test_dispatcher_reads_out_features_positionally(marlin_auto, monkeypatch, bridge):
    """Optimum constructs the class with every argument positional."""

    from dataclasses import replace
    monkeypatch.setattr(MarlinLinear, "CONSTRAINTS", replace(MarlinLinear.CONSTRAINTS, out_features_divisible_by=[32]))
    selected = _select(bridge)

    assert type(selected(4, 128, False, True, 128, 896, False)) is MarlinLinear
    assert type(selected(4, 128, False, True, 128, 1744, False)) is TorchLinear


@pytest.fixture(scope="module")
def tiny_aligned_gptq_checkpoint(tmp_path_factory):
    """A one-layer MPT (d_model 32) quantized with group_size 16 (aligned)."""

    from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig, QuantizeConfig
    from tests.test_checkpoint_compat import MPT_CALIBRATION_TEXT, _build_tiny_mpt

    root = tmp_path_factory.mktemp("aligned_gptq_6336")
    source = _build_tiny_mpt(str(root / "source"))
    model = GPTQModel.load(
        source,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
        quantization=QuantizeConfig(bits=4, group_size=16, offload=OffloadConfig(enabled=False)),
    )
    model.quantize(CalibrationConfig(dataset=[MPT_CALIBRATION_TEXT] * 4, batch_size=1))
    saved = root / "saved"
    model.save(str(saved))
    return saved


def test_plain_hf_load_keeps_the_auto_kernel_for_aligned_layers(
    tiny_aligned_gptq_checkpoint,
):
    """The end-to-end path must not build the portable Torch kernel per layer.

    On ``main`` every layer came back as ``TorchLinear``. The AUTO kernel for
    this host is computed independently so the assertion is host-agnostic.
    """

    from transformers import AutoModelForCausalLM

    try:
        auto_kernel = importer.select_quant_linear(
            bits=4,
            group_size=16,
            desc_act=False,
            sym=True,
            device=DEVICE.CPU,
            backend=BACKEND.AUTO,
            format=FORMAT.GPTQ,
            quant_method=METHOD.GPTQ,
            pack=False,
            pack_dtype=torch.int32,
        )
    except Exception as exc:  # pragma: no cover - host without a CPU GPTQ kernel
        pytest.skip(f"no AUTO GPTQ kernel on this host: {exc}")

    # ``marlin_auto`` patches the process-wide AUTO map; ``build_kernel_support_maps``
    # caches it, so a later test in the same session can still see Marlin as the
    # AUTO kernel on a host that cannot construct it.
    if auto_kernel is MarlinLinear and marlin_import_exception is not None:
        pytest.skip("the AUTO kernel for this host needs the Marlin CUDA extension")
    if auto_kernel is TorchLinear:
        pytest.skip("this host's AUTO GPTQ kernel is already the portable Torch kernel")

    model = AutoModelForCausalLM.from_pretrained(str(tiny_aligned_gptq_checkpoint))
    loaded = {
        type(module) for module in model.modules() if hasattr(module, "qweight")
    }

    assert loaded == {auto_kernel}
