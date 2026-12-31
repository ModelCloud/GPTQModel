# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ-specific OSAQ integration coverage."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.loop_processor import bind_resolved_module_config
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import (
    AWQConfig,
    CalibrationConfig,
    Fallback,
    FallbackStrategy,
    OSAQConfig,
)
from gptqmodel.quantization.osaq import osaq_preprocess
from gptqmodel.utils.load_policy import PlacementConfig


def _named_stub(name: str = "proj", layer_index: int = 0):
    return SimpleNamespace(
        name=name,
        full_name=name,
        layer_index=layer_index,
        state={},
    )


def test_awq_osaq_preserves_tp_padding_and_matches_unpadded_columns():
    generator = torch.Generator().manual_seed(2027)
    weight = torch.randn((4, 6), generator=generator)
    features = torch.randn((12, 6), generator=generator)
    padded_weight = torch.cat((weight, torch.zeros((4, 2))), dim=1)
    named = _named_stub()
    cfg = OSAQConfig(gamma=0.2, dtype="float64")
    processor = object.__new__(AWQProcessor)

    got = processor._apply_osaq_to_module(
        named,
        "proj",
        {"proj": features},
        padded_weight,
        6,
        cfg=cfg,
    )

    features64 = features.to(dtype=torch.float64)
    hessian = (features64.T @ features64) / float(features.shape[0])
    expected = osaq_preprocess(
        weight,
        hessian,
        gamma=cfg.gamma,
        temperature=cfg.temperature,
        mu1=cfg.mu1,
        mu2=cfg.mu2,
        work_dtype=torch.float64,
        hessian_scale=1.0,
    ).weight

    assert got.shape == padded_weight.shape
    assert torch.equal(got[:, :6], expected)
    assert torch.equal(got[:, 6:], torch.zeros((4, 2)))
    assert named.state["osaq_diagnostics"]["k"] > 0
    assert named.state["osaq_diagnostics"]["skipped"] is False


def test_awq_osaq_missing_zero_and_mismatched_features():
    generator = torch.Generator().manual_seed(2031)
    weight = torch.randn((4, 6), generator=generator)
    cfg = OSAQConfig(gamma=0.2, dtype="float64")
    processor = object.__new__(AWQProcessor)

    named = _named_stub()
    skipped_missing = processor._apply_osaq_to_module(
        named, "proj", None, weight, 6, cfg=cfg
    )
    assert torch.equal(skipped_missing, weight)
    assert named.state["osaq_diagnostics"]["reason"] == "missing_features"
    assert named.state["osaq_diagnostics"]["skipped"] is True

    named = _named_stub()
    zero_features = torch.zeros((12, 6))
    skipped_zero = processor._apply_osaq_to_module(
        named, "proj", {"proj": zero_features}, weight, 6, cfg=cfg
    )
    assert torch.equal(skipped_zero, weight)
    assert named.state["osaq_diagnostics"]["reason"] == "zero_energy"
    assert named.state["osaq_diagnostics"]["skipped"] is True

    named = _named_stub()
    with pytest.raises(ValueError, match="does not match module input width"):
        processor._apply_osaq_to_module(
            named,
            "proj",
            {"proj": torch.randn((12, 5))},
            weight,
            6,
            cfg=cfg,
        )


def _run_awq(weight, features, *, osaq=None, dynamic=None):
    model = nn.Module()
    model.proj = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    with torch.no_grad():
        model.proj.weight.copy_(weight)

    qcfg = AWQConfig(
        bits=4,
        group_size=4,
        sym=True,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
        fallback=Fallback(strategy=FallbackStrategy.RTN, threshold=False),
        osaq=osaq,
        dynamic=dynamic,
    )
    processor = AWQProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        gptq_model=SimpleNamespace(
            model=model,
            qlinear_kernel=AwqTorchLinear,
            rotary_embedding=None,
            lm_head="lm_head",
        ),
        model=model,
        calculate_w_wq_diff=False,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.log_new_row = lambda *args, **kwargs: None

    named = NamedModule(model.proj, "proj", "proj", 0)
    bind_resolved_module_config(named, qcfg.resolve_module_config("proj"))
    processor.apply_quant({"proj": named}, [], input_feat={"proj": features})
    return named.state["wq"].clone(), dict(named.state)


def test_awq_osaq_dynamic_disable_and_override():
    generator = torch.Generator().manual_seed(2039)
    weight = torch.randn((8, 8), generator=generator)
    features = torch.randn((24, 8), generator=generator)

    baseline_wq, baseline_state = _run_awq(weight, features)
    assert "osaq_diagnostics" not in baseline_state

    disabled_wq, disabled_state = _run_awq(
        weight,
        features,
        osaq=OSAQConfig(gamma=0.2),
        dynamic={"proj": {"osaq": False}},
    )
    assert torch.equal(disabled_wq, baseline_wq)
    assert "osaq_diagnostics" not in disabled_state

    enabled_wq, enabled_state = _run_awq(
        weight,
        features,
        dynamic={"proj": {"osaq": {"gamma": 0.2, "temperature": 0.1}}},
    )
    assert enabled_state["osaq_diagnostics"]["k"] > 0
    assert not torch.equal(enabled_wq, baseline_wq)

    override_wq, override_state = _run_awq(
        weight,
        features,
        osaq=OSAQConfig(gamma=0.5, temperature=0.4),
        dynamic={"proj": {"osaq": {"gamma": 0.2, "temperature": 0.1}}},
    )
    reference_wq, _ = _run_awq(
        weight, features, osaq=OSAQConfig(gamma=0.2, temperature=0.1)
    )
    assert torch.equal(override_wq, reference_wq)
    assert override_state["osaq_diagnostics"]["k"] > 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_awq_osaq_mps_default_precision_matches_cpu():
    features = torch.tensor([[1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
    weight = torch.tensor([[4., 1., -1.]])
    processor = object.__new__(AWQProcessor)

    def correct(device):
        return processor._apply_osaq_to_module(
            _named_stub(), "proj", {"proj": features.to(device)}, weight.to(device), 3, cfg=OSAQConfig(),
        )

    expected = correct("cpu")
    assert not torch.equal(expected, weight)
    actual = correct("mps")
    assert actual.device.type == "mps" and actual.dtype == weight.dtype
    assert torch.equal(actual.cpu(), expected)
