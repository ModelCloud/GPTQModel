# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""FlatQuant config, kernel, processor registration and checkpoint layout."""

from __future__ import annotations

import pytest
import torch

from gptqmodel import QuantizeConfig
from gptqmodel.looper.flatquant_processor import FlatQuantProcessor
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.qlinear._checkpoint_layout import (
    DimensionRule,
    flatquant_tensor_rules,
)
from gptqmodel.nn_modules.qlinear.flatquant import FlatQuantLinear
from gptqmodel.quantization import flatquant_codec as codec
from gptqmodel.quantization.config import FORMAT, METHOD, FlatQuantConfig
from gptqmodel.utils.backend import BACKEND, normalize_backend
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def test_config_defaults_and_validation():
    config = FlatQuantConfig()
    assert config.method is METHOD.FLATQUANT
    assert config.format is FORMAT.FLATQUANT
    assert config.bits == 4
    assert config.a_bits == 4
    assert config.group_size == -1
    assert config.desc_act is False
    assert config.sym is True
    assert config.epochs == 15
    assert config.lr == pytest.approx(5e-3)
    assert config.clip_lr == pytest.approx(5e-2)
    assert config.weight_decay == pytest.approx(0.0)
    assert config.micro_batch == 4
    assert config.transform_init == "random"
    assert config.seed == 0
    assert config.clip_init_logit == pytest.approx(4.0)
    assert config.diag_init == "smoothquant"
    assert config.alpha == pytest.approx(0.3)
    assert config.lwc is True
    assert config.lac is True
    assert config.share_qkv is True
    assert config.share_gate_up is True
    assert config.warmup_steps == 0
    assert config.layout_version == "flatquant-v1"
    assert config.offload_to_disk is False
    assert config.lm_head is False

    for bits in (2, 3, 4, 8):
        assert FlatQuantConfig(bits=bits).bits == bits
    for bad in (1, 5, 6, 7, 16, 2.5, True):
        with pytest.raises((ValueError, TypeError)):
            FlatQuantConfig(bits=bad)
    for a_bits in (2, 3, 4, 8, 16):
        assert FlatQuantConfig(a_bits=a_bits).a_bits == a_bits
    for bad in (1, 5, 6, 32, 2.5, True):
        with pytest.raises((ValueError, TypeError)):
            FlatQuantConfig(a_bits=bad)
    for bad in (0, -2, 1.5, True):
        with pytest.raises((ValueError, TypeError)):
            FlatQuantConfig(group_size=bad)
    assert FlatQuantConfig(group_size=128).group_size == 128
    with pytest.raises(ValueError):
        FlatQuantConfig(desc_act=True)
    with pytest.raises(ValueError):
        FlatQuantConfig(sym=False)
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(transform_init="orthogonal")
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(diag_init="zero")
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(lwc="yes")
    with pytest.raises(ValueError):
        FlatQuantConfig(lr=0.0)
    with pytest.raises(ValueError):
        FlatQuantConfig(clip_lr=-1.0)
    with pytest.raises(ValueError):
        FlatQuantConfig(weight_decay=-0.1)
    with pytest.raises(ValueError):
        FlatQuantConfig(epochs=-1)
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(micro_batch=0)
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(alpha=-0.1)
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(alpha=1.5)
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(clip_init_logit=float("nan"))
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(warmup_steps=-1)
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(seed=-1)
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(layout_version="flatquant-v0")
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(lm_head=True)


def test_config_serialization_and_factory_dispatch():
    config = FlatQuantConfig(
        bits=3,
        a_bits=8,
        group_size=64,
        epochs=4,
        lr=1e-3,
        clip_lr=2e-3,
        weight_decay=1e-4,
        micro_batch=2,
        transform_init="identity",
        seed=3,
        clip_init_logit=2.5,
        diag_init="ones",
        alpha=0.6,
        lwc=False,
        lac=False,
        share_qkv=False,
        share_gate_up=False,
        warmup_steps=2,
    )
    payload = config.to_dict()
    assert payload["method"] == "flatquant"
    assert payload["format"] == "flatquant"
    assert payload["a_bits"] == 8
    assert payload["layout_version"] == "flatquant-v1"
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, FlatQuantConfig)
    assert reloaded.to_dict() == payload

    direct = QuantizeConfig(method="flatquant", bits=4, a_bits=4, group_size=-1)
    assert isinstance(direct, FlatQuantConfig)
    assert direct.method is METHOD.FLATQUANT
    assert direct.format is FORMAT.FLATQUANT


def test_dynamic_overrides_only_bits():
    config = FlatQuantConfig(bits=4, dynamic={r"+:.*down.*": {"bits": 2}})
    assert config.dynamic[r"+:.*down.*"]["bits"] == 2
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(dynamic={r"+:.*down.*": {"group_size": 64}})
    with pytest.raises((ValueError, TypeError)):
        FlatQuantConfig(dynamic={r"+:.*down.*": {"bits": 5}})


def test_kernel_selection_and_declarations():
    kernel = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.FLATQUANT,
        quant_method=METHOD.FLATQUANT,
        pack=True,
    )
    assert kernel is FlatQuantLinear
    assert FlatQuantLinear.CONSTRAINTS.methods == (METHOD.FLATQUANT,)
    assert FlatQuantLinear.CONSTRAINTS.bits == (2, 3, 4, 8)
    assert FlatQuantLinear.CONSTRAINTS.sym == (True,)
    assert FlatQuantLinear.CONSTRAINTS.desc_act == (False,)
    assert FlatQuantLinear.CONSTRAINTS.backends == (BACKEND.FLATQUANT_TORCH,)
    assert BACKEND.FLATQUANT_TORCH.value == "flatquant_torch"
    assert any(cls is FlatQuantLinear for cls in iter_quant_linear_kernels())
    assert normalize_backend("torch", quant_method=METHOD.FLATQUANT) is BACKEND.FLATQUANT_TORCH
    FlatQuantLinear.verify_supports_params()


def test_kernel_validation_rejects_unsupported_options():
    ok, err = FlatQuantLinear.validate(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        a_bits=4,
    )
    assert ok and err is None
    for kwargs in (
        {"desc_act": True},
        {"group_size": 0},
        {"group_size": -2},
        {"bits": 5},
        {"a_bits": 5},
        {"sym": False},
    ):
        args = {
            "bits": 4,
            "group_size": -1,
            "desc_act": False,
            "sym": True,
            "pack_dtype": torch.int32,
            "dtype": torch.float32,
            "a_bits": 4,
        }
        args.update(kwargs)
        ok, err = FlatQuantLinear.validate(**args)
        assert not ok and isinstance(err, (NotImplementedError, ValueError, TypeError)), kwargs


def test_processor_plan_registration():
    config = FlatQuantConfig(bits=4, a_bits=4, group_size=-1)
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.FLATQUANT,
        pack_backend=BACKEND.FLATQUANT_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.FLATQUANT
    assert plan.format is FORMAT.FLATQUANT
    assert plan.processors == (ProcessorStep.FLATQUANT,)
    assert processor_class(ProcessorStep.FLATQUANT) is FlatQuantProcessor
    assert FlatQuantProcessor.method is METHOD.FLATQUANT
    assert FlatQuantProcessor.format is FORMAT.FLATQUANT
    assert FlatQuantProcessor.name() == "flatquant"


def test_checkpoint_tensor_rules_and_linear_buffers():
    rules = flatquant_tensor_rules(
        {
            "in_features": 16,
            "out_features": 8,
            "bits": 4,
            "a_bits": 4,
            "group_size": 8,
            "sym": True,
            "bias": True,
        }
    )
    assert rules["fq_codes"].shape == (
        DimensionRule.exact(8),
        DimensionRule.exact(codec.packed_bytes(16, 4)),
    )
    assert rules["fq_codes"].dtypes == frozenset({torch.uint8})
    assert rules["fq_scales"].shape == (DimensionRule.exact(8), DimensionRule.exact(2))
    assert rules["fq_scales"].dtypes == frozenset({torch.float16})
    assert rules["fq_left"].shape == (DimensionRule.exact(4), DimensionRule.exact(4))
    assert rules["fq_left"].dtypes == frozenset({torch.float16})
    assert rules["fq_right"].shape == (DimensionRule.exact(4), DimensionRule.exact(4))
    assert rules["fq_right"].dtypes == frozenset({torch.float16})
    assert rules["fq_diag"].shape == (DimensionRule.exact(16),)
    assert rules["fq_diag"].dtypes == frozenset({torch.float16})
    assert rules["fq_act_clip"].shape == (DimensionRule.exact(2),)
    assert rules["fq_act_clip"].dtypes == frozenset({torch.float16})
    assert rules["bias"].shape == (DimensionRule.exact(8),)
    assert rules["bias"].dtypes == frozenset({torch.float32})

    module = FlatQuantLinear(
        bits=4,
        in_features=16,
        out_features=8,
        bias=True,
        group_size=8,
        desc_act=False,
        sym=True,
        a_bits=4,
        format=FORMAT.FLATQUANT,
        backend=BACKEND.FLATQUANT_TORCH,
    )
    assert module.fq_codes.dtype == torch.uint8
    assert module.fq_scales.dtype == torch.float16
    assert module.fq_left.shape == (4, 4)
    assert module.fq_right.shape == (4, 4)
    assert module.fq_diag.shape == (16,)
    assert module.fq_act_clip.shape == (2,)
    assert module.bias.dtype == torch.float32
    assert "weight" not in module.state_dict()
    assert "fq_codes" in module.CHECKPOINT_REQUIRED_BUFFERS

    biasless = FlatQuantLinear(
        bits=4,
        in_features=16,
        out_features=8,
        bias=False,
        group_size=8,
        desc_act=False,
        sym=True,
        a_bits=4,
        format=FORMAT.FLATQUANT,
        backend=BACKEND.FLATQUANT_TORCH,
    )
    assert biasless.bias is None
    assert "bias" not in biasless.state_dict()
