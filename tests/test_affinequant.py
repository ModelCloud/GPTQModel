# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AffineQuant config, kernel, processor registration and checkpoint layout."""

from __future__ import annotations

import pytest
import torch

from gptqmodel import QuantizeConfig
from gptqmodel.looper.affinequant_processor import AffineQuantProcessor
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.qlinear._checkpoint_layout import (
    DimensionRule,
    affinequant_tensor_rules,
)
from gptqmodel.nn_modules.qlinear.affinequant import AffineQuantLinear
from gptqmodel.quantization.affinequant_codec import (
    LAYOUT_VERSION,
    packed_bytes,
    packed_zero_bytes,
)
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    AffineQuantConfig,
)
from gptqmodel.utils.backend import BACKEND, normalize_backend
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear


def test_config_defaults_and_validation():
    config = AffineQuantConfig()
    assert config.method is METHOD.AFFINEQUANT
    assert config.format is FORMAT.AFFINEQUANT
    assert config.bits == 4
    assert config.group_size == 128
    assert config.desc_act is False
    assert config.sym is False
    assert config.alpha == pytest.approx(0.5)
    assert config.stability_factor == pytest.approx(1.0)
    assert config.epochs == 10
    assert config.let_lr == pytest.approx(5e-3)
    assert config.lwc_lr == pytest.approx(1e-2)
    assert config.weight_decay == pytest.approx(0.0)
    assert config.micro_batch == 2
    assert config.lwc is True
    assert config.use_matrix is True
    assert config.use_shift is True
    assert config.aug_loss is False
    assert config.mask_block_size is None
    assert config.layout_version == LAYOUT_VERSION == "affinequant-v2"
    assert config.offload_to_disk is False
    assert config.lm_head is False
    legacy = AffineQuantConfig(layout_version="affinequant-v1", use_matrix=False)
    assert legacy.layout_version == "affinequant-v1"
    assert legacy.use_matrix is False

    for bits in (2, 3, 4, 8):
        assert AffineQuantConfig(bits=bits).bits == bits
    for bad in (1, 5, 6, 7, 16, 2.5, True):
        with pytest.raises((ValueError, TypeError)):
            AffineQuantConfig(bits=bad)
    for bad in (0, -2):
        with pytest.raises(ValueError):
            AffineQuantConfig(group_size=bad)
    assert AffineQuantConfig(group_size=-1).group_size == -1
    with pytest.raises(ValueError):
        AffineQuantConfig(desc_act=True)
    with pytest.raises((ValueError, TypeError)):
        AffineQuantConfig(sym="yes")
    with pytest.raises(ValueError):
        AffineQuantConfig(alpha=-0.1)
    with pytest.raises(ValueError):
        AffineQuantConfig(stability_factor=0.0)
    with pytest.raises(ValueError):
        AffineQuantConfig(stability_factor=1.5)
    with pytest.raises(ValueError):
        AffineQuantConfig(epochs=-1)
    with pytest.raises((TypeError, ValueError)):
        AffineQuantConfig(micro_batch=0)
    with pytest.raises((TypeError, ValueError)):
        AffineQuantConfig(use_matrix="yes")
    with pytest.raises((TypeError, ValueError)):
        AffineQuantConfig(mask_block_size=0)
    with pytest.raises((TypeError, ValueError)):
        AffineQuantConfig(layout_version="affinequant-v0")
    with pytest.raises((TypeError, ValueError)):
        AffineQuantConfig(lm_head=True)


def test_config_serialization_and_factory_dispatch():
    config = AffineQuantConfig(
        bits=3,
        group_size=64,
        sym=True,
        alpha=0.25,
        stability_factor=0.05,
        epochs=4,
        let_lr=1e-3,
        lwc_lr=2e-3,
        weight_decay=1e-4,
        micro_batch=1,
        lwc=False,
        use_matrix=False,
        use_shift=False,
        aug_loss=True,
        mask_block_size=8,
    )
    payload = config.to_dict()
    assert payload["method"] == "affinequant"
    assert payload["format"] == "affinequant"
    assert payload["layout_version"] == "affinequant-v2"
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, AffineQuantConfig)
    assert reloaded.to_dict() == payload

    legacy_payload = dict(payload, layout_version="affinequant-v1")
    legacy = QuantizeConfig.from_quant_config(legacy_payload)
    assert isinstance(legacy, AffineQuantConfig)
    assert legacy.layout_version == "affinequant-v1"
    assert legacy.to_dict() == legacy_payload

    direct = QuantizeConfig(method="affinequant", bits=4, group_size=128)
    assert isinstance(direct, AffineQuantConfig)
    assert direct.method is METHOD.AFFINEQUANT
    assert direct.format is FORMAT.AFFINEQUANT


def test_dynamic_overrides_only_bits():
    config = AffineQuantConfig(bits=4, dynamic={r"+:.*down.*": {"bits": 2}})
    assert config.dynamic[r"+:.*down.*"]["bits"] == 2
    with pytest.raises((ValueError, TypeError)):
        AffineQuantConfig(dynamic={r"+:.*down.*": {"group_size": 64}})
    with pytest.raises((ValueError, TypeError)):
        AffineQuantConfig(dynamic={r"+:.*down.*": {"bits": 5}})


@pytest.mark.parametrize("sym", [True, False])
def test_kernel_selection_and_declarations(sym):
    kernel = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=sym,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.AFFINEQUANT,
        quant_method=METHOD.AFFINEQUANT,
        pack=True,
    )
    assert kernel is AffineQuantLinear
    assert AffineQuantLinear.SUPPORTS_METHODS == [METHOD.AFFINEQUANT]
    assert AffineQuantLinear.SUPPORTS_BITS == [2, 3, 4, 8]
    assert AffineQuantLinear.SUPPORTS_SYM == [True, False]
    assert AffineQuantLinear.SUPPORTS_DESC_ACT == [False]
    assert AffineQuantLinear.SUPPORTS_BACKENDS == [BACKEND.AFFINEQUANT_TORCH]
    assert BACKEND.AFFINEQUANT_TORCH.value == "affinequant_torch"
    assert any(cls is AffineQuantLinear for cls in iter_quant_linear_kernels())
    assert normalize_backend("torch", quant_method=METHOD.AFFINEQUANT) is BACKEND.AFFINEQUANT_TORCH
    AffineQuantLinear.verify_supports_params()


def test_kernel_validation_rejects_unsupported_options():
    ok, err = AffineQuantLinear.validate(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        dtype=torch.float32,
    )
    assert ok and err is None
    for kwargs in (
        {"desc_act": True},
        {"group_size": 0},
        {"group_size": -2},
        {"bits": 5},
        {"sym": "yes"},
    ):
        args = {
            "bits": 4,
            "group_size": 128,
            "desc_act": False,
            "sym": True,
            "pack_dtype": torch.int32,
            "dtype": torch.float32,
        }
        args.update(kwargs)
        ok, err = AffineQuantLinear.validate(**args)
        assert not ok and isinstance(err, (NotImplementedError, ValueError, TypeError)), kwargs


def test_processor_plan_registration():
    config = AffineQuantConfig(bits=4, group_size=128)
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.AFFINEQUANT,
        pack_backend=BACKEND.AFFINEQUANT_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.AFFINEQUANT
    assert plan.format is FORMAT.AFFINEQUANT
    assert plan.processors == (ProcessorStep.AFFINEQUANT,)
    assert processor_class(ProcessorStep.AFFINEQUANT) is AffineQuantProcessor
    assert AffineQuantProcessor.method is METHOD.AFFINEQUANT
    assert AffineQuantProcessor.format is FORMAT.AFFINEQUANT
    assert AffineQuantProcessor.name() == "affinequant"


def test_checkpoint_tensor_rules_and_linear_buffers():
    for sym in (True, False):
        rules = affinequant_tensor_rules(
            {
                "in_features": 16,
                "out_features": 8,
                "bits": 4,
                "group_size": 8,
                "sym": sym,
                "bias": True,
            }
        )
        assert rules["aq_codes"].shape == (
            DimensionRule.exact(8),
            DimensionRule.exact(packed_bytes(16, 4)),
        )
        assert rules["aq_codes"].dtypes == frozenset({torch.uint8})
        assert rules["aq_scales"].shape == (
            DimensionRule.exact(8),
            DimensionRule.exact(2),
        )
        assert rules["aq_scales"].dtypes == frozenset({torch.float16})
        assert rules["aq_inverse"].shape == (
            DimensionRule.exact(16),
            DimensionRule.exact(16),
        )
        assert rules["aq_inverse"].dtypes == frozenset({torch.float16})
        assert rules["aq_shift"].shape == (DimensionRule.exact(16),)
        assert rules["aq_shift"].dtypes == frozenset({torch.float16})
        assert rules["bias"].dtypes == frozenset({torch.float32})
        assert "aq_bias" not in rules
        if sym:
            assert "aq_zeros" not in rules
        else:
            assert rules["aq_zeros"].shape == (
                DimensionRule.exact(8),
                DimensionRule.exact(packed_zero_bytes(2, 4)),
            )
            assert rules["aq_zeros"].dtypes == frozenset({torch.uint8})

    diagonal_rules = affinequant_tensor_rules(
        {
            "in_features": 16,
            "out_features": 8,
            "bits": 4,
            "group_size": 8,
            "sym": True,
            "bias": False,
            "layout_version": "affinequant-v2",
            "use_matrix": False,
        }
    )
    assert diagonal_rules["aq_inverse"].shape == (DimensionRule.exact(16),)
    assert diagonal_rules["aq_inverse"].dtypes == frozenset({torch.float16})

    packed_diagonal_rules = affinequant_tensor_rules(
        {
            "in_features": 16,
            "out_features": 8,
            "bits": 4,
            "group_size": 8,
            "sym": True,
            "bias": False,
            "options": {"layout_version": "affinequant-v2", "use_matrix": False},
        }
    )
    assert packed_diagonal_rules["aq_inverse"].shape == (DimensionRule.exact(16),)

    legacy_diagonal_rules = affinequant_tensor_rules(
        {
            "in_features": 16,
            "out_features": 8,
            "bits": 4,
            "group_size": 8,
            "sym": True,
            "bias": False,
            "layout_version": "affinequant-v1",
            "use_matrix": False,
        }
    )
    assert legacy_diagonal_rules["aq_inverse"].shape == (
        DimensionRule.exact(16),
        DimensionRule.exact(16),
    )

    module = AffineQuantLinear(
        bits=4,
        in_features=16,
        out_features=8,
        group_size=8,
        sym=False,
        bias=True,
        format=FORMAT.AFFINEQUANT,
        backend=BACKEND.AFFINEQUANT_TORCH,
    )
    assert module.layout_version == "affinequant-v2"
    assert module.use_matrix is True
    assert module.aq_codes.dtype == torch.uint8
    assert module.aq_scales.dtype == torch.float16
    assert module.aq_zeros.dtype == torch.uint8
    assert module.aq_inverse.shape == (16, 16)
    assert module.aq_shift.shape == (16,)
    assert module.bias.dtype == torch.float32
    assert "weight" not in module.state_dict()
    assert "aq_codes" in module.CHECKPOINT_REQUIRED_BUFFERS

    diagonal = AffineQuantLinear(
        bits=4,
        in_features=16,
        out_features=8,
        group_size=8,
        sym=True,
        bias=False,
        format=FORMAT.AFFINEQUANT,
        backend=BACKEND.AFFINEQUANT_TORCH,
        layout_version="affinequant-v2",
        use_matrix=False,
    )
    assert diagonal.aq_inverse.shape == (16,)
    assert diagonal.aq_inverse.dtype == torch.float16

    legacy_diagonal = AffineQuantLinear(
        bits=4,
        in_features=16,
        out_features=8,
        group_size=8,
        sym=True,
        bias=False,
        format=FORMAT.AFFINEQUANT,
        backend=BACKEND.AFFINEQUANT_TORCH,
        layout_version="affinequant-v1",
        use_matrix=False,
    )
    assert legacy_diagonal.aq_inverse.shape == (16, 16)

    biasless = AffineQuantLinear(
        bits=4,
        in_features=16,
        out_features=8,
        group_size=8,
        sym=True,
        bias=False,
        format=FORMAT.AFFINEQUANT,
        backend=BACKEND.AFFINEQUANT_TORCH,
    )
    assert biasless.bias is None
    assert biasless.aq_bias.dtype == torch.float32
    assert "aq_bias" in biasless.checkpoint_required_buffers()
    biasless_rules = affinequant_tensor_rules(
        {
            "in_features": 16,
            "out_features": 8,
            "bits": 4,
            "group_size": 8,
            "sym": True,
            "bias": False,
        }
    )
    assert "bias" not in biasless_rules
    assert "aq_bias" in biasless_rules


def test_checkpoint_metadata_rejects_unknown_layout_and_bad_flags():
    with pytest.raises(ValueError):
        AffineQuantConfig(layout_version="affinequant-v3")
    with pytest.raises(TypeError):
        AffineQuantConfig(use_matrix="yes")

    for bad in (
        {"in_features": 16, "out_features": 8, "bits": 4, "layout_version": "affinequant-v3"},
        {
            "in_features": 16,
            "out_features": 8,
            "bits": 4,
            "layout_version": "affinequant-v2",
            "use_matrix": "yes",
        },
    ):
        config = {
            "in_features": 16,
            "out_features": 8,
            "bits": 4,
            "group_size": 8,
            "sym": True,
            "bias": False,
        }
        config.update(bad)
        with pytest.raises((TypeError, ValueError)):
            affinequant_tensor_rules(config)
