# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import OffloadConfig, QQQConfig, QuantizeConfig
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, QQQTorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.qqq import QQQ
from gptqmodel.utils.load_policy import PlacementConfig
from tests.accelerator_gates import requires_nvidia_cuda


def test_qqq_config_defaults_to_no_activation_order():
    config = QQQConfig(bits=4, group_size=128, offload=OffloadConfig(enabled=False))

    assert config.method == METHOD.QQQ
    assert config.format == FORMAT.QQQ
    assert config.desc_act is False
    assert config.to_dict()["desc_act"] is False


def test_qqq_default_damp_percent_matches_gptq():
    """Issue #4074 item 4: QQQ must not damp the Hessian 10x below GPTQ.

    QQQ has no activation-group-aware calibration, so Llama's BOS massive
    activation dominates the Hessian. The old 0.005 default measured 59.5
    wikitext-2 PPL on Llama-3.2-1B QQQ4; 0.05 measures 34.4 (reference GPTQ
    without AGA).
    """
    assert QQQConfig(bits=4, group_size=128, offload=OffloadConfig(enabled=False)).damp_percent == 0.05
    assert QuantizeConfig(
        bits=4, group_size=128, method=METHOD.QQQ, format=FORMAT.QQQ,
        offload=OffloadConfig(enabled=False),
    ).damp_percent == 0.05


def test_qqq_processor_kernel_selection_follows_supports_dtypes(monkeypatch):
    """Issue #4074 item 2: the in-memory kernel must match the model dtype.

    ``QQQLinear`` declares the 16-bit activation dtypes its epilogue can write
    (FP16 and BF16); the portable kernel remains the fallback for other dtypes.
    The quantization path must use the same ``CONSTRAINTS.dtypes`` rule as the
    reload path instead of always picking the CUDA kernel.
    """
    from gptqmodel.looper import qqq_processor
    from gptqmodel.utils.backend import BACKEND

    target = torch.device("cuda", 1)

    def validate_target(cls, device):
        assert device == target

    monkeypatch.setattr(qqq_processor.sys, "platform", "linux")
    monkeypatch.setattr(qqq_processor, "IS_ROCM", False)
    monkeypatch.setattr(QQQLinear, "cached_validate_once", classmethod(lambda cls: (True, None)))
    monkeypatch.setattr(QQQLinear, "validate_device", classmethod(validate_target))
    processor = object.__new__(qqq_processor.QQQProcessor)
    processor.qcfg = QQQConfig(bits=4, group_size=128, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device=target))
    processor.requested_backend = BACKEND.AUTO

    assert processor._quant_linear_kernel(dtype=torch.bfloat16) == (
        QQQLinear,
        BACKEND.QQQ,
    )
    assert processor._quant_linear_kernel(dtype=torch.float16) == (
        QQQLinear,
        BACKEND.QQQ,
    )
    assert processor._quant_linear_kernel(dtype=torch.float32) == (
        QQQTorchLinear,
        BACKEND.QQQ_TORCH,
    )

    monkeypatch.setattr(QQQLinear, "cached_validate_once", classmethod(
        lambda cls: (False, ImportError("native QQQ runtime unavailable"))
    ))
    assert processor._quant_linear_kernel(dtype=torch.bfloat16) == (
        QQQTorchLinear,
        BACKEND.QQQ_TORCH,
    )

    # An explicit native-kernel request for a dtype it cannot run is an
    # actionable error, not a late NotImplementedError in the first forward.
    processor.requested_backend = BACKEND.QQQ
    with pytest.raises(NotImplementedError, match="QQQ_TORCH"):
        processor._quant_linear_kernel(dtype=torch.float32)


def test_qqq_config_serializes_vllm_weight_bits_alias():
    payload = QQQConfig(bits=4, group_size=128, offload=OffloadConfig(enabled=False)).to_dict()

    assert payload["bits"] == 4
    assert payload["wbits"] == 4


def test_quantize_config_factory_defaults_qqq_to_no_activation_order():
    config = QuantizeConfig(
        bits=4,
        group_size=128,
        method=METHOD.QQQ,
        format=FORMAT.QQQ,
        offload=OffloadConfig(enabled=False),
    )

    assert isinstance(config, QQQConfig)
    assert config.desc_act is False


def test_qqq_checkpoint_config_without_desc_act_defaults_to_false():
    config = QuantizeConfig.from_quant_config(
        {
            "group_size": 128,
            "quant_method": "qqq",
            "wbits": 4,
        }
    )

    assert isinstance(config, QQQConfig)
    assert config.desc_act is False


def test_qqq_config_rejects_activation_order():
    with pytest.raises(ValueError, match="desc_act=False"):
        QQQConfig(
            bits=4,
            group_size=128,
            desc_act=True,
            offload=OffloadConfig(enabled=False),
        )


def test_qqq_config_rejects_asymmetric_quantization():
    with pytest.raises(ValueError, match="sym=False"):
        QQQConfig(
            bits=4,
            group_size=128,
            sym=False,
            offload=OffloadConfig(enabled=False),
        )


def test_qqq_config_rejects_dynamic_asymmetric_override():
    with pytest.raises(ValueError, match="model.layers.0.self_attn.q_proj"):
        QQQConfig(
            bits=4,
            group_size=128,
            dynamic={"model.layers.0.self_attn.q_proj": {"sym": False}},
            offload=OffloadConfig(enabled=False),
        )


def test_qqq_per_channel_config_normalizes_activation_order():
    """v7.6.0 wrote ``desc_act=True`` for per-channel QQQ checkpoints (#6179).

    A single group per output channel has no activation permutation to store,
    so the stale flag is a no-op and must be normalized instead of rejected.
    """

    config = QQQConfig(
        bits=4,
        group_size=-1,
        desc_act=True,
        offload=OffloadConfig(enabled=False),
    )

    assert config.desc_act is False
    assert config.to_dict()["desc_act"] is False


def test_qqq_legacy_per_channel_checkpoint_config_loads():
    """The exact v7.6.0 payload must load through the checkpoint parser."""

    config = QuantizeConfig.from_quant_config(
        {
            "bits": 4,
            "group_size": -1,
            "desc_act": True,
            "sym": True,
            "quant_method": "qqq",
            "format": "qqq",
        }
    )

    assert isinstance(config, QQQConfig)
    assert config.desc_act is False


def test_qqq_grouped_checkpoint_config_still_rejects_activation_order():
    """A grouped checkpoint still cannot represent ``desc_act=True``."""

    with pytest.raises(ValueError, match="desc_act=False"):
        QuantizeConfig.from_quant_config(
            {
                "bits": 4,
                "group_size": 128,
                "desc_act": True,
                "sym": True,
                "quant_method": "qqq",
                "format": "qqq",
            }
        )


def test_qqq_config_rejects_dynamic_activation_order():
    with pytest.raises(ValueError, match="model.layers.0.self_attn.q_proj"):
        QQQConfig(
            bits=4,
            group_size=128,
            dynamic={
                "model.layers.0.self_attn.q_proj": {
                    "desc_act": True,
                }
            },
            offload=OffloadConfig(enabled=False),
        )


def test_qqq_dynamic_per_channel_activation_order_is_normalized():
    layer = "model.layers.0.self_attn.q_proj"

    config = QQQConfig(
        bits=4,
        group_size=-1,
        dynamic={layer: {"desc_act": True}},
        offload=OffloadConfig(enabled=False),
    )

    assert config.dynamic[layer]["desc_act"] is False


def test_qqq_dynamic_per_channel_group_override_normalizes_activation_order():
    layer = "model.layers.0.self_attn.q_proj"

    config = QQQConfig(
        bits=4,
        group_size=128,
        dynamic={layer: {"group_size": -1, "desc_act": True}},
        offload=OffloadConfig(enabled=False),
    )

    assert config.dynamic[layer]["desc_act"] is False


def test_qqq_kernels_declare_no_activation_order_support():
    assert QQQLinear.CONSTRAINTS.desc_act == (False,)
    assert QQQTorchLinear.CONSTRAINTS.desc_act == (False,)


def test_qqq_linear_rejects_activation_order():
    with pytest.raises(ValueError, match="activation ordering"):
        QQQLinear(
            bits=4,
            group_size=128,
            desc_act=True,
            sym=True,
            in_features=128,
            out_features=128,
            bias=False,
            register_buffers=False,
        )


@pytest.mark.parametrize(
    "kernel_cls",
    [
        pytest.param(
            QQQLinear,
            id="native_qqq",
            marks=pytest.mark.skipif(
                not requires_nvidia_cuda(),
                reason="QQQLinear requires NVIDIA CUDA (ROCm rejects it)",
            ),
        ),
        pytest.param(QQQTorchLinear, id="torch_qqq"),
    ],
)
def test_qqq_linear_per_channel_normalizes_activation_order(kernel_cls):
    module = kernel_cls(
        bits=4,
        group_size=-1,
        desc_act=True,
        sym=True,
        in_features=128,
        out_features=128,
        bias=False,
        register_buffers=False,
    )

    assert module.desc_act is False
    assert module.requested_group_size == -1


def test_qqq_quantize_rejects_activation_order_before_hessian_work():
    layer = torch.nn.Linear(128, 128, bias=False)
    config = QQQConfig(bits=4, group_size=128, offload=OffloadConfig(enabled=False))
    config.desc_act = True

    task = QQQ(layer, config)
    with pytest.raises(ValueError, match="desc_act=False"):
        task.quantize()
