# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""#6825: grouped QQQ must not silently zero a nonzero group.

The grouped payload stores ``raw_group_scale / s_channel`` in FP16. A ratio
below the smallest positive FP16 subnormal used to round to zero, and the
loader accepted it. These tests cover pack-time scale representability and
the load-time validation.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, QQQTorchLinear
from gptqmodel.quantization import qqq as qqq_quant
from gptqmodel.quantization.config import (
    Fallback,
    FallbackStrategy,
    QuantizeConfig,
    SmoothMSE,
    SmoothRowCol,
)
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.qqq import QQQ
from gptqmodel.quantization.quantizer import SCALE_STORAGE_FLOOR


IN_FEATURES = 256
OUT_FEATURES = 64
GROUP_SIZE = 128
GROUPS = IN_FEATURES // GROUP_SIZE


def _linear() -> nn.Linear:
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    with torch.no_grad():
        linear.weight.zero_()
        # Group 0 is tiny relative to the channel scale; group 1 is ordinary.
        linear.weight[:, :GROUP_SIZE] = 1e-4
        linear.weight[:, GROUP_SIZE:] = 1.0
    return linear


def _scales() -> torch.Tensor:
    scales = torch.zeros((OUT_FEATURES, GROUPS), dtype=torch.float32)
    scales[:, 0] = 6.67e-8
    scales[:, 1] = 1.0
    return scales


def _packed_module() -> QQQTorchLinear:
    module = QQQTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        desc_act=False,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
    )
    module.pack(
        _linear(),
        _scales(),
        s_extra=torch.ones((OUT_FEATURES,), dtype=torch.float32),
    )
    return module


def test_native_grouped_post_init_accepts_checkpoint(monkeypatch):
    # Only the checkpoint lifecycle runs here. The kernel itself requires CUDA.
    monkeypatch.setattr(QQQLinear, "validate", classmethod(lambda cls, **kwargs: (True, None)))
    native = QQQLinear(bits=4, group_size=GROUP_SIZE, desc_act=False, sym=True,
                       in_features=IN_FEATURES, out_features=OUT_FEATURES)
    native.load_state_dict(_packed_module().state_dict())
    native.post_init()


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan")])
def test_grouped_post_init_checks_channel_scale(bad):
    module = _packed_module()
    module.s_channel[0, 1] = bad
    with pytest.raises(ValueError, match="s_channel"):
        module.post_init()


def test_zero_raw_scale_round_trips_only_with_zero_weights():
    module = _packed_module()
    scales = _scales()
    scales[5, 1] = 0
    linear = _linear()
    extra = torch.ones(OUT_FEATURES)
    with pytest.raises(ValueError, match="zero group scale"):
        module.pack(linear, scales, extra)
    linear.weight.data[5, GROUP_SIZE:] = 0
    module.pack(linear, scales, extra)
    module.post_init()
    codes = module._unpack_weight_codes()
    assert (codes[GROUP_SIZE:, 5] == 8).all()
    module.s_group.zero_()
    with pytest.raises(ValueError, match="s_group is zero"):
        module.post_init()


def test_grouped_pack_requires_one_channel_scale_per_output():
    module = _packed_module()
    with pytest.raises(ValueError, match="one s_channel"):
        module.pack(_linear(), _scales(), torch.ones(OUT_FEATURES * 2))


def test_qqq_pack_keeps_a_representable_group_scale():
    module = _packed_module()

    stored = module.s_group.float()
    assert bool((stored > 0).all())
    assert float(stored.min()) >= SCALE_STORAGE_FLOOR
    module._validate_loaded_state()


def test_qqq_pack_rejects_underflowing_group_ratio():
    module = QQQTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        desc_act=False,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
    )

    with pytest.raises(ValueError, match="FP16 scale rounded to zero"):
        module.pack(
            _linear(),
            _scales(),
            s_extra=torch.full((OUT_FEATURES,), 515.8, dtype=torch.float32),
        )


@pytest.mark.parametrize("bad", [0.0, float("inf"), float("nan")])
def test_qqq_pack_rejects_invalid_channel_scale(bad):
    module = QQQTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        desc_act=False,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
    )
    s_extra = torch.full((OUT_FEATURES,), 515.8, dtype=torch.float32)
    s_extra[0] = bad

    with pytest.raises(ValueError, match="finite, positive s_channel"):
        module.pack(_linear(), _scales(), s_extra=s_extra)


def test_qqq_pack_rejects_nonfinite_group_scale():
    module = QQQTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        desc_act=False,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
    )
    scales = _scales()
    scales[0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite group scales"):
        module.pack(
            _linear(),
            scales,
            s_extra=torch.full((OUT_FEATURES,), 515.8, dtype=torch.float32),
        )


def test_qqq_pack_rejects_ratio_that_overflows_fp16():
    module = QQQTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        desc_act=False,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
    )

    with pytest.raises(ValueError, match="non-finite FP16 group scale"):
        module.pack(
            _linear(),
            _scales(),
            s_extra=torch.full((OUT_FEATURES,), 1e-30, dtype=torch.float32),
        )


def test_qqq_load_rejects_zero_scale_for_nonzero_group():
    module = _packed_module()
    module.s_group.zero_()

    with pytest.raises(ValueError, match="s_group is zero"):
        module._validate_loaded_state()


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_qqq_load_rejects_nonfinite_group_scale(bad):
    module = _packed_module()
    module.s_group[0, 0] = bad

    with pytest.raises(ValueError, match="non-finite"):
        module._validate_loaded_state()


def test_qqq_load_rejects_negative_group_scale():
    module = _packed_module()
    module.s_group[0, 0] = -1.0

    with pytest.raises(ValueError, match="negative"):
        module._validate_loaded_state()


def _tiny_fallback_layer() -> nn.Linear:
    layer = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1e-10)
    return layer


def test_qqq_midpoint_fallback_uses_the_storage_floor():
    layer = _tiny_fallback_layer()
    task = QQQ(
        layer,
        QuantizeConfig(
            bits=4,
            group_size=GROUP_SIZE,
            sym=True,
            desc_act=False,
            fallback=Fallback(strategy=FallbackStrategy.MIDPOINT, smooth=None),
        ),
    )

    _quantized, scale, *_rest = task._fallback_quantize(FallbackStrategy.MIDPOINT)
    assert float(scale.min()) >= SCALE_STORAGE_FLOOR


@pytest.mark.parametrize(
    "strategy",
    [
        FallbackStrategy.MIDPOINT,
        FallbackStrategy.MEAN,
        FallbackStrategy.MEDIAN,
        FallbackStrategy.STDCLIP,
    ],
)
def test_smoothed_qqq_fallback_matches_gptq_scale_floor(strategy):
    fallback = Fallback(
        strategy=strategy,
        threshold=False,
        smooth=SmoothRowCol(axis="row", group_size_threshold=0),
    )
    layer = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.fill_(1e-7)

    qqq = QQQ(layer, QuantizeConfig(bits=4, group_size=IN_FEATURES, sym=True, fallback=fallback))
    gptq = GPTQ(
        layer,
        QuantizeConfig(
            bits=4,
            group_size=IN_FEATURES,
            sym=True,
            fallback=fallback,
            offload=OffloadConfig(enabled=False),
        ),
    )
    gptq.quantizer.configure(perchannel=True)

    _, qqq_scale, *_ = qqq._fallback_quantize(strategy)
    _, gptq_scale, *_ = gptq._fallback_quantize(strategy, blocksize=IN_FEATURES)

    assert float(qqq_scale.min()) >= SCALE_STORAGE_FLOOR
    torch.testing.assert_close(qqq_scale, gptq_scale, rtol=0, atol=0)


def test_qqq_mse_fallback_passes_the_storage_floor(monkeypatch):
    captured = {}
    original = qqq_quant.mse_optimal_quant

    def capture(*args, **kwargs):
        captured.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(qqq_quant, "mse_optimal_quant", capture)
    task = QQQ(
        _tiny_fallback_layer(),
        QuantizeConfig(
            bits=4,
            group_size=GROUP_SIZE,
            sym=True,
            desc_act=False,
            fallback=Fallback(
                strategy=FallbackStrategy.RTN,
                smooth=SmoothMSE(steps=4),
            ),
        ),
    )

    _quantized, scale, *_rest = task._fallback_quantize(FallbackStrategy.RTN)
    assert captured["eps"] == SCALE_STORAGE_FLOOR
    assert float(scale.min()) >= SCALE_STORAGE_FLOOR
