# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Per-channel QQQ must reject invalid channel scales at pack and load time."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, QQQTorchLinear
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = [pytest.mark.cpu]

IN_FEATURES = 128
OUT_FEATURES = 128


def _linear(fill: float = 1.0) -> nn.Linear:
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False)
    with torch.no_grad():
        linear.weight.fill_(fill)
    return linear


def _module(cls=QQQTorchLinear, *, register_buffers: bool = False):
    return cls(
        bits=4,
        group_size=IN_FEATURES,
        desc_act=False,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        register_buffers=register_buffers,
    )


@pytest.mark.parametrize(
    "module_cls",
    [
        pytest.param(
            QQQLinear,
            marks=pytest.mark.skipif(
                not requires_nvidia_cuda(),
                reason="QQQLinear requires NVIDIA CUDA (ROCm rejects it)",
            ),
        ),
        QQQTorchLinear,
    ],
)
@pytest.mark.parametrize(
    "bad_scale",
    [float("nan"), float("inf"), float("-inf"), -1.0, -1e-6],
    ids=["nan", "inf", "-inf", "negative", "tiny-negative"],
)
def test_per_channel_pack_rejects_invalid_channel_scale(module_cls, bad_scale):
    module = _module(module_cls)
    scales = torch.ones((OUT_FEATURES, 1), dtype=torch.float32)
    scales[0, 0] = bad_scale

    with pytest.raises(ValueError, match="channel scale|s_channel"):
        module.pack(_linear(), scales)


def test_per_channel_pack_accepts_zero_scale_for_zero_row():
    module = _module()
    linear = _linear()
    zero_row = 3
    with torch.no_grad():
        linear.weight[zero_row].zero_()
    scales = torch.ones((OUT_FEATURES, 1), dtype=torch.float32)
    scales[zero_row, 0] = 0.0

    module.pack(linear, scales)

    channel = module._unpermute_scales(module.s_channel, module._scale_perm_single_i)
    assert float(channel[0, zero_row]) == 0.0
    codes = module._unpack_weight_codes()
    assert torch.count_nonzero(codes[:, zero_row]) == 0
    module._validate_loaded_state()


def test_per_channel_pack_rejects_zero_scale_for_nonzero_row():
    module = _module()
    scales = torch.ones((OUT_FEATURES, 1), dtype=torch.float32)
    scales[0, 0] = 0.0

    with pytest.raises(ValueError, match="zero channel scale"):
        module.pack(_linear(), scales)


@pytest.mark.parametrize(
    "bad_scale",
    [float("nan"), float("inf"), float("-inf"), -1.0],
    ids=["nan", "inf", "-inf", "negative"],
)
def test_per_channel_loaded_state_rejects_invalid_s_channel(bad_scale):
    module = _module(register_buffers=True)
    module.s_channel.fill_(bad_scale)

    with pytest.raises(ValueError, match="s_channel"):
        module._validate_loaded_state()


@pytest.mark.parametrize(
    "shape",
    [(OUT_FEATURES,), (2, OUT_FEATURES), (1, OUT_FEATURES + 1), (1, OUT_FEATURES - 1)],
    ids=["1d", "extra-row", "too-wide", "too-narrow"],
)
def test_per_channel_loaded_state_rejects_wrong_s_channel_shape(shape):
    module = _module(register_buffers=True)
    module.s_channel = torch.ones(shape, dtype=torch.float32)

    with pytest.raises(ValueError, match="s_channel.*shape|shape.*s_channel"):
        module._validate_loaded_state()


def test_per_channel_loaded_state_accepts_zero_and_positive_scales():
    module = _module(register_buffers=True)
    module.s_channel.fill_(1.0)
    module.s_channel[0, 0] = 0.0

    module._validate_loaded_state()


def test_per_channel_post_init_rejects_non_finite_s_channel():
    module = _module(register_buffers=True)
    module.s_channel.fill_(float("nan"))

    with pytest.raises(ValueError, match="s_channel"):
        module.post_init()
