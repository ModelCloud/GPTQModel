# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MACaQ must reject non-finite state loaded from a checkpoint.

``W_scales`` stores raw E8M0 exponent bytes; byte 255 is the format's NaN code,
so a block that uses it decodes to NaN weights. ``BH``, ``pre_scale`` and
``bias`` are floating buffers that propagate NaN through every forward. The
shape-only loader validation accepted all of them and the first forward
returned NaN instead of failing the load.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear


def _module(
    *, bias: bool = True, rotation: str = "hadamard", pre_mode: str = "balance"
) -> MacaqLinear:
    return MacaqLinear(
        bits=4,
        group_size=32,
        in_features=64,
        out_features=32,
        bias=bias,
        register_buffers=True,
        rotation=rotation,
        pre_mode=pre_mode,
        dtype=torch.bfloat16,
    )


def _state_with(source: MacaqLinear, name: str, value: float) -> dict[str, torch.Tensor]:
    state = {key: tensor.detach().clone() for key, tensor in source.state_dict().items()}
    state[name].fill_(value)
    return state


def _assert_finite_forward(module: MacaqLinear) -> None:
    module.post_init()
    x = torch.ones(1, module.in_features, dtype=torch.bfloat16)
    with torch.inference_mode():
        out = module(x)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("bias", "rotation", "pre_mode"),
    [(True, "hadamard", "balance"), (False, "none", "none")],
)
def test_valid_loaded_state_initializes_and_forwards(bias, rotation, pre_mode):
    _assert_finite_forward(_module(bias=bias, rotation=rotation, pre_mode=pre_mode))


def test_last_valid_e8m0_code_is_accepted():
    source = _module()
    # 254 is the largest finite E8M0 exponent. Zero E2M1 codes keep the
    # decoded block finite even though 2**127 overflows BF16.
    state = _state_with(source, "W_scales", 254)
    state["W_packed"].zero_()
    target = _module()
    target.load_state_dict(state, strict=True)
    _assert_finite_forward(target)


@pytest.mark.parametrize(
    ("buffer", "value", "message"),
    [
        ("W_scales", 255, "reserved E8M0 NaN code 255"),
        ("BH", float("nan"), "BH must be finite"),
        ("pre_scale", float("nan"), "pre_scale must be finite"),
        ("bias", float("nan"), "bias must be finite"),
    ],
)
def test_loaded_state_rejects_non_finite_payload(buffer, value, message):
    source = _module(bias=True)
    target = _module(bias=True)
    target.load_state_dict(_state_with(source, buffer, value), strict=True)
    with pytest.raises(ValueError, match=message):
        target.post_init()


def test_model_post_init_rejects_corrupted_macaq_layer():
    from gptqmodel.utils.model import gptqmodel_post_init

    source = _module()
    holder = torch.nn.Module()
    holder.layer = _module()
    state = {
        f"layer.{key}": value
        for key, value in _state_with(source, "W_scales", 255).items()
    }
    holder.load_state_dict(state, strict=True)
    with pytest.raises(ValueError, match="reserved E8M0 NaN code 255"):
        gptqmodel_post_init(holder, use_act_order=False)
