# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import functools

import torch

from gptqmodel.models.fusion import FusionDecision, _FusionGroup
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def _make_torch_linear(in_features=16, out_features=16):
    layer = TorchLinear(
        bits=4,
        group_size=16,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        dtype=torch.float16,
    )
    layer.training = False
    return layer


def _wrap_forward(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapped


class _DecoratedParent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = _make_torch_linear()
        self.k_proj = _make_torch_linear()

    @_wrap_forward
    def forward(self, x):
        return self.q_proj(x), self.k_proj(x)


def test_fusion_group_install_fails_closed_on_decorated_forward_and_remove_is_safe():
    parent = _DecoratedParent()
    native_forward = parent.forward
    q_weight_before = parent.q_proj.qweight
    k_weight_before = parent.k_proj.qweight

    decision = FusionDecision("qkv", "attn", ("q_proj", "k_proj"), None, ("test",), "default")
    group = _FusionGroup(decision, parent, [parent.q_proj, parent.k_proj], activation_dtype=torch.float16)

    assert group.installed_forward is None
    assert group.active is False

    # remove() before install() must not raise AttributeError.
    group.remove()

    # install() must fail closed when _parent_template returns None.
    assert group.install() is False
    assert group.active is False
    assert group.installed_forward is None
    assert parent.forward == native_forward

    # Cleanup remove() after a failed install() must be a safe no-op and leave operands untouched.
    group.remove()
    assert parent.forward == native_forward
    assert parent.q_proj.qweight is q_weight_before
    assert parent.k_proj.qweight is k_weight_before

    x = torch.randn(2, 16, dtype=torch.float16)
    with torch.inference_mode():
        q_out, k_out = parent(x)
    assert q_out.shape == (2, 16) and k_out.shape == (2, 16)
