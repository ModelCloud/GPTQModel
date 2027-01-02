# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.native.laguna.modeling_laguna import LagunaDecoderLayer
from gptqmodel.models.ports.native.lfm2.modeling_lfm2 import Lfm2DecoderLayer


@pytest.mark.parametrize("mode", ["per-head", "per-element", None])
@pytest.mark.parametrize("layer,activation", [(LagunaDecoderLayer, torch.nn.functional.softplus),
                                              (Lfm2DecoderLayer, torch.sigmoid)])
@torch.no_grad()
def test_gate_math_independent_of_checkpoint_identity(layer, activation, mode):
    c = SimpleNamespace(
        model_type="alias", head_dim=4, hidden_size=8, attn_heads_per_layer=[2], kv_heads=2,
        layer_types=["full_attention"], attention_bias=False, norm_eps=1e-5, rms_norm_eps=1e-5,
        attention_gate_mode=mode, attention_plan=SimpleNamespace(kernel=None), mlp_layer_types=["dense"],
        intermediate_size=16, hidden_act="silu", ffn_width=16, use_sandwich_norm=False,
    )
    attn = layer(c, 0).self_attn.eval()
    c.model_type = "laguna" if layer is Lfm2DecoderLayer else "lfm3"
    x = torch.arange(8, dtype=torch.float32).view(1, 1, 8)
    attn.v.weight.copy_(torch.eye(8))
    attn.out.weight.copy_(torch.eye(8))
    expected = x
    if mode is not None:
        w = attn.g_proj.weight
        w.copy_(torch.eye(8)[:len(w)])
        values = activation(x[..., :len(w)])
        expected = x * values.repeat_interleave(8 // len(w), dim=-1)
    else:
        assert attn.g_proj is None
    actual, _ = attn(x, (torch.ones(1, 1, 4), torch.zeros(1, 1, 4)))
    torch.testing.assert_close(actual, expected)
