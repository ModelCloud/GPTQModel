# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ must not fold `attention.dense` into `input_layernorm` on Ling 2.0 (#4677).

`attention.dense` consumes the attention output, not the normed hidden state.
#4429 split the remote `attention` block into `query_key_value/q_a/kv_a/g` (0),
`q_b/kv_b` (1) and `dense` (2). A Ling 2.0 layer owns no MLA pair, so block 1
resolved to nothing; the `dense` block then fell back to `last_module`, which
still pointed at `input_layernorm`, and the two norm-sourced groups merged into
`input_layernorm -> [query_key_value, dense]`. Folding that group rescales
`dense`'s input columns with no compensation (13-14% logit change).

A block whose declared modules are all absent on this layer no longer feeds the
`last_module` fallback.
"""

import os


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
from torch import nn

from gptqmodel.models.base import BaseQModel
from gptqmodel.models.definitions.bailing_moe import BailingMoeQModel
from gptqmodel.quantization.awq.quantize.scale import apply_scale
from gptqmodel.quantization.awq.utils.module import get_op_name


pytestmark = [pytest.mark.cpu]

WIDTH = 8


class _RemoteAttention(nn.Module):
    """Ling 2.0 remote-code attention: `query_key_value` + `dense` only."""

    def __init__(self, *, with_mla: bool):
        super().__init__()
        self.query_key_value = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.dense = nn.Linear(WIDTH, WIDTH, bias=False)
        if with_mla:
            self.q_b_proj = nn.Linear(WIDTH, WIDTH, bias=False)
            self.kv_b_proj = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, hidden_states):
        qkv = self.query_key_value(hidden_states)
        # `dense` reads the attention output, not the normed hidden state.
        return self.dense(qkv[..., :WIDTH] * qkv[..., WIDTH : 2 * WIDTH])


class _RemoteLayer(nn.Module):
    def __init__(self, *, with_mla: bool):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(WIDTH)
        self.attention = _RemoteAttention(with_mla=with_mla)
        self.post_attention_layernorm = nn.LayerNorm(WIDTH)

    def forward(self, hidden_states):
        attn = self.attention(self.input_layernorm(hidden_states))
        return self.post_attention_layernorm(hidden_states + attn)


class _RemoteModel(nn.Module):
    def __init__(self, *, with_mla: bool):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_RemoteLayer(with_mla=with_mla)])
        self.model.norm = nn.LayerNorm(WIDTH)
        self.lm_head = nn.Linear(WIDTH, WIDTH, bias=False)
        self.config = type("Config", (), {"model_type": "bailing_moe"})()

    def forward(self, hidden_states):
        hidden_states = self.model.norm(self.model.layers[0](hidden_states))
        return self.lm_head(hidden_states)


class _LingDefinition(BailingMoeQModel):
    """The Ling 2.0 subset split, without building a real checkpoint."""

    def full_layer_modules(self, *args, **kwargs):
        return [
            ["input_layernorm:!"],
            ["attention.query_key_value", "attention.q_a_proj", "attention.kv_a_proj_with_mqa", "attention.g_proj"],
            ["attention.q_b_proj", "attention.kv_b_proj"],
            ["attention.dense"],
            ["post_attention_layernorm:!"],
        ]


def _scaling_groups(*, with_mla: bool):
    model = _RemoteModel(with_mla=with_mla)
    layer = model.model.layers[0]

    qmodel = _LingDefinition.__new__(_LingDefinition)
    nn.Module.__init__(qmodel)
    qmodel.__dict__["model"] = model
    qmodel.__dict__["quantize_config"] = type("QC", (), {"dynamic": None})()
    qmodel.__dict__["layer_modules_strict"] = False
    qmodel.__dict__["dynamic_expert_index"] = None
    qmodel.__dict__["awq_scale_optimize_shape_dependent_modules"] = None
    qmodel.__dict__["awq_post_norm_modules"] = lambda _module: []

    features = {
        "attention.query_key_value": torch.randn(4, WIDTH),
        "attention.dense": torch.randn(4, WIDTH),
    }
    return layer, qmodel.awq_get_modules_for_scaling(layer, features, {})


def _group_names(layer, node):
    return [get_op_name(layer, module) for module in node.get("layers") or []]


@pytest.mark.parametrize("with_mla", [False, True], ids=["ling-2.0", "ling-2.6-mla"])
def test_attention_dense_is_never_folded_into_the_input_norm(with_mla):
    layer, nodes = _scaling_groups(with_mla=with_mla)

    for node in nodes:
        if node.get("prev_op") is not layer.input_layernorm:
            continue
        assert "attention.dense" not in _group_names(layer, node)


def test_query_key_value_still_folds_into_the_input_norm():
    layer, nodes = _scaling_groups(with_mla=False)

    normed = [node for node in nodes if node.get("prev_op") is layer.input_layernorm]
    assert len(normed) == 1
    assert _group_names(layer, normed[0]) == ["attention.query_key_value"]


def test_folding_the_reported_groups_preserves_the_layer_output():
    layer, nodes = _scaling_groups(with_mla=False)

    generator = torch.Generator().manual_seed(4677)
    hidden = torch.randn(2, 3, WIDTH, generator=generator)
    layer.eval()
    with torch.no_grad():
        before = layer(hidden).clone()

    for node in nodes:
        prev_op = node.get("prev_op")
        consumers = node.get("layers") or []
        if prev_op is None or not consumers:
            continue
        scales = torch.rand(prev_op.weight.numel(), generator=generator) + 0.5
        group = (
            get_op_name(layer, prev_op),
            [get_op_name(layer, module) for module in consumers],
            scales,
            None,
        )
        with torch.no_grad():
            apply_scale(layer, [group])
            after = layer(hidden)
            apply_scale(
                layer,
                [(group[0], group[1], 1.0 / scales, None)],
            )

    torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-6)


class _KeqVAttention(nn.Module):
    """Gemma 4 `attention_k_eq_v` shape: values reuse `k_proj` when `v_proj` is absent."""

    def __init__(self, *, with_v: bool):
        super().__init__()
        self.q_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.k_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.v_proj = nn.Linear(WIDTH, WIDTH, bias=False) if with_v else None
        # Same width as the input norm: only data flow rules this fold out.
        self.o_proj = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, hidden_states):
        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states) if self.v_proj is not None else key
        weights = torch.softmax(query @ key.transpose(-1, -2) / WIDTH**0.5, dim=-1)
        return self.o_proj(weights @ value)


class _KeqVLayer(nn.Module):
    def __init__(self, *, with_v: bool):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(WIDTH)
        self.self_attn = _KeqVAttention(with_v=with_v)

    def forward(self, hidden_states):
        return hidden_states + self.self_attn(self.input_layernorm(hidden_states))


class _OptionalVDefinition(BailingMoeQModel):
    """Generic planner on a tree that declares `v_proj` as an optional last Q/K/V entry."""

    def full_layer_modules(self, *args, **kwargs):
        return [
            ["input_layernorm:!"],
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            ["self_attn.o_proj"],
        ]

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        # Bypass BailingMoe's own filter: this pins the shared tracker.
        return BaseQModel.awq_get_modules_for_scaling(self, module, input_feat, module_kwargs)


def _optional_v_groups(*, with_v: bool):
    torch.manual_seed(5)
    layer = _KeqVLayer(with_v=with_v).eval()
    with torch.no_grad():
        layer.input_layernorm.weight.add_(0.3 * torch.randn(WIDTH))
    model = nn.Module()
    model.config = type("Config", (), {"model_type": "bailing_moe"})()

    qmodel = _OptionalVDefinition.__new__(_OptionalVDefinition)
    nn.Module.__init__(qmodel)
    qmodel.__dict__["model"] = model
    qmodel.__dict__["quantize_config"] = type("QC", (), {"dynamic": None})()
    qmodel.__dict__["layer_modules_strict"] = False
    qmodel.__dict__["dynamic_expert_index"] = None
    qmodel.__dict__["awq_scale_optimize_shape_dependent_modules"] = None
    qmodel.__dict__["awq_post_norm_modules"] = lambda _module: []

    names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj"] + (["self_attn.v_proj"] if with_v else [])
    features = {name: torch.randn(4, WIDTH) for name in names}
    nodes = qmodel.awq_get_modules_for_scaling(layer, features, {})
    return layer, {get_op_name(layer, node["prev_op"]): node for node in nodes}


@pytest.mark.parametrize("with_v", [False, True], ids=["k-eq-v", "with-v-proj"])
def test_absent_last_producer_does_not_hand_o_proj_the_input_norm(with_v):
    layer, groups = _optional_v_groups(with_v=with_v)

    expected = ["self_attn.q_proj", "self_attn.k_proj"] + (["self_attn.v_proj"] if with_v else [])
    assert _group_names(layer, groups["input_layernorm"]) == expected
    if with_v:
        # Control: an owned producer still anchors `o_proj`.
        assert _group_names(layer, groups["self_attn.v_proj"]) == ["self_attn.o_proj"]
    else:
        assert set(groups) == {"input_layernorm"}

    # Every emitted fold preserves the layer output.
    generator = torch.Generator().manual_seed(6)
    hidden = torch.randn(2, 5, WIDTH, generator=generator)
    snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
    with torch.no_grad():
        before = layer(hidden).clone()
        for source, node in groups.items():
            prev_op = node["prev_op"]
            width = prev_op.weight.shape[0] if isinstance(prev_op, nn.Linear) else prev_op.weight.numel()
            scales = torch.linspace(0.55, 1.45, width)
            apply_scale(layer, [(source, _group_names(layer, node), scales, None)])
            torch.testing.assert_close(layer(hidden), before, rtol=1e-5, atol=1e-6)
            layer.load_state_dict(snapshot)
