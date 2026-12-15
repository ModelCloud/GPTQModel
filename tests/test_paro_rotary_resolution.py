# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Paro replay must share AWQ's multimodal and stateless rotary resolution (#9733)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch
import torch.nn as nn

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.paro_processor import ParoProcessor
from gptqmodel.looper.rotary_replay import RotaryReplayMixin


class _Rotary(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.register_buffer("inv_freq", torch.arange(dim, dtype=torch.float32))
        self.dim = dim

    def forward(self, hidden_states, position_ids):
        batch = position_ids.shape[0]
        seq = position_ids.shape[-1]
        return (
            torch.ones(batch, seq, self.dim, device=hidden_states.device),
            torch.zeros(batch, seq, self.dim, device=hidden_states.device),
        )


class _BufferOnlyRotary(nn.Module):
    """Rotary exposing a non-inv_freq buffer and no parameters."""

    def __init__(self):
        super().__init__()
        self.register_buffer("cos_cached", torch.ones(4, device="meta"))

    def forward(self, hidden_states, position_ids):
        return hidden_states, hidden_states


class _StatelessRotary(nn.Module):
    """Stateless rotary (e.g. phi4mm LongRoPE) with no parameters or buffers."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden_states, position_ids):
        self.calls.append((hidden_states.device, position_ids.device))
        freq = torch.arange(0, 4, device=hidden_states.device, dtype=torch.float32)
        angles = position_ids.float()[..., None] * freq
        return angles.cos(), angles.sin()


class _DecoderLayer(nn.Module):
    def __init__(self, dim: int = 8, *, module_rotary: bool = False):
        super().__init__()
        self.self_attn = nn.Module()
        if module_rotary:
            self.self_attn.rotary_emb = _Rotary(dim)

    def forward(self, hidden_states, position_ids=None, position_embeddings=None, attention_mask=None, use_cache=False):
        cos, sin = position_embeddings
        return hidden_states + cos.mean() + sin.mean()


class _MultimodalModel(nn.Module):
    """`model.visual` + `model.audio_tower` + `model.language_model.rotary_emb`."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.rotary_pos_emb = _Rotary(dim=4)
        self.model.audio_tower = nn.Module()
        self.model.audio_tower.rotary_emb = _Rotary(dim=6)
        self.model.language_model = nn.Module()
        self.model.language_model.rotary_emb = _Rotary(dim=8)
        self.model.language_model.layers = nn.ModuleList([_DecoderLayer(dim=8)])


class _PerLayerRotaryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DecoderLayer(module_rotary=True)])


def _make_paro_processor(model: nn.Module | None, *, declared: str | None = None) -> ParoProcessor:
    processor = object.__new__(ParoProcessor)
    processor.gptq_model = SimpleNamespace(
        rotary_embedding=declared,
        prepare_layer_replay_kwargs=lambda *, layer, layer_input, additional_inputs, target_device: additional_inputs,
    )
    processor.model = model
    processor._rotary_lock = threading.Lock()
    processor._rotary_cache = {}
    processor._rotary_source_id = None
    return processor


def test_awq_and_paro_share_single_rotary_replay_owner():
    assert issubclass(AWQProcessor, RotaryReplayMixin)
    assert issubclass(ParoProcessor, RotaryReplayMixin)
    for method_name in (
        "_get_root_rotary",
        "_resolve_root_rotary",
        "_scan_root_rotary",
        "_get_rotary_device",
        "_get_rotary_for_device",
    ):
        assert getattr(ParoProcessor, method_name) is getattr(AWQProcessor, method_name)


def test_paro_root_rotary_resolves_nested_multimodal_decoder_rotary():
    model = _MultimodalModel()
    processor = _make_paro_processor(model)

    rotary = processor._get_root_rotary()

    assert rotary is model.model.language_model.rotary_emb
    assert rotary is not model.model.visual.rotary_pos_emb
    assert rotary is not model.model.audio_tower.rotary_emb
    assert processor._get_root_rotary() is rotary


def test_paro_root_rotary_prefers_declared_path_and_ignores_per_layer_rotaries():
    model = _MultimodalModel()
    declared_processor = _make_paro_processor(model, declared="model.visual.rotary_pos_emb")
    assert declared_processor._get_root_rotary() is model.model.visual.rotary_pos_emb

    per_layer_processor = _make_paro_processor(_PerLayerRotaryModel())
    assert per_layer_processor._get_root_rotary() is None

    none_model_processor = _make_paro_processor(None)
    assert none_model_processor._get_root_rotary() is None


def test_paro_prepare_group_forward_kwargs_builds_position_embeddings_for_nested_rotary():
    model = _MultimodalModel()
    processor = _make_paro_processor(model)
    layer = model.model.language_model.layers[0]
    x = torch.randn(1, 6, 8)

    kwargs = processor._prepare_group_forward_kwargs(
        layer=layer,
        x=x,
        attention_mask=None,
        position_ids=torch.arange(6).unsqueeze(0),
        input_kwargs={},
    )

    assert "position_embeddings" in kwargs
    cos, sin = kwargs["position_embeddings"]
    assert cos.shape == (1, 6, 8)
    assert sin.shape == (1, 6, 8)
    out = layer(x, **kwargs)
    assert out.shape == x.shape


def test_paro_stateless_and_buffer_only_rotary_device_handling():
    buffer_only = _BufferOnlyRotary()
    assert ParoProcessor._get_rotary_device(buffer_only, torch.device("cpu")) == torch.device("meta")

    stateless = _StatelessRotary()
    model = nn.Module()
    model.model = nn.Module()
    model.model.rotary_emb = stateless
    processor = _make_paro_processor(model)

    assert ParoProcessor._get_rotary_device(stateless, torch.device("meta")) == torch.device("meta")
    resolved = processor._get_rotary_for_device(torch.device("meta"))
    assert resolved is stateless
    assert processor._rotary_cache == {}

    layer = _DecoderLayer(dim=4)
    x = torch.empty(1, 5, 4, device="meta")
    kwargs = processor._prepare_group_forward_kwargs(
        layer=layer,
        x=x,
        attention_mask=None,
        position_ids=torch.empty(1, 5, dtype=torch.long, device="meta"),
        input_kwargs={},
    )
    cos, sin = kwargs["position_embeddings"]
    assert cos.device == torch.device("meta")
    assert sin.device == torch.device("meta")
    assert stateless.calls == [(torch.device("meta"), torch.device("meta"))]
    assert processor._rotary_cache == {}
