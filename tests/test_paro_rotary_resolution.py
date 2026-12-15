# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Paro replay must resolve the same decoder rotary as AWQ replay.

AWQ and Paro share the replay-rotary helpers. AWQ's copy gained nested
multimodal-rotary resolution (#4121/#4135) and stateless-rotary handling
(#6634), but Paro's copy did not. These tests pin the shared behavior from the
Paro side so the two processors cannot drift again.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel.looper.paro_processor import ParoProcessor


class _Rotary(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.register_buffer("inv_freq", torch.arange(dim, dtype=torch.float32))
        self.dim = dim

    def forward(self, hidden_states, position_ids):
        batch, seq = position_ids.shape[0], position_ids.shape[-1]
        return (
            torch.ones(batch, seq, self.dim),
            torch.zeros(batch, seq, self.dim),
        )


class _Attention(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)

    def forward(self, hidden_states, position_ids=None, position_embeddings=None):
        # Mirrors multimodal attention bodies: `cos, sin = position_embeddings`.
        cos, sin = position_embeddings
        return hidden_states + cos.mean() + sin.mean()


class _Layer(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.self_attn = _Attention(dim)

    def forward(
        self,
        hidden_states,
        position_ids=None,
        position_embeddings=None,
        use_cache=False,
    ):
        del use_cache
        return self.self_attn(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )


class _LanguageModel(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.rotary_emb = _Rotary(dim)
        self.layers = nn.ModuleList([_Layer(dim)])


class _Visual(nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.rotary_pos_emb = _Rotary(dim)


class _Core(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.visual = _Visual()
        self.language_model = _LanguageModel(dim)


class _MultimodalModel(nn.Module):
    """`model.visual` + `model.language_model.rotary_emb`, as on Qwen2-VL."""

    def __init__(self, dim: int = 8):
        super().__init__()
        self.model = _Core(dim)


class _PerLayerRotaryModel(nn.Module):
    """No model-level rotary: only `layers.0.self_attn.rotary_emb` (Nanbeige)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.rotary_emb = _Rotary()
        self.model.layers = nn.ModuleList([layer])


class _StatelessRotary(nn.Module):
    """Rotary with no parameters or buffers, like phi4mm's LongRoPE."""

    def forward(self, hidden_states, position_ids):
        return hidden_states, hidden_states


class _BufferOnlyRotary(nn.Module):
    """Rotary that keeps its state in a buffer other than `inv_freq`."""

    def __init__(self):
        super().__init__()
        self.register_buffer("freqs", torch.ones(4))

    def forward(self, hidden_states, position_ids):
        return hidden_states, hidden_states


def _processor(model: nn.Module, *, declared: str | None = None) -> ParoProcessor:
    processor = object.__new__(ParoProcessor)
    processor.gptq_model = SimpleNamespace(
        rotary_embedding=declared,
        prepare_layer_replay_kwargs=lambda **kwargs: kwargs["additional_inputs"],
    )
    processor.model = model
    processor._rotary_lock = threading.Lock()
    processor._rotary_cache = {}
    processor._rotary_source_id = None
    return processor


def test_paro_root_rotary_resolves_nested_language_model_rotary():
    model = _MultimodalModel()
    processor = _processor(model)

    rotary = processor._get_root_rotary()

    assert rotary is model.model.language_model.rotary_emb
    assert rotary is not model.model.visual.rotary_pos_emb
    # The resolved value is cached, including a resolved `None`.
    assert processor._get_root_rotary() is rotary


def test_paro_root_rotary_skips_per_layer_rotaries_and_vision_towers():
    processor = _processor(_PerLayerRotaryModel())
    assert processor._get_root_rotary() is None

    vision_only = nn.Module()
    vision_only.visual = _Visual()
    assert _processor(vision_only)._get_root_rotary() is None


def test_paro_declared_rotary_path_wins_over_the_scan():
    model = _MultimodalModel()
    declared = _Rotary()
    model.model.declared_rotary = declared
    processor = _processor(model, declared="model.declared_rotary")

    assert processor._get_root_rotary() is declared


def test_paro_group_replay_builds_position_embeddings_from_nested_rotary():
    model = _MultimodalModel()
    processor = _processor(model)
    layer = model.model.language_model.layers[0]
    hidden = torch.randn(1, 3, 8)

    kwargs = processor._prepare_group_forward_kwargs(
        layer,
        x=hidden,
        input_kwargs={},
        attention_mask=None,
        position_ids=None,
        cache=False,
    )

    assert "position_embeddings" in kwargs
    assert kwargs["position_embeddings"][0].shape == (1, 3, 8)
    # Before the shared fix this raised:
    # TypeError: cannot unpack non-iterable NoneType object
    output = layer(hidden, **kwargs)
    assert output.shape == hidden.shape


def test_paro_stateless_rotary_is_used_in_place_on_the_replay_device():
    rotary = _StatelessRotary()
    model = nn.Module()
    model.model = nn.Module()
    model.model.rotary_emb = rotary
    processor = _processor(model)

    resolved = processor._get_rotary_for_device(torch.device("meta"))

    assert resolved is rotary
    assert processor._rotary_cache == {}


def test_paro_rotary_device_includes_buffer_only_rotaries():
    rotary = _BufferOnlyRotary()
    model = nn.Module()
    model.model = nn.Module()
    model.model.rotary_emb = rotary
    processor = _processor(model)

    # The buffer lives on CPU; reporting the `meta` fallback would let replay
    # hand the CPU rotary to a meta-device input instead of moving a copy.
    assert processor._get_rotary_device(rotary, torch.device("meta")) == torch.device("cpu")
