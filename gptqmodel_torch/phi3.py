# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Phi-3 causal decoder."""

from functools import partial

from .attention_keys import FUSED_PROJECTION_ALIASES
from .checkpoint import split_gate_up_index
from .checkpoint_keys import canonicalize_checkpoint_key
from .llama import _MLP, _Attention, _CanonicalAttention, _Layer, _rotary, _StandaloneDecoder, packed_linear
from .llama_layers import FusedSwiGLU
from .model_nodes import describe_text_model
from .nn import apply_rotary_prefix, longrope_tables
from .phi_config import phi3_config


class _Phi3Attention(_Attention):
    is_fused_qkv = True

    def position_qk(self, q, k, rotations):
        return apply_rotary_prefix(q, *rotations), apply_rotary_prefix(k, *rotations)


class _CanonicalPhi3Attention(_Phi3Attention, _CanonicalAttention):
    pass


class _FusedPhi3MLP(FusedSwiGLU):
    def __init__(self, config, group):
        super().__init__(
            config["hidden_size"], config["intermediate_size"], bias=False,
            linear=partial(packed_linear, config, group_size=group),
        )


class _Phi3Backbone(_StandaloneDecoder):
    attention_class = _Phi3Attention
    family = "phi3"
    multimodal_rotary = False

    def layer_class(self, config, index, heads, kv_heads, head_dim, group):
        return _Layer(
            config, index, heads, kv_heads, head_dim, group, attention_class=self.attention_class,
            mlp_class=_FusedPhi3MLP if index in self._fused_layers else _MLP,
        )

    def __init__(self, config, *, fused_layers=()):
        settings, self.longrope, self.rotary_width = phi3_config(config, multimodal=self.multimodal_rotary)
        self._fused_layers = frozenset(fused_layers)
        self.dispatch_full_prefill = self.longrope is not None
        super().__init__(settings)
        if self.longrope is not None:
            self.config = {"rms_norm_eps": 1e-5, **config}

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if not self.dispatch_full_prefill:
            return _rotary(position_ids, self.rotary_width, self.rope, dtype)
        return longrope_tables(position_ids, self.last_rotary_position(position_ids, cache), self.rotary_width,
                               self.longrope, dtype)

    def last_rotary_position(self, position_ids, cache):
        if getattr(cache, "is_paged_dispatch_cache", False):
            return position_ids.amax(dim=-1, keepdim=True)
        return position_ids.max()

    @classmethod
    def from_packed_index(cls, config, index):
        return cls(config, fused_layers=fused_gate_up_layers(config, index))

    def normalize_checkpoint_index(self, index):
        return split_gate_up_index(index, self.config, fused_layers=self._fused_layers)


class StandalonePhi3(_Phi3Backbone):
    attention_class = _CanonicalPhi3Attention
    checkpoint_attention_aliases = FUSED_PROJECTION_ALIASES

    @staticmethod
    def checkpoint_export_key(name):
        """Publish the released fused ``gate_up_proj`` leaf."""
        return name.replace(".mlp.fused_gate_up.", ".mlp.gate_up_proj.")

    def __init__(self, config, *, fused_layers=()):
        super().__init__(config, fused_layers=fused_layers)
        describe_text_model(self)


def fused_gate_up_layers(config, index, prefix="model.layers"):
    # A packed gate/up operand may share AWQ words or a GPTQ group map.
    canonical = {
        canonicalize_checkpoint_key(name)
        for name in index.refs
        if name.endswith(".qweight")
    }
    return [
        i for i in range(config["layers_hidden"])
        if f"{prefix}.{i}.mlp.fused_gate_up.qweight" in canonical
    ]
