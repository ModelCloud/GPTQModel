# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Phi-3 causal decoder."""

from functools import partial

import torch

from .checkpoint import split_gate_up_index
from .llama import _MLP, _Attention, _Layer, _rotary, _StandaloneDecoder, packed_linear
from .llama_layers import FusedSwiGLU
from .nn import apply_rotary_prefix, rotary_cos_sin
from .phi_config import phi3_config


class _Phi3Attention(_Attention):
    fused_qkv = True

    def position_qk(self, q, k, rotations):
        return apply_rotary_prefix(q, *rotations), apply_rotary_prefix(k, *rotations)


class _FusedPhi3MLP(FusedSwiGLU):
    def __init__(self, config, group):
        super().__init__(
            config["hidden_size"], config["intermediate_size"], bias=False,
            linear=partial(packed_linear, config, group_size=group),
        )


class StandalonePhi3(_StandaloneDecoder):
    family = "phi3"
    multimodal_rotary = False

    def layer_class(self, config, index, heads, kv_heads, head_dim, group):
        return _Layer(
            config, index, heads, kv_heads, head_dim, group, attention_class=_Phi3Attention,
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
        device = position_ids.device
        short, long = torch.tensor(self.longrope.factors, device=device, dtype=torch.float32)
        last = self.last_rotary_position(position_ids, cache)
        factors = torch.where(last >= self.longrope.original_length, long, short).unsqueeze(-2)
        powers = torch.arange(0, self.rotary_width, 2, device=device, dtype=torch.float32) / self.rotary_width
        inverse = (factors * self.rope["theta"] ** powers).reciprocal()
        cos, sin = rotary_cos_sin(position_ids, inverse, dtype, self.longrope.scale)
        return cos.unsqueeze(1), sin.unsqueeze(1)

    def last_rotary_position(self, position_ids, cache):
        if getattr(cache, "is_paged_dispatch_cache", False):
            return position_ids.amax(dim=-1, keepdim=True)
        return position_ids.max()

    @classmethod
    def from_packed_index(cls, config, index):
        return cls(config, fused_layers=fused_gate_up_layers(config, index))

    def normalize_checkpoint_index(self, index):
        return split_gate_up_index(index, self.config, fused_layers=self._fused_layers)


def fused_gate_up_layers(config, index, prefix="model.layers"):
    # A packed gate/up operand may share AWQ words or a GPTQ group map.
    return [
        i for i in range(config["num_hidden_layers"])
        if f"{prefix}.{i}.mlp.gate_up_proj.qweight" in index.refs
    ]
