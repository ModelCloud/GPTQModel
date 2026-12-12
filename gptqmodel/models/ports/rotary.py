# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared per-layer-type rotary embedding.

One family declares its rope types and buffers once; every forward reads the
``<layer_type>_inv_freq`` pair. Families override ``compute_frequencies`` when
their scaling or partial-rotation layout differs, never the buffer plumbing.
"""

import torch
from torch import nn
from transformers import initialization as init
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update


class PatternRotaryEmbedding(nn.Module):
    """Rotary embedding with one nonpersistent frequency buffer per layer type."""

    def __init__(self, config, device=None, layer_types=None):
        super().__init__()
        self.config = config
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        self.layer_types = list(config.layer_types) if layer_types is None else list(layer_types)
        self.rope_type = {}
        self.attention_scaling = {}
        for kind in self.layer_types:
            params = (config.rope_parameters or {}).get(kind)
            if params is None:
                # Some families declare a layer type with no rotary parameters.
                continue
            self.rope_type[kind] = params["rope_type"]
            frequencies, scale = self.compute_frequencies(kind, device)
            self.attention_scaling[kind] = scale
            self.register_buffer(f"{kind}_inv_freq", frequencies, persistent=False)
            self.register_buffer(f"{kind}_original_inv_freq", frequencies.clone(), persistent=False)

    def compute_frequencies(self, kind, device=None):
        initialize = ROPE_INIT_FUNCTIONS.get(self.rope_type[kind], self.compute_default_rope_parameters)
        return initialize(self.config, device=device, layer_type=kind)

    @staticmethod
    def compute_default_rope_parameters(config, layer_type=None, **kwargs):
        head_dim = config.head_dim or config.hidden_size // config.attention_heads
        powers = torch.arange(0, head_dim, 2, dtype=torch.float32, device=kwargs.get("device")) / head_dim
        return (config.rope_parameters[layer_type]["rope_theta"] ** powers).reciprocal(), 1.0

    @torch.no_grad()
    def reset_frequencies(self):
        """Rebuild the nonpersistent buffers after meta-device loading."""

        for kind in self.rope_type:
            frequencies, _ = self.compute_frequencies(kind, self.get_buffer(f"{kind}_inv_freq").device)
            init.copy_(self.get_buffer(f"{kind}_inv_freq"), frequencies)
            init.copy_(self.get_buffer(f"{kind}_original_inv_freq"), frequencies)

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, layer_type):
        frequencies = self.get_buffer(f"{layer_type}_inv_freq")
        angles = position_ids.float().unsqueeze(-1) * frequencies.float()
        phase = torch.cat([angles, angles], dim=-1)
        scale = self.attention_scaling[layer_type]
        return (phase.cos() * scale).to(x.dtype), (phase.sin() * scale).to(x.dtype)
