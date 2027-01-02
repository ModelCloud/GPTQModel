# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The single rotary-embedding standard.

Every port uses one of two shapes:

* :class:`RotaryEmbedding` — one rope pattern for the whole model, with plain
  ``inv_freq`` / ``original_inv_freq`` buffers.
* :class:`PatternRotaryEmbedding` — one rope pattern per layer type, with
  ``<layer_type>_inv_freq`` / ``<layer_type>_original_inv_freq`` buffer pairs.

Families vary only through declared hooks: ``layout`` (split-half or
interleaved), ``compute_frequencies`` (scaling, partial rotation, zero tail),
and an optional ``position_scale``. Buffer registration, scaling, the cos/sin
phase, and meta-device reset live here and are never reimplemented per family.
"""

import torch
from torch import nn

from gptqmodel_torch.nn import rotary_cos_sin

from .rope_parameters import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from .runtime import initialization as init


SPLIT_HALF = "split_half"
INTERLEAVED = "interleaved"


def default_rotary_frequencies(head_dim, theta, device=None):
    """Inverse frequencies of the default rope for an explicit width and base."""

    powers = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    return 1.0 / (theta ** (powers / head_dim)), 1.0


def default_rope_frequencies(config, device=None, layer_type=None):
    """Inverse frequencies of the default rope, honoring partial rotation."""

    params = config.rope_parameters[layer_type] if layer_type is not None else config.rope_parameters
    head_dim = params.get("head_dim") or config.head_dim or config.hidden_size // config.attn_heads
    width = int(head_dim * params.get("partial_rotary_factor", 1.0))
    powers = torch.arange(0, width, 2, dtype=torch.float32, device=device) / width
    return (params["rope_theta"] ** powers).reciprocal(), 1.0


class RotaryEmbedding(nn.Module):
    """One rope pattern for the whole model.

    Set ``output_dtype`` for a family that consumes a fixed-width phase table.
    """
    initialize_rotary_pair = True

    layout = SPLIT_HALF
    output_dtype = None
    inv_freq_persistent = False

    def __init__(self, config, device=None):
        super().__init__()
        self.config = config
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        self.rope_type = config.rope_parameters["rope_type"]
        frequencies, self.attention_scaling = self.compute_frequencies(device)
        self.register_buffer("inv_freq", frequencies, persistent=self.inv_freq_persistent)
        self.register_buffer("original_inv_freq", frequencies.clone(), persistent=False)

    def compute_frequencies(self, device=None):
        initialize = ROPE_INIT_FUNCTIONS.get(self.rope_type, self.compute_default_rope_parameters)
        return initialize(self.config, device=device)

    def rebuild_non_persistent_buffers(self):
        frequencies, _ = self.compute_frequencies(device="cpu")
        buffers = {"original_inv_freq": frequencies.clone()}
        if not self.inv_freq_persistent:
            buffers["inv_freq"] = frequencies
        return buffers

    def active_inv_freq(self):
        """Return the inverse frequencies used for the current forward pass."""

        return self.inv_freq

    @staticmethod
    def compute_default_rope_parameters(config, device=None, **kwargs):
        return default_rope_frequencies(config, device)

    @torch.no_grad()
    def reset_frequencies(self):
        """Rebuild the nonpersistent buffers after meta-device loading."""

        frequencies, _ = self.compute_frequencies(self.inv_freq.device)
        if not self.inv_freq_persistent:
            init.copy_(self.inv_freq, frequencies)
        init.copy_(self.original_inv_freq, frequencies)

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, *, phase_scale=None):
        return rotary_cos_sin(
            position_ids,
            self.active_inv_freq(),
            self.output_dtype or x.dtype,
            self.attention_scaling,
            interleaved=self.layout == INTERLEAVED,
            phase_scale=phase_scale,
        )


class PatternRotaryEmbedding(nn.Module):
    """One rope pattern per layer type, selected by ``layer_type``."""

    layout = SPLIT_HALF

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

    def rebuild_non_persistent_buffers(self):
        values = {}
        for kind in self.rope_type:
            frequencies, _ = self.compute_frequencies(kind, device="cpu")
            values[f"{kind}_inv_freq"] = frequencies
            values[f"{kind}_original_inv_freq"] = frequencies.clone()
        return values

    @staticmethod
    def compute_default_rope_parameters(config, layer_type=None, **kwargs):
        return default_rope_frequencies(config, kwargs.get("device"), layer_type)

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
        return rotary_cos_sin(
            position_ids,
            self.get_buffer(f"{layer_type}_inv_freq"),
            x.dtype,
            self.attention_scaling[layer_type],
            interleaved=self.layout == INTERLEAVED,
        )


class BatchedRotaryForward:
    """Standard batched phase for a module that owns ``inv_freq`` itself.

    Families with stateful or per-request frequency state (dynamic NTK, SWA
    variants) keep their own buffers and reuse this forward instead of copying
    the phase.
    """

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        inv_freq = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        positions = position_ids[:, None, :].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq.float() @ positions.float()).transpose(1, 2)
            phase = torch.cat((freqs, freqs), dim=-1)
            cos = phase.cos() * self.attention_scaling
            sin = phase.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class VisionRotaryEmbedding(nn.Module):
    """Outer-product rotary table for vision patch positions.

    Vision towers rotate patch coordinates rather than token positions, so the
    caller passes a patch count and receives the ``[seqlen, dim / 2]`` table.
    """

    def __init__(self, dim, theta=10000.0):
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rebuild_non_persistent_buffers(self):
        inv_freq = 1.0 / (
            self.theta
            ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim)
        )
        return {"inv_freq": inv_freq}

    def forward(self, seqlen):
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        return torch.outer(seq, self.inv_freq)
