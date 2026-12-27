# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3n text decoding with AltUp streams and Gemma's shared-KV attention."""

from functools import partial
from types import SimpleNamespace

import torch
from torch import nn

from .activations import ACT2FN
from .checkpoint import CheckpointIndexView
from .gemma3n_layers import Gemma3nTextAltUp, Gemma3nTextLaurelBlock, Gemma3nTextMLP, decoder_step, match_magnitude
from .gemma4 import StandaloneGemma4Text, _Attention, _Norm
from .gemma_config import gemma3n_text_config
from .llama import packed_linear


class _Layer(nn.Module):
    def __init__(self, cfg, layer, index, kind, shared, source, group, ple_width):
        super().__init__()
        self.config = SimpleNamespace(**cfg)
        self.self_attn = _Attention(cfg, layer, index, kind, shared, source, group)
        linear = partial(packed_linear, cfg, group_size=group)
        self.mlp = Gemma3nTextMLP(self.config, index, linear=linear)
        width, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "post_per_layer_input_norm",
        ):
            setattr(self, name, _Norm(width, eps))
        self.altup = Gemma3nTextAltUp(self.config)
        self.laurel = Gemma3nTextLaurelBlock(self.config)
        self.per_layer_input_gate = linear(width, ple_width, bias=False)
        self.per_layer_projection = linear(ple_width, width, bias=False)
        self.act_fn = ACT2FN[cfg["hidden_activation"]]

    def forward(self, x, rotations, mask, cache, shared, per_layer):
        return decoder_step(
            self, x, per_layer, lambda normalized: self.self_attn(normalized, rotations, mask, cache, shared)
        )


class StandaloneGemma3nText(StandaloneGemma4Text):
    family = "gemma3n_text"
    architecture = "Gemma3nForCausalLM"
    block_class = _Layer
    final_full_attention = False

    def __init__(self, config):
        cfg = gemma3n_text_config(config)
        super().__init__(cfg)
        width = cfg["hidden_size"]
        self.model.altup_projections = nn.ModuleList(
            nn.Linear(width, width, bias=False) for _ in range(cfg["altup"].inputs - 1)
        )
        self.model.altup_unembed_projections = nn.ModuleList(
            nn.Linear(width, width, bias=False) for _ in self.model.altup_projections
        )
        self.eval()

    def normalize_checkpoint_index(self, index, *, prefix="model.layers."):
        # E2B and E4B releases serialize full-width K/V projections and K norm on consumers.
        # These layers read their producer's cache and never use the checkpoint copies.
        refs = index.refs.copy()
        first = len(self.schedule) - self.config["kv_shared_layers"]
        dim = self.config["head_dim"]
        kv = dim * self.config["key_value_heads"]
        unused = {
            "k_norm.weight": (dim,),
            "k.weight": (kv, self.config["hidden_size"]),
            "k_proj.weight": (kv, self.config["hidden_size"]),
            "v.weight": (kv, self.config["hidden_size"]),
            "v_proj.weight": (kv, self.config["hidden_size"]),
        }
        for i in range(first, len(self.schedule)):
            for suffix, shape in unused.items():
                name = f"{prefix}{i}.self_attn.{suffix}"
                ref = refs.pop(name, None)
                if ref is not None and (
                    ref.shape != shape or ref.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                ):
                    raise ValueError(f"Invalid inactive Gemma 3n consumer tensor {name}: {ref.shape}, {ref.dtype}")
        return CheckpointIndexView(refs) if len(refs) != len(index.refs) else index

    def initialize_runtime_buffers(self, device):
        for layer in self.model.layers:
            layer.mlp.std_multiplier = layer.mlp.quantile(device)
            layer.altup.router_input_scale = torch.tensor(1 / self.config["hidden_size"], device=device)

    def lookup_per_layer_inputs(self, ids):
        valid = (ids >= 0) & (ids < self.config["ple"].vocab)
        return super().lookup_per_layer_inputs(torch.where(valid, ids, 0))

    def run_layers(self, x, input_ids, rotations, masks, cache, *, per_layer_inputs=None):
        if input_ids is None and per_layer_inputs is None:
            terms = self.project_per_layer_inputs(x)
        else:
            terms = self._per_layer_inputs(x, input_ids, per_layer_inputs)
        states = torch.stack([x] + [match_magnitude(proj(x), x) for proj in self.model.altup_projections])
        shared = {}
        for i, (layer, kind, window) in enumerate(zip(self.model.layers, self.schedule, self.layer_windows)):
            states = layer(states, rotations[kind], masks[window], cache, shared, terms[:, :, i])
        decoded = [states[0]] + [
            match_magnitude(proj(states[i + 1]), states[0])
            for i, proj in enumerate(self.model.altup_unembed_projections)
        ]
        return torch.stack(decoded).mean(0)
