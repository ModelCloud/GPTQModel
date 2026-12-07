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
        cfg = {
            "vocab_size": 262400,
            "hidden_size": 2048,
            "intermediate_size": 16384,
            "num_hidden_layers": 35,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh",
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "altup_num_inputs": 4,
            "altup_active_idx": 0,
            "altup_correct_scale": True,
            "altup_coef_clip": 120.0,
            "num_kv_shared_layers": 15,
            "laurel_rank": 64,
            "final_logit_softcapping": 30.0,
            **config,
        }
        n = cfg["num_hidden_layers"]
        if not cfg.get("layer_types"):
            cfg["layer_types"] = ["full_attention" if (i + 1) % 5 == 0 else "sliding_attention" for i in range(n)]
        mid = cfg["intermediate_size"]
        if isinstance(mid, int):
            cfg["intermediate_size"] = [mid] * n
        if cfg.get("activation_sparsity_pattern") is None:
            cfg["activation_sparsity_pattern"] = [0.95 if n > 10 and i < 10 else 0.0 for i in range(n)]
        if len(cfg["intermediate_size"]) != n or len(cfg["activation_sparsity_pattern"]) != n:
            raise ValueError("Gemma 3n requires MLP width and sparsity for each layer")
        cfg["global_head_dim"] = cfg["head_dim"]
        if not cfg.get("rope_parameters"):
            cfg["rope_parameters"] = {
                kind: {"rope_type": "default", "rope_theta": cfg.get(key, default)}
                for kind, key, default in [
                    ("sliding_attention", "rope_local_base_freq", 10000.0),
                    ("full_attention", "rope_theta", 1000000.0),
                ]
            }
        super().__init__(cfg)
        width = cfg["hidden_size"]
        self.model.altup_projections = nn.ModuleList(
            nn.Linear(width, width, bias=False) for _ in range(cfg["altup_num_inputs"] - 1)
        )
        self.model.altup_unembed_projections = nn.ModuleList(
            nn.Linear(width, width, bias=False) for _ in self.model.altup_projections
        )
        self.eval()

    def normalize_checkpoint_index(self, index, *, prefix="model.layers."):
        # E2B and E4B releases serialize full-width K/V projections and K norm on consumers.
        # These layers read their producer's cache and never use the checkpoint copies.
        refs = index.refs.copy()
        first = len(self.schedule) - self.config["num_kv_shared_layers"]
        dim = self.config["head_dim"]
        kv = dim * self.config["num_key_value_heads"]
        unused = {
            "k_norm.weight": (dim,),
            "k_proj.weight": (kv, self.config["hidden_size"]),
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
        valid = (ids >= 0) & (ids < self.config["vocab_size_per_layer_input"])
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
