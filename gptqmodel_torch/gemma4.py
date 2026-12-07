# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense Gemma 4 causal decoders with per-layer token inputs and shared attention KV."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .gemma import _gemma_attention, _GemmaEmbedding, _GemmaMLP
from .llama import _StandaloneDecoder, packed_group_size, packed_linear
from .nn import apply_rotary, rotary_cos_sin, scaled_embedding_ids


class _Norm(nn.Module):
    def __init__(self, width, eps, scaled=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width)) if scaled else None
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * (y.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


class _Attention(nn.Module):
    def __init__(self, cfg, layer, index, kind, shared, source, group):
        super().__init__()
        self.index = index
        self.kind = kind
        self.shared = shared
        self.source = source
        width = cfg["hidden_size"]
        self.dim = layer["head_dim"]
        self.heads = layer["num_attention_heads"]
        kv = layer["num_key_value_heads"]
        if self.heads % kv or self.dim % 2:
            raise ValueError("Gemma 4 requires divisible query/KV heads and an even rotary width")
        self.repeats = self.heads // kv
        eps = cfg["rms_norm_eps"]
        bias = cfg.get("attention_bias", False)
        self.q_proj = packed_linear(cfg, width, self.heads * self.dim, group, bias)
        self.q_norm = _Norm(self.dim, eps)
        if not shared:
            self.k_proj = packed_linear(cfg, width, kv * self.dim, group, bias)
            self.k_norm = _Norm(self.dim, eps)
            self.v_norm = _Norm(self.dim, eps, False)
            if kind != "full_attention" or not cfg.get("attention_k_eq_v", False):
                self.v_proj = packed_linear(cfg, width, kv * self.dim, group, bias)
        self.o_proj = packed_linear(cfg, self.heads * self.dim, width, group, bias)

    def forward(self, x, rotation, mask, cache, shared_kv):
        shape = (*x.shape[:2], -1, self.dim)
        q = apply_rotary(self.q_norm(self.q_proj(x).reshape(shape)).transpose(1, 2), *rotation)
        if self.shared:
            k, v = shared_kv[self.kind]
        else:
            raw = self.k_proj(x).reshape(shape)
            v = self.v_proj(x).reshape(shape) if hasattr(self, "v_proj") else raw
            k = apply_rotary(self.k_norm(raw).transpose(1, 2), *rotation)
            v = self.v_norm(v).transpose(1, 2)
            if cache is not None:
                k, v = cache.update(k, v, self.index)
            if self.source:
                shared_kv[self.kind] = (k, v)
        if self.repeats != 1:
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)
        y = _gemma_attention(q, k, v, mask, 1.0)
        return self.o_proj(y.transpose(1, 2).reshape(*x.shape[:2], -1))


class _Layer(nn.Module):
    def __init__(self, cfg, layer, index, kind, shared, source, group, ple_width):
        super().__init__()
        width, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.self_attn = _Attention(cfg, layer, index, kind, shared, source, group)
        self.mlp = _GemmaMLP(
            {
                **cfg,
                "intermediate_size": layer["intermediate_size"]
                * (2 if shared and cfg.get("use_double_wide_mlp") else 1),
            },
            group,
        )
        self.input_layernorm = _Norm(width, eps)
        self.post_attention_layernorm = _Norm(width, eps)
        self.pre_feedforward_layernorm = _Norm(width, eps)
        self.post_feedforward_layernorm = _Norm(width, eps)
        self.register_buffer("layer_scalar", torch.ones(1))
        if ple_width:
            self.per_layer_input_gate = packed_linear(cfg, width, ple_width, group, False)
            self.per_layer_projection = packed_linear(cfg, ple_width, width, group, False)
            self.post_per_layer_input_norm = _Norm(width, eps)

    def forward(self, x, rotation, mask, cache, shared_kv, per_layer):
        x = x + self.post_attention_layernorm(
            self.self_attn(self.input_layernorm(x), rotation, mask, cache, shared_kv)
        )
        x = x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))
        if per_layer is not None:
            gate = self.per_layer_input_gate(x)
            if self.mlp.activation == "silu":
                gate = F.silu(gate)
            else:
                gate = F.gelu(gate, approximate="none" if self.mlp.activation == "gelu" else "tanh")
            x = x + self.post_per_layer_input_norm(self.per_layer_projection(gate * per_layer))
        return x * self.layer_scalar


class StandaloneGemma4Text(_StandaloneDecoder):
    family = "gemma4_text"
    architecture = "Gemma4ForCausalLM"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            [self.architecture],
        ):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        if config.get("enable_moe_block") or config.get("use_bidirectional_attention") == "all":
            raise ValueError("Standalone Gemma 4 supports dense causal decoding")
        cfg = {
            "vocab_size": 262144,
            "hidden_size": 2304,
            "intermediate_size": 9216,
            "num_hidden_layers": 30,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": True,
            **config,
        }
        n = cfg["num_hidden_layers"]
        schedule = list(
            cfg.get("layer_types") or ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(n)]
        )
        if len(schedule) != n or not n or any(t not in ("sliding_attention", "full_attention") for t in schedule):
            raise ValueError("Invalid Gemma 4 attention layer schedule")
        schedule[-1] = "full_attention"
        window = cfg.get("sliding_window", 1024 if self.family == "gemma4_unified_text" else 512)
        self.layer_windows = tuple(window if kind == "sliding_attention" else None for kind in schedule)
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]
        count = cfg.get("num_kv_shared_layers", 0)
        first = n - count
        if not 0 <= count < n or set(schedule[first:]) - set(schedule[:first]):
            raise ValueError("Each shared Gemma 4 attention type requires a preceding KV producer")
        self.config = cfg
        self.schedule = schedule
        width = cfg["hidden_size"]
        eps = cfg["rms_norm_eps"]
        group = packed_group_size(cfg)
        self.model = nn.Module()
        self.model.embed_tokens = _GemmaEmbedding(cfg["vocab_size"], width)
        self.ple_width = cfg.get("hidden_size_per_layer_input", 256) if self.family == "gemma4_text" else 0
        if self.ple_width:
            self.model.embed_tokens_per_layer = nn.Embedding(
                cfg.get("vocab_size_per_layer_input", 262144), n * self.ple_width
            )
            self.model.per_layer_model_projection = nn.Linear(width, n * self.ple_width, bias=False)
            self.model.per_layer_projection_norm = _Norm(self.ple_width, eps)
        self.model.layers = nn.ModuleList()
        self.rotary_widths = {}
        producer_heads = {}
        overrides = cfg.get("per_layer_config")
        for index, kind in enumerate(schedule):
            layer = dict(cfg)
            if overrides is None and kind == "full_attention":
                layer["head_dim"] = cfg.get("global_head_dim", 512)
                if cfg.get("attention_k_eq_v") and cfg.get("num_global_key_value_heads") is not None:
                    layer["num_key_value_heads"] = cfg["num_global_key_value_heads"]
            elif overrides is not None:
                layer.update(overrides.get(str(index), overrides.get(index, {})))
            dim = layer["head_dim"]
            if self.rotary_widths.setdefault(kind, dim) != dim:
                raise ValueError("Gemma 4 layers of one attention type must share rotary width")
            shared = index >= first
            source = count > 0 and not shared and kind not in schedule[index + 1 : first]
            if source:
                producer_heads[kind] = layer["num_key_value_heads"]
            if shared and producer_heads[kind] != layer["num_key_value_heads"]:
                raise ValueError("Shared Gemma 4 KV heads must match their producer")
            self.model.layers.append(_Layer(cfg, layer, index, kind, shared, source, group, self.ple_width))
        self.rotary = cfg.get("rope_parameters") or {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
        }
        for kind in self.rotary_widths:
            r = self.rotary[kind]
            if (
                r.get("rope_type", "default") not in ("default", "proportional")
                or not 0 < r.get("partial_rotary_factor", 1) <= 1
            ):
                raise ValueError("Unsupported Gemma 4 rotary parameters")
        self.model.norm = _Norm(width, eps)
        self.lm_head = nn.Linear(width, cfg["vocab_size"], bias=False)
        self.tie_weights()
        self.eval()

    def rotary_embeddings(self, position_ids, dtype):
        out = {}
        for kind, dim in self.rotary_widths.items():
            p = self.rotary[kind]
            freq = p["rope_theta"] ** (-torch.arange(0, dim, 2, device=position_ids.device, dtype=torch.float32) / dim)
            if p.get("rope_type") == "proportional":
                freq[int(dim * p.get("partial_rotary_factor", 1)) // 2 :] = 0
            out[kind] = tuple(t.unsqueeze(1) for t in rotary_cos_sin(position_ids, freq, dtype))
        return out

    def lookup_per_layer_inputs(self, ids):
        terms = self.model.embed_tokens_per_layer(ids).unflatten(-1, (-1, self.ple_width))
        return terms * terms.new_tensor(math.sqrt(self.ple_width))

    def _per_layer_inputs(self, x, ids, terms):
        if terms is None:
            if ids is None:
                weight = self.model.embed_tokens.weight
                ids = scaled_embedding_ids(weight, math.sqrt(weight.size(1)), x)
            terms = self.lookup_per_layer_inputs(ids)
        elif terms.shape != (*x.shape[:2], len(self.model.layers), self.ple_width):
            raise ValueError("per_layer_inputs must match batch, sequence, layer count and per-layer input width")
        projected = self.model.per_layer_model_projection(x) * self.config["hidden_size"] ** -0.5
        projected = self.model.per_layer_projection_norm(projected.unflatten(-1, (-1, self.ple_width)))
        return (projected + terms) * 2**-0.5

    def run_layers(self, x, input_ids, rotations, masks, cache, *, per_layer_inputs=None):
        if per_layer_inputs is not None and not self.ple_width:
            raise ValueError("This Gemma 4 decoder has no per-layer input embeddings")
        inputs = self._per_layer_inputs(x, input_ids, per_layer_inputs) if self.ple_width else None
        shared = {}
        for i, (layer, kind, window) in enumerate(zip(self.model.layers, self.schedule, self.layer_windows)):
            x = layer(x, rotations[kind], masks[window], cache, shared, None if inputs is None else inputs[:, :, i])
        return x

    def project_logits(self, hidden):
        logits = self.lm_head(hidden)
        cap = self.config.get("final_logit_softcapping")
        return logits if cap is None else (logits / cap).tanh() * cap


class StandaloneGemma4UnifiedText(StandaloneGemma4Text):
    family = "gemma4_unified_text"
    architecture = "Gemma4UnifiedForCausalLM"
