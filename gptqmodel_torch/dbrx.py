# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone DBRX with fused QKV and header-backed expert views."""

import math
from dataclasses import replace

import pcre
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, TransposedCheckpointWeight
from .llama import _Attention, _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear
from .mixtral import apply_experts
from .nn import dbrx_topk


class _DbrxAttention(_Attention):

    def __init__(self, config, index, group):
        nn.Module.__init__(self)
        self.index = index
        width, heads = config["d_model"], config["attention_heads"]
        attn = config["attn_config"]
        self.head_dim = width // heads
        self.repeats = heads // attn["kv_n_heads"]
        self.per_head_qk_norm = False
        self.scale = None
        self.clip_qkv = attn.get("clip_qkv")
        kv = attn["kv_n_heads"] * self.head_dim
        self.is_fused_qkv = True
        self.fused_qkv_sizes = (width, kv, kv)
        self.fused_qkv = packed_linear(config, width, width + 2 * kv, group, False)
        self.out = packed_linear(config, width, width, group, False)

    def project_qkv(self, x):
        projections = super().project_qkv(x)
        if self.clip_qkv is not None:
            return tuple(t.clamp(-self.clip_qkv, self.clip_qkv) for t in projections)
        return projections


class _Expert(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width = config["d_model"]
        ffn = config["ffn_config"]
        inner = ffn["ffn_hidden_size"]
        self.gate = packed_linear(config, width, inner, group, False)
        self.up = packed_linear(config, width, inner, group, False)
        self.down = packed_linear(config, inner, width, group, False)
        options = dict(ffn.get("ffn_act_fn") or {"name": "silu"})
        name = options.pop("name", None)
        if name not in {"silu", "gelu", "relu"}:
            raise ValueError(f"Unsupported DBRX expert activation {name!r}")
        self.activation = getattr(F, name)
        self.options = options

    def forward(self, x):
        return self.down(self.activation(self.gate(x), **self.options) * self.up(x))


class _Block(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width, ffn = config["d_model"], config["ffn_config"]
        self.norm_attn_norm = nn.Module()
        self.norm_attn_norm.norm_1 = nn.LayerNorm(width, bias=False)
        self.norm_attn_norm.self_attn = _DbrxAttention(config, index, group)
        self.norm_attn_norm.norm_2 = nn.LayerNorm(width, bias=False)
        self.ffn = nn.Module()
        self.ffn.router = nn.Module()
        self.ffn.router.layer = nn.Linear(width, ffn["moe_num_experts"], bias=False)
        self.ffn.experts = nn.ModuleList(_Expert(config, group) for _ in range(ffn["moe_num_experts"]))
        self.top_k = ffn["moe_top_k"]
        self.norm_order = ffn.get("moe_normalize_expert_weights", 1)

    def forward(self, x, rotations, mask, cache):
        attn = self.norm_attn_norm
        x = x + attn.self_attn(attn.norm_1(x), rotations, mask, cache)
        tokens = attn.norm_2(x).flatten(0, 1)
        probabilities = self.ffn.router.layer(tokens).softmax(-1, dtype=torch.float32)
        weights, ids = dbrx_topk(probabilities, self.top_k, self.norm_order)
        return x + apply_experts(tokens, self.ffn.experts, ids, weights.to(tokens.dtype)).reshape_as(x)


class _Backbone(nn.Module):

    @property
    def layers(self):
        return self.blocks

    @property
    def norm(self):
        return self.final_layernorm


class StandaloneDbrx(_StandaloneDecoder):
    family = "dbrx"
    tied_embedding_key = "transformer.token_embedding.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            ["DbrxForCausalLM"],
        ):
            raise ValueError("Expected a DBRX causal language model checkpoint")
        if config.get("tie_word_embeddings", False):
            raise ValueError("DBRX requires distinct head and embedding weights")
        attn = {"kv_n_heads": 1, "rope_theta": 10000.0, **(config.get("attn_config") or {})}
        ffn = {"ffn_hidden_size": 3584, "moe_num_experts": 4, "moe_top_k": 1, **(config.get("ffn_config") or {})}
        width = _positive_int(config.get("d_model", 2048), "d_model")
        heads = _positive_int(config.get("attention_heads", 16), "attention_heads")
        layers = _positive_int(config.get("layers_hidden", 24), "layers_hidden")
        vocab = _positive_int(config.get("vocab", 32000), "vocab")
        kv = _positive_int(attn["kv_n_heads"], "kv_n_heads")
        if width % heads or heads % kv or (width // heads) % 2:
            raise ValueError("DBRX requires divisible grouped heads and an even head width")
        _positive_int(ffn["ffn_hidden_size"], "ffn_hidden_size")
        if _positive_int(ffn["moe_top_k"], "moe_top_k") > _positive_int(ffn["moe_num_experts"], "moe_num_experts"):
            raise ValueError("moe_top_k exceeds moe_num_experts")
        clip = attn.get("clip_qkv")
        if clip is not None and (type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0):
            raise ValueError("clip_qkv must be a finite nonnegative number")
        rope = config.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("DBRX supports default rotary embeddings")
        theta = rope.get("rope_theta", attn["rope_theta"])
        self.rope = {"type": "default", "theta": _positive_float(theta, "rope_theta")}
        self.config = {
            **config,
            "d_model": width,
            "hidden_size": width,
            "attention_heads": heads,
            "vocab": vocab,
            "attn_config": attn,
            "ffn_config": ffn,
        }
        self.head_dim = width // heads
        self.window = None
        self.mixed_windows = False
        self.layer_windows = (None,) * layers
        self.transformer = _Backbone()
        self.transformer.token_embedding = nn.Embedding(vocab, width)
        group = packed_group_size(config)
        self.transformer.blocks = nn.ModuleList(_Block(self.config, i, group) for i in range(layers))
        self.transformer.final_layernorm = nn.LayerNorm(width, bias=False)
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.eval()

    @property
    def model(self):
        return self.transformer

    def project_logits(self, hidden):
        return self.lm_head(hidden).float()

    def normalize_checkpoint_index(self, index):
        width = self.config["d_model"]
        ffn = self.config["ffn_config"]
        inner, count = ffn["ffn_hidden_size"], ffn["moe_num_experts"]
        refs = {}

        def insert(key, ref):
            if key in refs:
                raise ValueError(f"Conflicting DBRX checkpoint tensors for {key}")
            refs[key] = ref

        for name, ref in index.refs.items():
            expert = pcre.fullmatch(r"(transformer\.blocks\.\d+\.ffn\.experts)\.mlp\.(w1|v1|w2)", name)
            if expert:
                projection = {"w1": "gate", "v1": "up", "w2": "down"}[expert[2]]
                pieces = [(f"{expert[1]}.{i}.{projection}.weight", inner) for i in range(count)]
            else:
                insert(name, ref)
                continue
            if ref.shape != (sum(rows for _, rows in pieces), width) or ref.dtype not in (
                torch.float32,
                torch.float16,
                torch.bfloat16,
            ):
                raise ValueError(f"Invalid DBRX fused tensor {name}: {ref.shape}, {ref.dtype}")
            begin = ref.wire.begin
            for key, rows in pieces:
                end = begin + rows * width * ref.dtype.itemsize
                view = replace(ref, wire=ref.wire._replace(begin=begin, end=end, shape=(rows, width)))
                insert(key, TransposedCheckpointWeight(key, view) if expert and expert[2] == "w2" else view)
                begin = end
        return CheckpointIndexView(refs)
