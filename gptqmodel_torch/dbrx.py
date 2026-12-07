# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone DBRX with split packed projections and header-backed fused expert views."""

import math
import re
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .llama import _Attention, _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear
from .mixtral import apply_experts
from .nn import dbrx_topk


class _DbrxAttention(_Attention):
    @property
    def o_proj(self):
        return self.out_proj

    def __init__(self, config, index, group):
        nn.Module.__init__(self)
        self.index = index
        width, heads = config["d_model"], config["n_heads"]
        attn = config["attn_config"]
        self.head_dim = width // heads
        self.repeats = heads // attn["kv_n_heads"]
        self.per_head_qk_norm = False
        self.scale = None
        self.clip_qkv = attn.get("clip_qkv")
        kv = attn["kv_n_heads"] * self.head_dim
        self.q_proj = packed_linear(config, width, width, group, False)
        self.k_proj = packed_linear(config, width, kv, group, False)
        self.v_proj = packed_linear(config, width, kv, group, False)
        self.out_proj = packed_linear(config, width, width, group, False)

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
        self.w1 = packed_linear(config, width, inner, group, False)
        self.v1 = packed_linear(config, width, inner, group, False)
        self.w2 = packed_linear(config, inner, width, group, False)
        options = dict(ffn.get("ffn_act_fn") or {"name": "silu"})
        name = options.pop("name", None)
        if name not in {"silu", "gelu", "relu"}:
            raise ValueError(f"Unsupported DBRX expert activation {name!r}")
        self.activation = getattr(F, name)
        self.options = options

    def forward(self, x):
        return self.w2(self.activation(self.w1(x), **self.options) * self.v1(x))


class _Block(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width, ffn = config["d_model"], config["ffn_config"]
        self.norm_attn_norm = nn.Module()
        self.norm_attn_norm.norm_1 = nn.LayerNorm(width, bias=False)
        self.norm_attn_norm.attn = _DbrxAttention(config, index, group)
        self.norm_attn_norm.norm_2 = nn.LayerNorm(width, bias=False)
        self.ffn = nn.Module()
        self.ffn.router = nn.Module()
        self.ffn.router.layer = nn.Linear(width, ffn["moe_num_experts"], bias=False)
        self.ffn.experts = nn.Module()
        self.ffn.experts.mlp = nn.ModuleList(_Expert(config, group) for _ in range(ffn["moe_num_experts"]))
        self.top_k = ffn["moe_top_k"]
        self.norm_order = ffn.get("moe_normalize_expert_weights", 1)
        self.uniform = ffn.get("uniform_expert_assignment", False)

    def forward(self, x, rotations, mask, cache):
        attn = self.norm_attn_norm
        x = x + attn.attn(attn.norm_1(x), rotations, mask, cache)
        tokens = attn.norm_2(x).flatten(0, 1)
        probabilities = self.ffn.router.layer(tokens).softmax(-1, dtype=torch.float32)
        weights, ids = dbrx_topk(probabilities, self.top_k, self.norm_order, self.uniform)
        if self.uniform and getattr(cache, "is_paged_dispatch_cache", False) and x.size(0) > 1:
            # Independent requests start their diagnostic round-robin assignment
            # at zero, regardless of their position within a dispatch cohort.
            ids = ids[: x.size(1)].repeat(x.size(0), 1)
        return x + apply_experts(tokens, self.ffn.experts.mlp, ids, weights.to(tokens.dtype)).reshape_as(x)


class _Backbone(nn.Module):
    @property
    def embed_tokens(self):
        return self.wte

    @property
    def layers(self):
        return self.blocks

    @property
    def norm(self):
        return self.norm_f


@dataclass(frozen=True)
class _TransposedExpert:
    """Transpose only the selected expert and requested output tile for packing w2."""

    name: str
    source: object

    @property
    def shape(self):
        return self.source.shape[::-1]

    @property
    def wire(self):
        return self.source.wire

    @property
    def dtype(self):
        return self.source.dtype

    def load(self, *, rows=None):
        transposed = self.source.load().T
        return transposed if rows is None else transposed[slice(*rows)]


class StandaloneDbrxConverted(_StandaloneDecoder):
    family = "dbrx_converted"
    tied_embedding_key = "transformer.wte.weight"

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
        heads = _positive_int(config.get("n_heads", 16), "n_heads")
        layers = _positive_int(config.get("n_layers", 24), "n_layers")
        vocab = _positive_int(config.get("vocab_size", 32000), "vocab_size")
        kv = _positive_int(attn["kv_n_heads"], "kv_n_heads")
        if width % heads or heads % kv or (width // heads) % 2:
            raise ValueError("DBRX requires divisible grouped heads and an even head width")
        _positive_int(ffn["ffn_hidden_size"], "ffn_hidden_size")
        if _positive_int(ffn["moe_top_k"], "moe_top_k") > _positive_int(ffn["moe_num_experts"], "moe_num_experts"):
            raise ValueError("moe_top_k exceeds moe_num_experts")
        clip = attn.get("clip_qkv")
        if clip is not None and (type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0):
            raise ValueError("clip_qkv must be a finite nonnegative number")
        theta = attn["rope_theta"]
        if self.family == "dbrx":
            # Modern fused DBRX declares rotary settings on the parent; original files used attn_config.
            rope = config.get("rope_parameters") or {}
            if rope.get("rope_type", "default") != "default":
                raise ValueError("Converted DBRX supports default rotary embeddings")
            theta = rope.get("rope_theta", theta)
            attn["rope_theta"] = theta
            ffn["uniform_expert_assignment"] = False
        self.rope = {"type": "default", "theta": _positive_float(theta, "rope_theta")}
        self.config = {
            **config,
            "d_model": width,
            "hidden_size": width,
            "n_heads": heads,
            "vocab_size": vocab,
            "attn_config": attn,
            "ffn_config": ffn,
        }
        self.packed_config = {**config, "model_type": "dbrx_converted", "attn_config": attn, "ffn_config": ffn}
        self.head_dim = width // heads
        self.window = None
        self.mixed_windows = False
        self.layer_windows = (None,) * layers
        self.transformer = _Backbone()
        self.transformer.wte = nn.Embedding(vocab, width)
        group = packed_group_size(config)
        self.transformer.blocks = nn.ModuleList(_Block(self.config, i, group) for i in range(layers))
        self.transformer.norm_f = nn.LayerNorm(width, bias=False)
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.eval()

    @property
    def model(self):
        return self.transformer

    def project_logits(self, hidden):
        return self.lm_head(hidden).float()

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        if self.config["ffn_config"].get("uniform_expert_assignment"):
            # This diagnostic policy restarts expert ordinals on each forward.
            # Match a single native request's complete prompt then cached decode.
            dispatch.full_prefill = True
            dispatch.model_masks = True
        return dispatch


class StandaloneDbrx(StandaloneDbrxConverted):
    family = "dbrx"

    def normalize_checkpoint_index(self, index):
        width = self.config["d_model"]
        kv = self.head_dim * self.config["attn_config"]["kv_n_heads"]
        ffn = self.config["ffn_config"]
        inner, count = ffn["ffn_hidden_size"], ffn["moe_num_experts"]
        refs = {}

        def insert(key, ref):
            if key in refs:
                raise ValueError(f"Conflicting DBRX checkpoint tensors for {key}")
            refs[key] = ref

        for name, ref in index.refs.items():
            attn = re.fullmatch(r"(transformer\.blocks\.\d+\.norm_attn_norm\.attn)\.Wqkv\.weight", name)
            expert = re.fullmatch(r"(transformer\.blocks\.\d+\.ffn\.experts\.mlp)\.(w1|v1|w2)", name)
            if attn:
                pieces = [
                    (f"{attn[1]}.{projection}.weight", rows)
                    for projection, rows in (("q_proj", width), ("k_proj", kv), ("v_proj", kv))
                ]
            elif expert:
                pieces = [(f"{expert[1]}.{i}.{expert[2]}.weight", inner) for i in range(count)]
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
                insert(key, _TransposedExpert(key, view) if expert and expert[2] == "w2" else view)
                begin = end
        return CheckpointIndexView(refs)
