# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original Qwen causal LM with fused QKV and prompt-dependent NTK scaling."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .llama import (
    _AppendCache,
    _positive_float,
    _positive_int,
    _RMSNorm,
    _StandaloneDecoder,
    packed_group_size,
    packed_linear,
)
from .nn import apply_rotary
from .outputs import DecoderOutput


class _Attention(nn.Module):
    def __init__(self, config, group, index):
        super().__init__()
        width = config["hidden_size"]
        self.index = index
        self.head_dim = config["kv_channels"]
        self.fused_qkv = packed_linear(config, width, 3 * width, group, True)
        self.out = packed_linear(config, width, width, group, not config.get("no_bias", True))

    def forward(self, x, tables, gain, mask, cache):
        q, k, v = [
            part.reshape(*x.shape[:2], -1, self.head_dim).transpose(1, 2) for part in self.fused_qkv(x).chunk(3, -1)
        ]
        if tables is not None:
            cos, sin = tables
            dim = cos.size(-1)

            def rotate(t):
                return torch.cat((apply_rotary(t[..., :dim].float(), cos, sin).to(t.dtype), t[..., dim:]), -1)

            q, k = rotate(q), rotate(k)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        if gain is not None:
            q = q * gain.to(q.dtype)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
        result = scores.softmax(-1, dtype=torch.float32).to(v.dtype) @ v
        return self.out(result.transpose(1, 2).reshape_as(x))


class _MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"] // 2
        bias = not config.get("no_bias", True)
        self.gate = packed_linear(config, width, inner, group, bias)
        self.up = packed_linear(config, width, inner, group, bias)
        self.down = packed_linear(config, inner, width, group, bias)

    def forward(self, x):
        return self.down(self.gate(x) * F.silu(self.up(x)))


class _Block(nn.Module):
    def __init__(self, config, group, index):
        super().__init__()
        width, eps = config["hidden_size"], config.get("layer_norm_epsilon", 1e-6)
        self.input_layernorm = _RMSNorm(width, eps)
        self.self_attn = _Attention(config, group, index)
        self.post_attention_layernorm = _RMSNorm(width, eps)
        self.mlp = _MLP(config, group)

    def forward(self, x, tables, gain, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), tables, gain, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class StandaloneQwen(_StandaloneDecoder):
    family = "qwen"
    tied_embedding_key = "transformer.token_embedding.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        config = config.copy()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            ["QWenLMHeadModel"],
        ):
            raise ValueError("Expected an original QWenLMHeadModel checkpoint")
        if any(config.get(k) for k in ("visual", "audio", "use_cache_kernel", "use_cache_quantization")):
            raise ValueError("Expected original Qwen text with floating-point KV cache")
        width = _positive_int(config.get("hidden_size"), "hidden_size")
        heads = _positive_int(config.get("attention_heads"), "attention_heads")
        head_dim = _positive_int(config.setdefault("kv_channels", 128), "kv_channels")
        if heads * head_dim != width or config.get("key_value_heads", heads) != heads:
            raise ValueError("Qwen requires equal-width fused Q, K and V heads")
        if _positive_int(config.get("intermediate_size"), "intermediate_size") % 2:
            raise ValueError("Original Qwen uses half of intermediate_size for each MLP branch")
        pct = config.get("rotary_pct", 1.0)
        if not isinstance(pct, (int, float)) or not 0 <= pct <= 1:
            raise ValueError("rotary_pct must lie in [0, 1]")
        self.rotary_dim = int(head_dim * pct)
        if self.rotary_dim == 2 or self.rotary_dim % 2:
            raise ValueError("Qwen rotary dimension must be zero or even and greater than two")
        self.theta = _positive_float(config.get("rotary_emb_base", 10000), "rotary_emb_base")
        self.seq_length = _positive_int(config.get("seq_length", 2048), "seq_length")
        if self.seq_length < 2:
            raise ValueError("seq_length must exceed one")
        group = packed_group_size(config)
        layers = _positive_int(config.get("layers_hidden"), "layers_hidden")
        vocab = _positive_int(config.get("vocab"), "vocab")
        self.config = config
        self.transformer = nn.Module()
        self.transformer.token_embedding = nn.Embedding(vocab, width)
        self.transformer.h = nn.ModuleList(_Block(config, group, i) for i in range(layers))
        self.transformer.final_layernorm = _RMSNorm(width, config.get("layer_norm_epsilon", 1e-6))
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.layer_windows = (None,) * layers
        self.mixed_windows = False
        self.window = None
        self.tie_weights()
        self.eval()

    def tie_weights(self):
        if self.config.get("tie_word_embeddings", False):
            self.lm_head.weight = self.transformer.token_embedding.weight

    @property
    def device(self):
        return self.transformer.token_embedding.weight.device

    @property
    def dtype(self):
        return self.transformer.token_embedding.weight.dtype

    def embed(self, input_ids):
        return self.transformer.token_embedding(input_ids)

    def _alpha(self, cache, mask, batch, total, past, device):
        if not self.config.get("use_dynamic_ntk", True):
            return torch.ones(batch, device=device)
        if getattr(cache, "is_paged_dispatch_cache", False):
            lengths = torch.tensor([req.prompt_length for req in cache.requests], device=device)
        elif past:
            return cache.ntk_alpha
        elif mask is not None and mask.ndim == 2:
            lengths = mask.sum(-1)
        else:
            lengths = torch.full((batch,), total, device=device)
        alpha = (2 ** torch.ceil(torch.log2(lengths.float().clamp_min(1) / self.seq_length) + 1) - 1).clamp_min(1)
        if isinstance(cache, _AppendCache):
            cache.ntk_alpha = alpha
        return alpha

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        x = self.embed(input_ids) if input_ids is not None else inputs_embeds
        if x.ndim != 3 or not x.size(1) or x.size(2) != self.config["hidden_size"]:
            raise ValueError("Expected a nonempty batch of Qwen token embeddings")
        if use_cache and cache is None:
            cache = _AppendCache(self.layer_windows)
        past = cache.get_seq_length() if cache is not None else 0
        total = past + x.size(1)
        positions = torch.arange(past, total, device=x.device)
        allowed = torch.arange(total, device=x.device) <= positions[:, None]
        mask = allowed
        if attention_mask is not None:
            if attention_mask.ndim == 2 and attention_mask.shape == (x.size(0), total):
                mask = allowed & attention_mask[:, None, None, :].bool()
            elif attention_mask.ndim == 4 and attention_mask.shape[-2:] == (x.size(1), total):
                mask = (
                    allowed & attention_mask
                    if attention_mask.dtype == torch.bool
                    else attention_mask.to(x.dtype).masked_fill(~allowed, float("-inf"))
                )
            else:
                raise ValueError("Expected a Qwen padding or attention mask covering all visible tokens")
        tables = gain = None
        if self.rotary_dim:
            alpha = self._alpha(cache, attention_mask, x.size(0), total, past, x.device)
            dim = self.rotary_dim
            base = self.theta * alpha ** (dim / (dim - 2))
            exponent = torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim
            angles = positions.float()[None, :, None] / base[:, None, None] ** exponent
            angles = torch.cat((angles, angles), -1).unsqueeze(1)
            tables = angles.cos(), angles.sin()
        if total > self.seq_length and self.config.get("use_logn_attn", True):
            gain = ((positions.float() + 1).log() / math.log(self.seq_length)).clamp_min(1)[None, None, :, None]
        for block in self.transformer.h:
            x = block(x, tables, gain, mask, cache)
        return DecoderOutput(self.lm_head(self.transformer.final_layernorm(x)), cache)

    def continuous_dispatch(self, **kwargs):
        dispatcher = super().continuous_dispatch(**kwargs)
        # Physical positions are common to the group; the initial prompt
        # determines the rotary basis for every continuation in that request.
        dispatcher.model_masks = True
        dispatcher.full_prefill = self.config.get("use_dynamic_ntk", True)
        return dispatcher
