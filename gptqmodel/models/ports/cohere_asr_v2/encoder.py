# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Speech encoder for Cohere Transcribe 2 and Nano."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..native.parakeet.modeling_parakeet import ParakeetEncoderConvolutionModule, ParakeetEncoderSubsamplingConv2D
from ..rotary import RotaryEmbedding


def encoder_key(key):
    for source, target in (
        ("pre_encode.conv.", "subsampler.layers."), ("pre_encode.out.", "subsampler.linear."),
        ("conv.batch_norm.", "conv.norm."), ("linear_q.", "q."), ("linear_k.", "k."),
        ("linear_v.", "v."), ("linear_out.", "out."), ("gate_proj.", "gate."),
        ("up_proj.", "up."), ("down_proj.", "down."), ("final_norm.", "final_layernorm."),
    ):
        key = key.replace(source, target)
    return key


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.up = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=cfg.mlp_bias)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SpeechAttn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.hidden_size
        self.attn_heads = cfg.num_attention_heads
        self.q = nn.Linear(width, width, bias=cfg.attention_bias)
        self.k = nn.Linear(width, width, bias=cfg.attention_bias)
        self.v = nn.Linear(width, width, bias=cfg.attention_bias)
        self.out = nn.Linear(width, width, bias=cfg.attention_output_bias)
        self.q_norm = nn.RMSNorm(width // self.attn_heads, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(width // self.attn_heads, eps=cfg.rms_norm_eps)

    def forward(self, x, mask, tables):
        batch, length, width = x.shape
        dim = width // self.attn_heads

        def split(t):
            return t.view(batch, length, self.attn_heads, dim).transpose(1, 2)

        q = self.q_norm(split(self.q(x)))
        k = self.k_norm(split(self.k(x)))
        q, k = apply_rotary_pos_emb(q, k, *tables)
        y = F.scaled_dot_product_attention(q, k, split(self.v(x)), attn_mask=mask.transpose(-2, -1))
        return self.out(y.transpose(1, 2).reshape_as(x))


class EncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.scale = cfg.feed_forward_residual_scale
        self.feed_forward1 = FeedForward(cfg)
        self.feed_forward2 = FeedForward(cfg)
        self.self_attn = SpeechAttn(cfg)
        self.conv = ParakeetEncoderConvolutionModule(cfg)
        self.norm_feed_forward1 = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_feed_forward2 = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_self_att = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_conv = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, x, mask, tables):
        x = x + self.scale * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), mask, tables)
        x = x + self.conv(self.norm_conv(x), mask)
        return x + self.scale * self.feed_forward2(self.norm_feed_forward2(x))


class CohereAsrV2Encoder(nn.Module):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask",))

    def __init__(self, encoder_config):
        super().__init__()
        cfg = SimpleNamespace(**encoder_config)
        if (cfg.subsampling_conv_stride != 2 or cfg.subsampling_factor != 8 or cfg.subsampling_act != "silu"
                or cfg.hidden_act != "silu" or not cfg.qk_norm or cfg.rope_parameters["rope_type"] != "default"):
            raise ValueError("Unsupported Cohere ASR v2 encoder configuration")
        cfg.mel_bins = cfg.num_mel_bins
        cfg.head_dim = cfg.hidden_size // cfg.num_attention_heads
        cfg.max_position_embeddings = encoder_config.get("max_position_embeddings", 4096)
        self.rotary_emb = RotaryEmbedding(cfg)
        self.factor = cfg.subsampling_factor
        self.subsampler = ParakeetEncoderSubsamplingConv2D(cfg)
        for index, layer in enumerate(self.subsampler.layers):
            if isinstance(layer, nn.ReLU):
                self.subsampler.layers[index] = nn.SiLU()
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.final_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, input_features, attention_mask=None, *, output_hidden_states=False):
        if attention_mask is None:
            attention_mask = torch.ones(input_features.shape[:2], dtype=torch.bool, device=input_features.device)
        valid = attention_mask.bool()
        if valid.shape != input_features.shape[:2] or not valid.any(dim=1).all():
            raise ValueError("Expected at least one valid frame per clip")
        x = self.subsampler(input_features.masked_fill(~valid.unsqueeze(-1), 0), valid)
        valid = valid[:, ::self.factor]
        mask = valid[:, None, :, None]
        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        tables = self.rotary_emb(x, positions)
        hidden_states = []
        for layer in self.layers:
            if output_hidden_states:
                hidden_states.append(x)
            x = layer(x, mask, tables)
        x = self.final_layernorm(x)
        if output_hidden_states:
            return x, valid, (*hidden_states, x)
        return x, valid

    @classmethod
    def load(cls, src, *, device="cpu", dtype=torch.float32):
        """Read only speech encoder tensors from a local Transcribe 2 release."""
        from gptqmodel.weight_loader import safe_open

        root = Path(src)
        config = json.loads((root / "config.json").read_text())
        with torch.device("meta"):
            model = cls(config["encoder_config"])
        index = root / "model.safetensors.index.json"
        shards = {}
        if index.exists():
            for key, name in json.loads(index.read_text())["weight_map"].items():
                if key.startswith("encoder."):
                    if Path(name).name != name:
                        raise ValueError("Expected checkpoint shards in the model directory")
                    shards.setdefault(name, []).append(key)
        else:
            shards["model.safetensors"] = None
        state = {}
        for name, keys in shards.items():
            with safe_open(str(root / name), device="cpu") as shard:
                for key in keys if keys is not None else shard.keys():
                    if not key.startswith("encoder."):
                        continue
                    dest = encoder_key(key.removeprefix("encoder."))
                    if dest in state:
                        raise ValueError(f"Multiple weights map to {dest}")
                    value = shard.get_tensor(key)
                    state[dest] = value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
        model.load_state_dict(state, strict=True, assign=True)
        model.rotary_emb.to_empty(device=device)
        model.rotary_emb.reset_frequencies()
        return model.eval()
