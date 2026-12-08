# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Llama 4 text inference with chunk-local RoPE and input-weighted sparse experts."""

import math
import re
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import torch
from torch import nn

from .attention import eager_gqa
from .checkpoint import CheckpointIndexView, TransposedCheckpointWeight
from .llama import _AppendCache, _Attention, _positive_int, _RMSNorm, _StandaloneDecoder, packed_linear
from .llama4_layers import Llama4Router, Llama4TextMLP, _rotate
from .llama4_vision import (
    Llama4MultiModalProjector,
    Llama4UnfoldConvolution,
    Llama4VisionEncoderLayer,
    Llama4VisionPixelShuffleMLP,
    Llama4VisionRotaryEmbedding,
)
from .llava import _ImageTokenDecoder
from .nn import rms_norm


class _SparseMLP(nn.Module):
    def __init__(self, config, linear):
        super().__init__()
        self.router = Llama4Router(config)
        self.experts = nn.ModuleList(
            Llama4TextMLP(config, config.intermediate_size, linear=linear) for _ in range(config.num_local_experts)
        )
        self.shared_expert = Llama4TextMLP(config, config.intermediate_size, linear=linear)

    def forward(self, x):
        tokens = x.flatten(0, 1)
        weights, _ = self.router(tokens)
        routed = torch.zeros_like(tokens)
        for i, expert in enumerate(self.experts):
            rows = weights[:, i].nonzero().flatten()
            if rows.numel():
                # Llama 4 scales the expert input, before its nonlinear gate.
                routed.index_add_(0, rows, expert(tokens[rows] * weights[rows, i, None]))
        return (self.shared_expert(tokens) + routed).reshape_as(x)


class _Llama4Attention(_Attention):
    def __init__(self, config, index, heads, kv, dim, group):
        super().__init__(config, index, heads, kv, dim, group)
        self.use_rope = config["no_rope_layers"][index]
        self.eps = config["rms_norm_eps"] if self.use_rope and config["use_qk_norm"] else None
        self.temperature = config["attn_temperature_tuning"] and not self.use_rope
        self.floor_scale = config["floor_scale"]
        self.attn_scale = config["attn_scale"]

    def position_qk(self, q, k, params):
        rotation, gain = params
        if self.use_rope:
            q, k = _rotate(q, rotation), _rotate(k, rotation)
            if self.eps is not None:
                q, k = rms_norm(q, self.eps), rms_norm(k, self.eps)
        elif self.temperature:
            q = q * gain
        return q, k

    def forward(self, x, rotations, mask, cache):
        gain = None
        if self.temperature:
            offset = 0
            if getattr(cache, "is_paged_dispatch_cache", False):
                offset = torch.tensor([r.position for r in cache.requests], device=x.device)[:, None]
            elif cache is not None:
                offset = cache.get_seq_length()
                if isinstance(cache, _AppendCache) and self.index:
                    offset -= x.size(1)
            positions = torch.arange(1, x.size(1) + 1, device=x.device)[None, :] + offset
            gain = (1 + self.attn_scale * torch.log1p(positions // self.floor_scale))[:, None, :, None].to(x.dtype)
        return super().forward(x, (rotations, gain), mask, cache)

    def attend(self, q, k, v, mask):
        # Match the native port's eager attention exactly. SDPA rounds the
        # context differently, and a ~1e-4 difference is enough to flip a
        # near-tied MoE router expert, which then changes the token logits.
        context, _ = eager_gqa(
            q,
            k,
            v,
            mask,
            self.scale if self.scale is not None else self.head_dim**-0.5,
            self.repeats,
            0.0,
            self.training,
            causal=mask is None and q.size(2) > 1,
        )
        return context.transpose(1, 2)


class _Llama4Layer(nn.Module):
    def __init__(self, config, index, heads, kv, dim, group):
        super().__init__()
        cfg = SimpleNamespace(**config)
        self.input_layernorm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = _Llama4Attention(config, index, heads, kv, dim, group)
        linear = partial(packed_linear, config, group_size=group)
        self.feed_forward = _SparseMLP(cfg, linear) if index in cfg.moe_layers else Llama4TextMLP(cfg, linear=linear)

    def forward(self, x, rotations, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        return x + self.feed_forward(self.post_attention_layernorm(x))


def expert_index(index, config, prefix=""):
    refs = {}
    for name, ref in index.refs.items():
        match = re.fullmatch(
            re.escape(prefix) + r"(model\.layers\.\d+\.feed_forward\.experts)\.(gate_up_proj|down_proj)", name
        )
        if not match:
            if name in refs:
                raise ValueError(f"Conflicting Llama 4 expert tensor {name}")
            refs[name] = ref
            continue
        width, inner, count = config["hidden_size"], config["intermediate_size"], config["num_local_experts"]
        is_gate = match[2] == "gate_up_proj"
        inputs, outputs = (width, 2 * inner) if is_gate else (inner, width)
        if ref.shape != (count, inputs, outputs) or ref.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError(f"Invalid Llama 4 fused expert bank {name}: {ref.shape}, {ref.dtype}")
        span = inputs * outputs * ref.dtype.itemsize
        for i in range(count):
            begin = ref.wire.begin + i * span
            source = replace(ref, wire=ref.wire._replace(shape=(inputs, outputs), begin=begin, end=begin + span))
            for part, projection in enumerate(("gate_proj", "up_proj") if is_gate else ("down_proj",)):
                key = f"{prefix}{match[1]}.{i}.{projection}.weight"
                if key in refs:
                    raise ValueError(f"Conflicting Llama 4 expert tensor {key}")
                cols = inner if is_gate else width
                refs[key] = TransposedCheckpointWeight(key, source, part * cols, cols)
    return CheckpointIndexView(refs) if refs.keys() != index.refs.keys() else index


class StandaloneLlama4Text(_StandaloneDecoder):
    family = "llama4_text"
    layer_class = _Llama4Layer
    chunked_attention = True

    def __init__(self, config):
        cfg = {
            "hidden_size": 5120,
            "intermediate_size": 8192,
            "intermediate_size_mlp": 16384,
            "num_hidden_layers": 48,
            "vocab_size": 202048,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
            "use_qk_norm": True,
            "num_local_experts": 16,
            "num_experts_per_tok": 1,
            "rope_theta": 500000.0,
            "attn_temperature_tuning": True,
            "floor_scale": 8192,
            "attn_scale": 0.1,
            "attention_chunk_size": 8192,
            **config,
        }
        count = _positive_int(cfg["num_hidden_layers"], "num_hidden_layers")
        _positive_int(cfg["floor_scale"], "floor_scale")
        _positive_int(cfg["intermediate_size_mlp"], "intermediate_size_mlp")
        if _positive_int(cfg["num_experts_per_tok"], "num_experts_per_tok") > _positive_int(
            cfg["num_local_experts"], "num_local_experts"
        ):
            raise ValueError("Invalid Llama 4 expert selection count")
        if not math.isfinite(cfg["attn_scale"]):
            raise ValueError("attn_scale must be finite")
        if cfg.get("moe_layers") is None:
            step = _positive_int(cfg.get("interleave_moe_layer_step", 1), "interleave_moe_layer_step")
            cfg["moe_layers"] = list(range(step - 1, count, step))
        if any(type(i) is not int or not 0 <= i < count for i in cfg["moe_layers"]):
            raise ValueError("moe_layers must contain decoder layer indexes")
        if not cfg.get("no_rope_layers"):
            interval = _positive_int(cfg.get("no_rope_layer_interval", 4), "no_rope_layer_interval")
            cfg["no_rope_layers"] = [int((i + 1) % interval != 0) for i in range(count)]
        if len(cfg["no_rope_layers"]) != count or any(v not in (0, 1) for v in cfg["no_rope_layers"]):
            raise ValueError("no_rope_layers must have one 0/1 flag per layer")
        chunk = cfg["attention_chunk_size"]
        schedule = cfg.pop("layer_types", None) or [
            "chunked_attention" if chunk and flag else "full_attention" for flag in cfg["no_rope_layers"]
        ]
        if len(schedule) != count or any(kind not in ("full_attention", "chunked_attention") for kind in schedule):
            raise ValueError("Unsupported Llama 4 attention schedule")
        if "chunked_attention" in schedule:
            _positive_int(chunk, "attention_chunk_size")
        super().__init__(cfg)
        self.config["layer_types"] = schedule
        self.layer_windows = tuple(chunk if kind == "chunked_attention" else None for kind in schedule)
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]

    def rotary_embeddings(self, position_ids, dtype):
        cos, sin = super().rotary_embeddings(position_ids, torch.float32)
        return torch.complex(cos[..., : self.head_dim // 2], sin[..., : self.head_dim // 2])

    def normalize_checkpoint_index(self, index):
        return expert_index(index, self.config)


class _VisionTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.patch_embedding = Llama4UnfoldConvolution(cfg)
        self.class_embedding = nn.Parameter(torch.empty(cfg.hidden_size))
        patches = (cfg.image_size // cfg.patch_size) ** 2 + 1
        self.positional_embedding_vlm = nn.Parameter(torch.empty(patches, cfg.hidden_size))
        self.layernorm_pre = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.layernorm_post = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(Llama4VisionEncoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.vision_adapter = Llama4VisionPixelShuffleMLP(cfg)

    def forward(self, pixels):
        cfg = self.config
        if pixels.ndim < 4 or tuple(pixels.shape[-3:]) != (cfg.num_channels, cfg.image_size, cfg.image_size):
            raise ValueError("Expected one or more Llama 4 tiles matching the configured channels and image size")
        patches = self.patch_embedding(pixels.reshape(-1, *pixels.shape[-3:]).to(self.class_embedding))
        cls = self.class_embedding.expand(patches.size(0), 1, -1)
        hidden = self.layernorm_pre(torch.cat((patches, cls), dim=1) + self.positional_embedding_vlm)
        # This grid is not a checkpoint tensor. Materialize it on the actual input device after meta construction.
        with torch.device(pixels.device):
            freqs = Llama4VisionRotaryEmbedding._compute_freqs_ci(cfg)
        for layer in self.model.layers:
            hidden = layer(hidden, freqs)[0]
        return self.vision_adapter(self.layernorm_post(hidden)[:, :-1])


class StandaloneLlama4(_ImageTokenDecoder):
    tied_embedding_key = "language_model.model.embed_tokens.weight"
    tied_head_key = "language_model.lm_head.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != "llama4" or config.get("architectures") not in (
            None,
            [],
            ["Llama4ForConditionalGeneration"],
        ):
            raise ValueError("Expected a Llama 4 conditional generation checkpoint")
        self.config = config.copy()
        text = {
            **config.get("text_config", {}),
            "model_type": "llama4_text",
            "quantization_config": config["quantization_config"],
        }
        self.language_model = StandaloneLlama4Text(text)
        self.tied_weights = self.language_model.config.get("tie_word_embeddings", False)
        self.image_token_id = config.get("image_token_index", 200092)
        vision = {
            "hidden_size": 768,
            "num_hidden_layers": 34,
            "num_attention_heads": 16,
            "num_channels": 3,
            "intermediate_size": 5632,
            "vision_output_dim": 7680,
            "image_size": 448,
            "patch_size": 14,
            "norm_eps": 1e-5,
            "pixel_shuffle_ratio": 0.5,
            "projector_input_dim": 4096,
            "projector_output_dim": 4096,
            "multi_modal_projector_bias": False,
            "projector_dropout": 0.0,
            "attention_dropout": 0.0,
            **config.get("vision_config", {}),
        }
        vision["rope_parameters"] = vision.get("rope_parameters") or {"rope_theta": vision.get("rope_theta", 10000)}
        if vision["vision_output_dim"] != vision["projector_output_dim"]:
            raise ValueError("Llama 4 vision_output_dim must equal the vision adapter output width")
        cfg = SimpleNamespace(**vision)
        if cfg.image_size % cfg.patch_size or cfg.hidden_size % (4 * cfg.num_attention_heads):
            raise ValueError("Invalid Llama 4 patch grid or axial rotary head size")
        group = round(1 / cfg.pixel_shuffle_ratio)
        if (
            group < 1
            or not math.isclose(cfg.pixel_shuffle_ratio, 1 / group)
            or (cfg.image_size // cfg.patch_size) % group
        ):
            raise ValueError("Llama 4 pixel shuffle must evenly divide the patch grid")
        self.vision_model = _VisionTower(cfg)
        self.multi_modal_projector = Llama4MultiModalProjector(
            SimpleNamespace(vision_config=cfg, text_config=SimpleNamespace(**self.language_model.config))
        )
        self._text_forward = self.language_model.forward
        self._text_dispatch = self.language_model.continuous_dispatch
        self.eval()

    def get_input_embeddings(self):
        return self.language_model.model.embed_tokens

    def get_image_features(self, pixel_values):
        return self.multi_modal_projector(self.vision_model(pixel_values))

    def normalize_checkpoint_index(self, index):
        return expert_index(index, self.language_model.config, "language_model.")
