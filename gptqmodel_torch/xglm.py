# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""XGLM and BioGPT pre-norm decoders with absolute position embeddings."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .bart import _SourceDecoder, _SourceLayer
from .llama import _positive_int, packed_group_size


class _PreNormDecoder(_SourceDecoder):
    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or (
            config.get("architectures") and config["architectures"] != [self.architecture]
        ):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        if config.get("is_encoder_decoder"):
            raise ValueError(f"{self.family} requires a decoder-only checkpoint")
        cfg = self.settings(config)
        for name in (
            "vocab_size",
            "hidden_size",
            "num_attention_heads",
            "num_hidden_layers",
            "ffn_dim",
            "max_position_embeddings",
        ):
            _positive_int(cfg[name], name)
        for name in ("tie_word_embeddings", "scale_embedding", "add_cross_attention"):
            if type(cfg[name]) is not bool:
                raise ValueError(f"{name} must be boolean")
        width = cfg["hidden_size"]
        if width % cfg["num_attention_heads"]:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if cfg["activation_function"] not in ACT2FN:
            raise ValueError(f"Unsupported {self.family} activation")
        cfg.update(enable_bias=True, do_layer_norm_before=True, layer_norm_elementwise_affine=True)
        group = packed_group_size(cfg)
        self.config = cfg
        self.supports_source = cfg["add_cross_attention"]
        self.tied_weights = cfg["tie_word_embeddings"]
        self.embedding_scale = math.sqrt(width) if cfg["scale_embedding"] else 1.0
        decoder = nn.Module()
        setattr(self, self.backbone_name, decoder)
        decoder.embed_tokens = nn.Embedding(cfg["vocab_size"], width)
        self.init_positions(decoder, cfg)
        decoder.layers = nn.ModuleList(
            _SourceLayer(cfg, i, group, ACT2FN[cfg["activation_function"]]) for i in range(cfg["num_hidden_layers"])
        )
        decoder.layer_norm = nn.LayerNorm(width)
        setattr(self, self.head_name, nn.Linear(width, cfg["vocab_size"], bias=False))
        self.layer_windows = (None,) * len(decoder.layers)
        self.mixed_windows = False
        self.window = None
        self.tie_weights()
        self.eval()

    @property
    def decoder(self):
        return getattr(self, self.backbone_name)

    def project_logits(self, hidden):
        return self.get_output_embeddings()(self.decoder.layer_norm(hidden))


class StandaloneXGLM(_PreNormDecoder):
    family = "xglm"
    architecture = "XGLMForCausalLM"
    backbone_name = "model"
    tied_embedding_key = "model.embed_tokens.weight"

    def settings(self, config):
        cfg = {
            "vocab_size": 256008,
            "d_model": 1024,
            "ffn_dim": 4096,
            "num_layers": 24,
            "attention_heads": 16,
            "max_position_embeddings": 2048,
            "scale_embedding": True,
            "tie_word_embeddings": True,
            "add_cross_attention": False,
            "activation_function": "gelu",
            "pad_token_id": 1,
            **config,
        }
        cfg.update(
            hidden_size=cfg["d_model"], num_attention_heads=cfg["attention_heads"], num_hidden_layers=cfg["num_layers"]
        )
        return cfg

    def init_positions(self, decoder, config):
        if config["d_model"] // 2 < 2:
            raise ValueError("XGLM sinusoidal embeddings require at least four channels")

    def position_embeddings(self, hidden, position_ids):
        half = hidden.size(-1) // 2
        frequency = (
            torch.arange(half, device=hidden.device, dtype=torch.float32) * (-math.log(10000) / (half - 1))
        ).exp()
        positions = position_ids + 2
        phases = positions[..., None] * frequency
        wave = torch.cat((phases.sin(), phases.cos()), -1)
        if self.config["pad_token_id"] is not None:
            wave = wave.masked_fill((positions == self.config["pad_token_id"])[..., None], 0)
        return hidden + F.pad(wave, (0, hidden.size(-1) % 2)).to(hidden.dtype)


class StandaloneBioGPT(_PreNormDecoder):
    family = "biogpt"
    architecture = "BioGptForCausalLM"
    backbone_name = "biogpt"
    head_name = "output_projection"
    tied_embedding_key = "biogpt.embed_tokens.weight"
    tied_head_key = "output_projection.weight"

    def settings(self, config):
        cfg = {
            "vocab_size": 42384,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "max_position_embeddings": 1024,
            "scale_embedding": True,
            "tie_word_embeddings": True,
            "add_cross_attention": False,
            "hidden_act": "gelu",
            **config,
        }
        if cfg["add_cross_attention"]:
            raise ValueError("BioGPT does not have encoder attention")
        if cfg["hidden_act"] in {"prelu", "xielu"}:
            raise ValueError("Standalone BioGPT requires a parameter-free activation")
        cfg.update(ffn_dim=cfg["intermediate_size"], activation_function=cfg["hidden_act"])
        return cfg

    def init_positions(self, decoder, config):
        decoder.embed_positions = nn.Embedding(config["max_position_embeddings"] + 2, config["hidden_size"])

    def position_embeddings(self, hidden, position_ids):
        return hidden + self.biogpt.embed_positions(position_ids + 2)
