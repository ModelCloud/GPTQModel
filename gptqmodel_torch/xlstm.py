# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""xLSTM Large packed inference with full-precision exponential memory gates."""

from types import SimpleNamespace

from torch import nn

from .llama import _positive_float, _positive_int, packed_group_size, packed_linear
from .recurrent import RecurrentDecoder
from .xlstm_blocks import Norm, soft_cap, xLSTMBlock


class StandaloneXLSTM(RecurrentDecoder):
    family = "xlstm"
    states_per_layer = 3
    tied_embedding_key = "backbone.embeddings.weight"

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            ["xLSTMForCausalLM"],
        ):
            raise ValueError("Expected an xLSTMForCausalLM checkpoint")
        self.config = config.copy()
        width = config.get("embedding_dim")
        width = _positive_int(config.get("hidden_size", 4096) if width is None else width, "embedding_dim")
        vocab = _positive_int(config.get("vocab_size", 50304), "vocab_size")
        blocks = config.get("num_blocks")
        count = _positive_int(config.get("num_hidden_layers", 32) if blocks is None else blocks, "num_blocks")
        heads = _positive_int(config.get("num_heads", 8), "num_heads")
        attrs = {
            key: config.get(key, default)
            for key, default in {
                "use_bias": False,
                "norm_reduction_force_float32": True,
                "tie_word_embeddings": False,
                "add_out_norm": True,
            }.items()
        }
        if any(type(value) is not bool for value in attrs.values()):
            raise ValueError("xLSTM bias, norm and weight-tying flags must be boolean")
        for key, default in {
            "norm_eps": 1e-6,
            "qk_dim_factor": 0.5,
            "v_dim_factor": 1.0,
            "eps": 1e-6,
            "ffn_proj_factor": 2.667,
        }.items():
            attrs[key] = _positive_float(config.get(key, default), key)
        for key, default in {"gate_soft_cap": 15.0, "output_logit_soft_cap": 30.0}.items():
            value = config.get(key, default)
            attrs[key] = 0.0 if value is None or value == 0 else _positive_float(value, key)
        multiple = _positive_int(config.get("ffn_round_up_to_multiple_of", 64), "ffn_round_up_to_multiple_of")
        mode = config.get("weight_mode", "single")
        dims = [int(width * attrs[factor]) for factor in ("qk_dim_factor", "v_dim_factor")]
        if mode not in {"single", "fused"} or any(dim < heads or dim % heads for dim in dims):
            raise ValueError("xLSTM requires a single/fused projection layout with integral per-head widths")
        sizes = SimpleNamespace(
            **attrs, embedding_dim=width, num_heads=heads, ffn_round_up_to_multiple_of=multiple, weight_mode=mode
        )
        group = packed_group_size(config)

        def linear(in_features, out_features, bias=False):
            return packed_linear(config, in_features, out_features, group, bias)

        self.backbone = nn.Module()
        self.backbone.embeddings = nn.Embedding(vocab, width)
        self.backbone.blocks = nn.ModuleList(xLSTMBlock(sizes, linear) for _ in range(count))
        self.backbone.out_norm = Norm(width, sizes) if sizes.add_out_norm else nn.Identity()
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.cap = sizes.output_logit_soft_cap
        if sizes.tie_word_embeddings:
            self.lm_head.weight = self.backbone.embeddings.weight
        self.eval()

    def get_input_embeddings(self):
        return self.backbone.embeddings

    def get_blocks(self):
        return self.backbone.blocks

    def project_logits(self, hidden):
        return soft_cap(self.lm_head(self.backbone.out_norm(hidden)).float(), self.cap)
