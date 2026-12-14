# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ModernBERT causal decoder with layer-specific windows and rotary frequencies."""

from torch import nn

from .activations import ACT2FN
from .llama import (
    _Attention,
    _positive_int,
    _rope_config,
    _rotary,
    _StandaloneDecoder,
    packed_group_size,
    packed_linear,
)


def _norm(config):
    return nn.LayerNorm(config["hidden_size"], eps=config.get("norm_eps", 1e-5), bias=config.get("norm_bias", False))


class _ModernAttention(_Attention):
    output_projection_name = "out"

    def __init__(self, config, index, heads, head_dim, group):
        super().__init__(config, index, heads, heads, head_dim, group)


class _MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        bias = config.get("mlp_bias", False)
        self.fused_gate_up = packed_linear(config, width, 2 * inner, group, bias)
        self.down = packed_linear(config, inner, width, group, bias)
        self.act = ACT2FN[config.get("hidden_activation", "gelu")]

    def forward(self, x):
        gate, value = self.fused_gate_up(x).chunk(2, dim=-1)
        return self.down(self.act(gate) * value)


class _Layer(nn.Module):
    def __init__(self, config, index, heads, head_dim, group, kind):
        super().__init__()
        self.kind = kind
        self.attn_norm = _norm(config) if index else nn.Identity()
        self.self_attn = _ModernAttention(config, index, heads, head_dim, group)
        self.mlp_norm = _norm(config)
        self.mlp = _MLP(config, group)

    def forward(self, x, rotations, mask, cache):
        x = x + self.self_attn(self.attn_norm(x), rotations[self.kind], mask, cache)
        return x + self.mlp(self.mlp_norm(x))


class _Backbone(nn.Module):
    @property
    def token_embedding(self):
        return self.embeddings.token_embedding

    @property
    def norm(self):
        return self.final_norm


class StandaloneModernBertDecoder(_StandaloneDecoder):
    family = "modernbert-decoder"
    tied_embedding_key = "model.embeddings.token_embedding.weight"
    tied_head_key = "decoder.weight"

    @staticmethod
    def checkpoint_export_key(name):
        """Emit the published ``Wi``/``Wo`` leaves for ModernBERT checkpoints."""
        if ".token_embedding." in name:
            return name.replace(".token_embedding.", ".tok_embeddings.")
        if ".self_attn.out." in name:
            return name.replace(".self_attn.out.", ".self_attn.Wo.")
        if ".mlp.fused_gate_up." in name:
            return name.replace(".mlp.fused_gate_up.", ".mlp.Wi.")
        if ".mlp.down." in name:
            return name.replace(".mlp.down.", ".mlp.Wo.")
        return name

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config.copy()
        self.config.setdefault("tie_word_embeddings", True)
        width, vocab = config["hidden_size"], config["vocab"]
        heads = _positive_int(config["attention_heads"], "attention_heads")
        self.head_dim = width // heads
        if width % heads or self.head_dim % 2:
            raise ValueError("ModernBERT requires equal even-dimensional attention heads")
        count = _positive_int(config["layers_hidden"], "layers_hidden")
        kinds = config.get("layer_types")
        if kinds is None:
            stride = _positive_int(config.get("global_attn_every_n_layers", 3), "global_attn_every_n_layers")
            kinds = ["full_attention" if i % stride == 0 else "sliding_attention" for i in range(count)]
        if len(kinds) != count or set(kinds) - {"sliding_attention", "full_attention"}:
            raise ValueError("ModernBERT requires one full or sliding attention type per layer")
        window = _positive_int(config.get("local_attention", 128) // 2, "half local_attention")
        self.layer_windows = tuple(window if kind == "sliding_attention" else None for kind in kinds)
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]

        params = config.get("rope_parameters")
        if params is None:
            params = {
                "full_attention": {"rope_theta": config.get("global_rope_theta", 160000.0)},
                "sliding_attention": {"rope_theta": config.get("local_rope_theta", 10000.0)},
            }
        self.ropes = {kind: _rope_config(dict(config, rope_parameters=params[kind])) for kind in set(kinds)}
        group = packed_group_size(config)
        self.model = _Backbone()
        self.model.embeddings = nn.Module()
        self.model.embeddings.token_embedding = nn.Embedding(vocab, width)
        self.model.embeddings.norm = _norm(config)
        self.model.layers = nn.ModuleList(_Layer(config, i, heads, self.head_dim, group, k) for i, k in enumerate(kinds))
        self.model.final_norm = _norm(config)
        self.lm_head = nn.Module()
        self.lm_head.dense = nn.Linear(width, width, bias=config.get("classifier_bias", False))
        self.lm_head.norm = _norm(config)
        self.act = ACT2FN[config.get("classifier_activation", "gelu")]
        self.decoder = nn.Linear(width, vocab, bias=config.get("decoder_bias", True))
        self.tie_weights()
        self.eval()

    def tie_weights(self):
        if self.config.get("tie_word_embeddings", True):
            self.decoder.weight = self.model.token_embedding.weight

    def prepare_embeddings(self, hidden):
        return self.model.embeddings.norm(hidden)

    def rotary_embeddings(self, position_ids, dtype):
        return {kind: _rotary(position_ids, self.head_dim, rope, dtype) for kind, rope in self.ropes.items()}

    def project_logits(self, hidden):
        return self.decoder(self.lm_head.norm(self.act(self.lm_head.dense(hidden))))
