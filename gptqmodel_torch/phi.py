# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Phi-1/2 and Persimmon causal language models with partial rotary embeddings."""

from functools import partial

from torch import nn

from .activations import ACT2FN
from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .gpt_neox import _Attention as _NeoXAttention
from .gpt_neox import _Layer as _NeoXLayer
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear
from .llama_layers import TwoProjectionMLP


class _QKLayerNorm:
    def init_qk_layernorm(self, config, head_dim):
        if config.get("qk_layernorm", False):
            self.q_layernorm = nn.LayerNorm(head_dim, eps=config["layer_norm_eps"])
            self.k_layernorm = nn.LayerNorm(head_dim, eps=config["layer_norm_eps"])

    def apply_qk_layernorm(self, q, k):
        if hasattr(self, "q_layernorm"):
            return self.q_layernorm(q), self.k_layernorm(k)
        return q, k


class _PhiAttention(_QKLayerNorm, _PartialRotaryAttention):
    output_projection_name = "dense"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.init_qk_layernorm(config, head_dim)

    def position_qk(self, q, k, rotations):
        q, k = self.apply_qk_layernorm(q, k)
        return super().position_qk(q, k, rotations)


class _PhiMLP(TwoProjectionMLP):
    up_name = "fc1"
    down_name = "fc2"


class _PhiLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        self.input_layernorm = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        self.self_attn = _PhiAttention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _PhiMLP(width, inner, bias=True, linear=partial(packed_linear, config, group_size=group))
        self.mlp.act_fn = ACT2FN[config["hidden_act"]]

    def forward(self, hidden, rotations, mask, cache):
        normalized = self.input_layernorm(hidden)
        attention = self.self_attn(normalized, rotations, mask, cache)
        return attention + self.mlp(normalized) + hidden


class _PhiModel(nn.Module):
    @property
    def norm(self):
        return self.final_layernorm


class StandalonePhi(_StandaloneDecoder):
    """Phi uses split QKV projections and parallel attention/MLP branches."""

    family = "phi"
    architecture = "PhiForCausalLM"
    layer_class = _PhiLayer
    head_bias = True
    defaults = {
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_hidden_layers": 24,
        "num_attention_heads": 32,
        "vocab_size": 51200,
        "hidden_act": "gelu_new",
    }

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            [self.architecture],
        ):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
        config = {"layer_norm_eps": 1e-5, **self.defaults, **config, "attention_bias": True}
        if config.get("is_encoder_decoder") or config.get("add_cross_attention"):
            raise ValueError(f"{self.family} requires a decoder-only checkpoint")
        for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size"):
            _positive_int(config[name], name)
        for name in ("qk_layernorm", "tie_word_embeddings"):
            if name in config and type(config[name]) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if config["hidden_act"] not in ACT2FN:
            raise ValueError(f"Unsupported {self.family} activation {config['hidden_act']!r}")
        width, heads = config["hidden_size"], config["num_attention_heads"]
        kv_heads = config.get("num_key_value_heads")
        kv_heads = heads if kv_heads is None else _positive_int(kv_heads, "num_key_value_heads")
        if heads % kv_heads or ("head_dim" not in config and width % heads):
            raise ValueError(f"Invalid {self.family} attention head dimensions")
        head_dim = _positive_int(config.get("head_dim", width // heads), "head_dim")
        rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError(f"Standalone {self.family} supports default rotary embeddings")
        self.head_dim = _partial_rotary_width(config, head_dim, 0.5)
        theta = _positive_float(rope.get("rope_theta", config.get("rope_theta", 10000)), "rope_theta")
        self.rope = {"type": "default", "theta": theta}
        self.config = config
        self.layer_windows = (None,) * config["num_hidden_layers"]
        self.window = None
        self.mixed_windows = False
        group = packed_group_size(config)
        eps = _positive_float(config["layer_norm_eps"], "layer_norm_eps")
        self.model = _PhiModel()
        self.model.embed_tokens = nn.Embedding(config["vocab_size"], width)
        self.model.layers = nn.ModuleList(
            self.layer_class(config, i, heads, kv_heads, head_dim, group) for i in range(len(self.layer_windows))
        )
        self.model.final_layernorm = nn.LayerNorm(width, eps=eps)
        self.lm_head = nn.Linear(width, config["vocab_size"], bias=self.head_bias)
        self.tie_weights()
        self.eval()


class _PersimmonAttention(_QKLayerNorm, _NeoXAttention):
    normalize_qk = _QKLayerNorm.apply_qk_layernorm

    def __init__(self, config, index, group):
        super().__init__(config, index, group)
        self.init_qk_layernorm(config, self.head_width)


class _PersimmonLayer(_NeoXLayer):
    attention_name = "self_attn"
    attention_class = _PersimmonAttention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        if heads != kv_heads or head_dim * heads != config["hidden_size"]:
            raise ValueError("Persimmon requires equal Q/K/V head counts and hidden_size = heads * head_dim")
        super().__init__(config, index, group)
        self.parallel = False


class StandalonePersimmon(StandalonePhi):
    """Persimmon combines the Phi backbone layout with serial fused-QKV NeoX blocks."""

    family = "persimmon"
    architecture = "PersimmonForCausalLM"
    layer_class = _PersimmonLayer
    head_bias = False
    defaults = {
        "hidden_size": 4096,
        "intermediate_size": 16384,
        "num_hidden_layers": 36,
        "num_attention_heads": 64,
        "vocab_size": 262144,
        "hidden_act": "relu2",
        "qk_layernorm": True,
    }
