# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration boundary for the Jet-Nemotron hybrid decoder."""

from decimal import Decimal, InvalidOperation

from ..configuration import ModelingConfig


_LAYER_ALIASES = {
    "jet": "linear_attention",
    "attn": "full_attention",
    "swa": "sliding_attention",
    "linear_attention": "linear_attention",
    "full_attention": "full_attention",
    "sliding_attention": "sliding_attention",
}

_JET_DEFAULTS = {
    "mode": "chunk",
    "conv_size": 4,
    "dconv_generator_reduction": 8,
    "dconv_implementation": "triton",
    "norm_eps": "1e-5",
    "num_heads": 6,
    "head_dim": 256,
    "expand_v": 2.0,
}


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _decimal_epsilon(value):
    if isinstance(value, str):
        try:
            parsed = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError("jet norm_eps must be a decimal string") from exc
        if not parsed.is_finite() or parsed <= 0:
            raise ValueError("jet norm_eps must be a positive finite decimal")
        return float(parsed)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError("jet norm_eps must be positive")
    return float(value)


def _normalize_efficient_attention(efficient_attention_config, layer_types):
    if efficient_attention_config is None:
        efficient_attention_config = {}
    if not isinstance(efficient_attention_config, dict):
        raise ValueError("efficient_attention_config must be a mapping")
    used = {_LAYER_ALIASES[label] for label in layer_types}
    needs_jet = "linear_attention" in used
    needs_swa = "sliding_attention" in used
    if needs_jet and "jet" not in efficient_attention_config:
        raise ValueError("efficient_attention_config.jet is required for jet layers")
    if needs_swa and "swa" not in efficient_attention_config:
        raise ValueError("efficient_attention_config.swa is required for swa layers")

    jet = efficient_attention_config.get("jet")
    if jet is None:
        jet = {}
    if not isinstance(jet, dict):
        raise ValueError("efficient_attention_config.jet must be a mapping")
    values = {**_JET_DEFAULTS, **jet}
    mode = values["mode"]
    if not isinstance(mode, str) or mode not in ("chunk", "fused_recurrent"):
        raise ValueError("jet mode must be 'chunk' or 'fused_recurrent'")
    implementation = values["dconv_implementation"]
    if not isinstance(implementation, str) or implementation != "triton":
        raise ValueError("jet dconv_implementation must be 'triton'")
    conv_size = _positive_int(values["conv_size"], "jet conv_size")
    reduction = _positive_int(values["dconv_generator_reduction"], "jet dconv_generator_reduction")
    num_heads = _positive_int(values["num_heads"], "jet num_heads")
    head_dim = _positive_int(values["head_dim"], "jet head_dim")
    expand_v = values["expand_v"]
    if isinstance(expand_v, bool) or not isinstance(expand_v, (int, float)) or expand_v <= 0:
        raise ValueError("jet expand_v must be positive")
    product = head_dim * float(expand_v)
    value_head_dim = int(product)
    if value_head_dim < 1 or abs(product - value_head_dim) > 1e-5 * max(1.0, abs(product)):
        raise ValueError("jet head_dim * expand_v must be integral within relative tolerance 1e-5")
    norm_eps = _decimal_epsilon(values["norm_eps"])
    key_dim = num_heads * head_dim
    value_dim = num_heads * value_head_dim
    if value_dim // reduction < 1:
        raise ValueError("jet dconv generator bottleneck must be at least one")
    for key, expected in (
        ("key_dim", key_dim),
        ("k_dim", key_dim),
        ("value_dim", value_dim),
        ("v_dim", value_dim),
        ("total_value_dim", value_dim),
    ):
        if key in values and values[key] != expected:
            raise ValueError(f"jet {key} must equal {expected}")

    swa = efficient_attention_config.get("swa")
    if swa is None:
        swa = {}
    if not isinstance(swa, dict):
        raise ValueError("efficient_attention_config.swa must be a mapping")
    window_size = swa.get("window_size")
    if needs_swa:
        window_size = _positive_int(window_size, "swa window_size")
    elif window_size is not None:
        window_size = _positive_int(window_size, "swa window_size")

    return {
        "mode": mode,
        "conv_size": conv_size,
        "dconv_generator_reduction": reduction,
        "dconv_implementation": implementation,
        "norm_eps": norm_eps,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "expand_v": float(expand_v),
        "value_head_dim": value_head_dim,
        "key_dim": key_dim,
        "value_dim": value_dim,
        "window_size": window_size,
    }


class JetNemotronConfig(ModelingConfig):
    model_type = "jet_nemotron"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        vocab_size=151936,
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=None,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        use_cache=True,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
        rope_parameters=None,
        rope_scaling=None,
        layer_types=None,
        efficient_attention_config=None,
        max_window_layers=28,
        use_mrope=False,
        bos_token_id=151643,
        eos_token_id=151643,
        pad_token_id=151643,
        **kwargs,
    ):
        if hidden_act != "silu":
            raise ValueError("Jet-Nemotron requires hidden_act='silu'")
        if attention_dropout != 0.0:
            raise ValueError("Jet-Nemotron requires zero attention dropout")
        num_hidden_layers = _positive_int(num_hidden_layers, "num_hidden_layers")
        num_attention_heads = _positive_int(num_attention_heads, "num_attention_heads")
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        num_key_value_heads = _positive_int(num_key_value_heads, "num_key_value_heads")
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if head_dim is not None and head_dim != hidden_size // num_attention_heads:
            raise ValueError("head_dim must equal hidden_size // num_attention_heads")

        if layer_types is None:
            layer_types = ["attn"] * num_hidden_layers
        if not isinstance(layer_types, (list, tuple)) or len(layer_types) != num_hidden_layers:
            raise ValueError("layer_types must contain one entry per hidden layer")
        published = []
        normalized = []
        for label in layer_types:
            if not isinstance(label, str) or label not in _LAYER_ALIASES:
                raise ValueError(f"Unsupported layer type: {label!r}")
            published.append(label)
            normalized.append(_LAYER_ALIASES[label])
        self.published_layer_types = published
        self.layer_types = normalized
        self.layer_type_labels = published

        jet = _normalize_efficient_attention(efficient_attention_config, published)
        self.efficient_attention_config = efficient_attention_config
        self.jet_mode = jet["mode"]
        self.jet_conv_size = jet["conv_size"]
        self.jet_dconv_generator_reduction = jet["dconv_generator_reduction"]
        self.jet_dconv_implementation = jet["dconv_implementation"]
        self.jet_norm_eps = jet["norm_eps"]
        self.jet_num_heads = jet["num_heads"]
        self.jet_head_dim = jet["head_dim"]
        self.jet_expand_v = jet["expand_v"]
        self.jet_value_head_dim = jet["value_head_dim"]
        self.jet_key_dim = jet["key_dim"]
        self.jet_value_dim = jet["value_dim"]
        self.sliding_window = jet["window_size"]

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.attention_dropout = attention_dropout
        self.use_cache = use_cache
        self.max_window_layers = max_window_layers
        self.use_mrope = use_mrope

        if rope_scaling is not None:
            if not isinstance(rope_scaling, dict):
                raise ValueError("rope_scaling must be a mapping or null")
            scaling_type = rope_scaling.get("type", rope_scaling.get("rope_type", "default"))
            if scaling_type != "default":
                raise ValueError("Jet-Nemotron supports unscaled rotary embeddings only")
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        if rope_parameters is None:
            rope_parameters = {"rope_type": "default", "rope_theta": float(rope_theta)}
        if not isinstance(rope_parameters, dict) or rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("Jet-Nemotron supports unscaled rotary embeddings only")
        self.rope_parameters = dict(rope_parameters)
        self.rope_parameters.setdefault("rope_type", "default")
        self.rope_parameters.setdefault("rope_theta", float(rope_theta))

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )

    def to_dict(self):
        data = super().to_dict()
        for name in (
            "published_layer_types",
            "layer_type_labels",
            "sliding_window",
            "jet_mode",
            "jet_conv_size",
            "jet_dconv_generator_reduction",
            "jet_dconv_implementation",
            "jet_norm_eps",
            "jet_num_heads",
            "jet_head_dim",
            "jet_expand_v",
            "jet_value_head_dim",
            "jet_key_dim",
            "jet_value_dim",
        ):
            data.pop(name, None)
        data["layer_types"] = list(self.published_layer_types)
        return data


__all__ = ["JetNemotronConfig"]
