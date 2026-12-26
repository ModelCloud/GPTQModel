# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-SALA configuration at the checkpoint boundary."""

import math
from dataclasses import dataclass

from gptqmodel_torch.config_group import FlatConfigGroup

from ..configuration import ModelingConfig
from ..configuration_group import GroupedConfigMixin


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_int(value, name, *, allow_zero=False):
    if type(value) is not int or (value <= 0 if not allow_zero else value < 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return value


def _finite_positive(value, name):
    if not _is_number(value) or not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


@dataclass(frozen=True)
class _LightningConfig(FlatConfigGroup):
    attention_heads: int = 0
    key_value_heads: int = 0
    head_dim: int = 0
    scale: str = "1/sqrt(d)"
    use_rope: bool = True
    qk_norm: bool = False
    output_norm: bool = False
    output_gate: bool = False

    wire_fields = {
        "lightning_nh": "attention_heads",
        "lightning_nkv": "key_value_heads",
        "lightning_head_dim": "head_dim",
        "lightning_scale": "scale",
        "lightning_use_rope": "use_rope",
        "qk_norm": "qk_norm",
        "use_output_norm": "output_norm",
        "use_output_gate": "output_gate",
    }

    @classmethod
    def from_members(cls, config, members):
        query_heads = config.get("num_attention_heads", 32)
        kv_heads = config.get("num_key_value_heads")
        if kv_heads is None:
            kv_heads = query_heads
        head_dim = config.get("head_dim")
        if head_dim is None:
            head_dim = config.get("hidden_size", 4096) // query_heads
        defaults = {
            "attention_heads": query_heads,
            "key_value_heads": kv_heads,
            "head_dim": head_dim,
            "scale": config.get("lightning_scale", "1/sqrt(d)"),
            "use_rope": config.get("lightning_use_rope", True),
            "qk_norm": config.get("qk_norm", False),
            "output_norm": config.get("use_output_norm", False),
            "output_gate": config.get("use_output_gate", False),
        }
        defaults.update({name: value for name, value in members.items() if value is not None})
        return cls(**defaults)

    def __post_init__(self):
        for name in ("attention_heads", "key_value_heads", "head_dim"):
            _positive_int(getattr(self, name), f"lightning {name}")
        if self.head_dim % 2:
            raise ValueError("lightning head_dim must be even")
        if self.attention_heads % self.key_value_heads:
            raise ValueError("lightning attention heads must be a multiple of key/value heads")
        if self.scale not in ("1/sqrt(d)", "1/d", "1"):
            raise ValueError("lightning_scale must be one of '1/sqrt(d)', '1/d', or '1'")
        for name in ("use_rope", "qk_norm", "output_norm", "output_gate"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"lightning {name} must be a boolean")


class MiniCPMSALASparseConfig(dict):
    """Sparse InfLLM-v2 geometry with mapping and attribute access."""

    DEFAULTS = {
        "kernel_size": 32,
        "kernel_stride": 16,
        "init_blocks": 1,
        "block_size": 64,
        "window_size": 2048,
        "topk": 64,
        "dense_len": 8192,
        "use_nope": False,
    }

    def __init__(self, kernel_size=None, kernel_stride=None, init_blocks=None,
                 block_size=None, window_size=None, topk=None, dense_len=None,
                 use_nope=None, **kwargs):
        if kwargs:
            raise ValueError(f"Unknown sparse_config fields: {sorted(kwargs)}")
        values = {
            "kernel_size": self.DEFAULTS["kernel_size"] if kernel_size is None else kernel_size,
            "kernel_stride": self.DEFAULTS["kernel_stride"] if kernel_stride is None else kernel_stride,
            "init_blocks": self.DEFAULTS["init_blocks"] if init_blocks is None else init_blocks,
            "block_size": self.DEFAULTS["block_size"] if block_size is None else block_size,
            "window_size": self.DEFAULTS["window_size"] if window_size is None else window_size,
            "topk": self.DEFAULTS["topk"] if topk is None else topk,
            "dense_len": self.DEFAULTS["dense_len"] if dense_len is None else dense_len,
            "use_nope": self.DEFAULTS["use_nope"] if use_nope is None else use_nope,
        }
        self.validate_values(values)
        super().__init__(values)

    @classmethod
    def validate_values(cls, values):
        for name in ("kernel_size", "kernel_stride", "block_size", "window_size", "topk", "dense_len"):
            _positive_int(values[name], f"sparse_config.{name}")
        _positive_int(values["init_blocks"], "sparse_config.init_blocks", allow_zero=True)
        if values["kernel_stride"] > values["kernel_size"]:
            raise ValueError("sparse_config.kernel_stride must not exceed kernel_size")
        if values["block_size"] % values["kernel_stride"]:
            raise ValueError("sparse_config.kernel_stride must divide block_size")
        if values["window_size"] % values["block_size"]:
            raise ValueError("sparse_config.block_size must divide window_size")
        if values["topk"] < values["init_blocks"] + 1:
            raise ValueError("sparse_config.topk must be at least init_blocks + 1")
        if values["use_nope"] is not False:
            raise ValueError("sparse_config.use_nope supports only False")

    @classmethod
    def from_value(cls, value):
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        if hasattr(value, "to_dict"):
            return cls(**value.to_dict())
        raise ValueError("sparse_config must be a mapping or MiniCPMSALASparseConfig")

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        if name in self:
            values = dict(self)
            values[name] = value
            self.validate_values(values)
            self[name] = value
        else:
            raise AttributeError(name)

    def to_dict(self):
        return dict(self)


class MiniCPMSALAConfig(GroupedConfigMixin, ModelingConfig):
    model_type = "minicpm_sala"
    keys_to_ignore_at_inference = ["cache"]
    config_groups = {"lightning": _LightningConfig}

    def __init__(
        self,
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=11008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=None,
        head_dim=None,
        lightning_nh=None,
        lightning_nkv=None,
        lightning_head_dim=None,
        lightning_scale="1/sqrt(d)",
        lightning_use_rope=True,
        qk_norm=False,
        use_output_norm=False,
        use_output_gate=False,
        hidden_act="silu",
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        max_position_embeddings=2048,
        rope_theta=10000,
        rope_parameters=None,
        rope_scaling=None,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=None,
        use_cache=True,
        tie_word_embeddings=True,
        attention_bias=False,
        attention_dropout=0.0,
        scale_emb=1,
        scale_depth=1,
        dim_model_base=1,
        mup_denominator=32,
        attn_use_rope=True,
        attn_use_output_gate=False,
        pretraining_tp=1,
        rand_init=False,
        train_mlp=True,
        shift_labels=True,
        mixer_types=None,
        sparse_config=None,
        **kwargs,
    ):
        _positive_int(num_attention_heads, "num_attention_heads")
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        if head_dim is None:
            if hidden_size % num_attention_heads:
                raise ValueError("hidden_size must be divisible by num_attention_heads when head_dim is omitted")
            head_dim = hidden_size // num_attention_heads
        if lightning_nh is None:
            lightning_nh = num_attention_heads
        if lightning_nkv is None:
            lightning_nkv = num_key_value_heads
        if lightning_head_dim is None:
            lightning_head_dim = head_dim

        for name, value in (
            ("vocab_size", vocab_size),
            ("hidden_size", hidden_size),
            ("intermediate_size", intermediate_size),
            ("num_hidden_layers", num_hidden_layers),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
            ("lightning_nh", lightning_nh),
            ("lightning_nkv", lightning_nkv),
            ("lightning_head_dim", lightning_head_dim),
            ("max_position_embeddings", max_position_embeddings),
            ("mup_denominator", mup_denominator),
        ):
            _positive_int(value, name)
        if type(pretraining_tp) is not int or pretraining_tp != 1:
            raise ValueError("pretraining_tp must be equal to one")
        if not isinstance(hidden_act, str) or not hidden_act:
            raise ValueError("hidden_act must be a non-empty string")
        for name, value in (
            ("initializer_range", initializer_range),
            ("rms_norm_eps", rms_norm_eps),
            ("rope_theta", rope_theta),
            ("scale_emb", scale_emb),
            ("scale_depth", scale_depth),
            ("dim_model_base", dim_model_base),
        ):
            _finite_positive(value, name)
        if not _is_number(attention_dropout) or not 0 <= attention_dropout < 1:
            raise ValueError("attention_dropout must be in [0, 1)")
        if hidden_size != num_attention_heads * head_dim:
            raise ValueError("head_dim must equal hidden_size divided by num_attention_heads")
        if head_dim % 2:
            raise ValueError("head_dim must be even")
        if head_dim != lightning_head_dim:
            raise ValueError("lightning_head_dim must equal head_dim")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if lightning_nh % lightning_nkv:
            raise ValueError("lightning_nh must be a multiple of lightning_nkv")

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.lightning_nh = lightning_nh
        self.lightning_nkv = lightning_nkv
        self.lightning_head_dim = lightning_head_dim
        self.lightning_scale = lightning_scale
        self.lightning_use_rope = lightning_use_rope
        self.qk_norm = qk_norm
        self.use_output_norm = use_output_norm
        self.use_output_gate = use_output_gate
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.scale_emb = scale_emb
        self.scale_depth = scale_depth
        self.dim_model_base = dim_model_base
        self.mup_denominator = mup_denominator
        self.attn_use_rope = attn_use_rope
        self.attn_use_output_gate = attn_use_output_gate
        self.pretraining_tp = pretraining_tp
        self.rand_init = rand_init
        self.train_mlp = train_mlp
        self.shift_labels = shift_labels
        self.use_cache = use_cache

        self.mixer_types = self._normalize_mixers(mixer_types, num_hidden_layers)
        self.layer_types = [
            "full_attention" if mixer == "minicpm4" else "linear_attention"
            for mixer in self.mixer_types
        ]
        saved_layer_types = kwargs.pop("layer_types", None)
        if saved_layer_types is not None and (
            not isinstance(saved_layer_types, (list, tuple)) or list(saved_layer_types) != self.layer_types
        ):
            raise ValueError("layer_types must agree with mixer_types")
        self.sparse_config = MiniCPMSALASparseConfig.from_value(sparse_config)
        self.rope_parameters = self._normalize_rope(rope_parameters, rope_scaling)

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Re-derive the cached layer schedule when overriding its inputs.
        if {"mixer_types", "num_hidden_layers", "layers_hidden"} & kwargs.keys():
            config_dict = config_dict.copy()
            config_dict.pop("layer_types", None)
            if "mixer_types" in kwargs:
                config_dict["mixer_types"] = kwargs.pop("mixer_types")
        if "layer_types" in kwargs:
            config_dict = {**config_dict, "layer_types": kwargs.pop("layer_types")}
        return super().from_dict(config_dict, **kwargs)

    @staticmethod
    def _normalize_mixers(mixer_types, num_layers):
        if mixer_types is None or mixer_types == [] or mixer_types == ():
            return ["minicpm4"] * num_layers
        if not isinstance(mixer_types, (list, tuple)):
            raise ValueError("mixer_types must be a sequence")
        if len(mixer_types) > num_layers:
            raise ValueError("mixer_types cannot be longer than num_hidden_layers")
        aliases = {
            "minicpm4": "minicpm4",
            "lightning-attn": "lightning-attn",
            "lightning": "lightning-attn",
            "lightning_attn": "lightning-attn",
        }
        normalized = []
        for kind in mixer_types:
            if not isinstance(kind, str) or kind not in aliases:
                raise ValueError(f"Unsupported mixer type {kind!r}")
            normalized.append(aliases[kind])
        return [normalized[index % len(normalized)] for index in range(num_layers)]

    def _normalize_rope(self, rope_parameters, rope_scaling):
        if rope_parameters is not None:
            source = rope_parameters
        elif rope_scaling is not None:
            source = rope_scaling
        else:
            source = {}
        if not isinstance(source, dict):
            raise ValueError("rope_parameters must be a mapping")
        params = dict(source)
        legacy_type = params.pop("type", None)
        rope_type = legacy_type if legacy_type is not None else params.get("rope_type", "default")
        params["rope_type"] = rope_type
        theta = params.setdefault("rope_theta", self.rope_theta)
        if not _is_number(theta) or not math.isfinite(float(theta)) or theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if rope_type not in ("default", "linear", "dynamic", "longrope"):
            raise ValueError(f"Unsupported RoPE scaling type {rope_type!r}")
        if rope_type in ("linear", "dynamic"):
            factor = params.get("factor")
            if not _is_number(factor) or not math.isfinite(float(factor)) or factor <= 1:
                raise ValueError(f"{rope_type} RoPE requires finite factor greater than one")
            if rope_type == "dynamic" and self.head_dim <= 2:
                raise ValueError("dynamic RoPE requires head_dim greater than two")
        if rope_type == "longrope":
            original = params.get("original_max_position_embeddings", self.max_position_embeddings)
            if not isinstance(original, int) or isinstance(original, bool) or original <= 1:
                raise ValueError("longrope original_max_position_embeddings must exceed one")
            params["original_max_position_embeddings"] = original
            half = self.head_dim // 2
            for key in ("short_factor", "long_factor"):
                factors = params.get(key)
                if not isinstance(factors, (list, tuple)) or len(factors) != half:
                    raise ValueError(f"longrope {key} must have {half} entries")
                for value in factors:
                    if not _is_number(value) or not math.isfinite(float(value)) or value <= 0:
                        raise ValueError(f"longrope {key} entries must be finite positive numbers")
                params[key] = list(factors)
            attention_factor = params.get("attention_factor")
            if attention_factor is None:
                maximum = self.max_position_embeddings
                if maximum <= original:
                    attention_factor = 1.0
                else:
                    attention_factor = math.sqrt(1.0 + math.log(maximum / original) / math.log(original))
                params["attention_factor"] = attention_factor
            elif not _is_number(attention_factor) or not math.isfinite(float(attention_factor)) or attention_factor <= 0:
                raise ValueError("longrope attention_factor must be finite and positive")
        return params

    def to_dict(self):
        data = super().to_dict()
        if self.sparse_config is None:
            data.pop("sparse_config", None)
        else:
            data["sparse_config"] = self.sparse_config.to_dict()
        if data.get("rope_scaling") is None:
            data.pop("rope_scaling", None)
        return data


__all__ = ["MiniCPMSALAConfig", "MiniCPMSALASparseConfig"]
