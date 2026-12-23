# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalized configuration for the released MiniCPM-SALA checkpoint."""

from __future__ import annotations

import math
from dataclasses import dataclass

from gptqmodel_torch.config_group import FlatConfigGroup

from ..configuration import ModelingConfig
from ..configuration_group import GroupedConfigMixin


_MIXER_TYPES = ("minicpm4", "lightning-attn")
_LIGHTNING_ALIASES = ("lightning", "lightning_attn", "lightning-attn")
_LIGHTNING_SCALES = ("1/sqrt(d)", "1/d", "1")


def _integer(name: str, value, *, minimum: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        qualifier = "non-negative" if minimum == 0 else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer, got {value!r}")
    return value


def _finite_positive(name: str, value) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


class MiniCPMSALASparseConfig(dict):
    """Normalized sparse-attention parameters stored as a JSON mapping.

    The released checkpoint serializes these values under ``sparse_config``.
    Exposing them as attributes keeps modeling reads explicit while preserving
    the released mapping for save/load.
    """

    def __init__(
        self,
        kernel_size: int = 32,
        kernel_stride: int = 16,
        init_blocks: int = 1,
        block_size: int = 64,
        window_size: int = 2048,
        topk: int = 64,
        use_nope: bool = False,
        dense_len: int = 8192,
        **extra,
    ):
        kernel_size = _integer("sparse_config.kernel_size", kernel_size)
        kernel_stride = _integer("sparse_config.kernel_stride", kernel_stride)
        init_blocks = _integer("sparse_config.init_blocks", init_blocks, minimum=0)
        block_size = _integer("sparse_config.block_size", block_size)
        window_size = _integer("sparse_config.window_size", window_size)
        topk = _integer("sparse_config.topk", topk, minimum=0)
        dense_len = _integer("sparse_config.dense_len", dense_len)
        if not isinstance(use_nope, bool):
            raise ValueError("sparse_config.use_nope must be a boolean")
        if use_nope:
            raise ValueError("MiniCPM-SALA sparse_config.use_nope=True is not implemented")
        if kernel_stride > kernel_size:
            raise ValueError("sparse_config.kernel_stride must be at most kernel_size")
        if block_size % kernel_stride:
            raise ValueError("sparse_config.block_size must be divisible by kernel_stride")
        if window_size % block_size:
            raise ValueError("sparse_config.window_size must be divisible by block_size")
        if topk <= init_blocks:
            raise ValueError("sparse_config.topk must cover the initial blocks and the current block")
        super().__init__(
            kernel_size=kernel_size,
            kernel_stride=kernel_stride,
            init_blocks=init_blocks,
            block_size=block_size,
            window_size=window_size,
            topk=topk,
            use_nope=use_nope,
            dense_len=dense_len,
            **extra,
        )

    @property
    def kernel_size(self) -> int:
        return self["kernel_size"]

    @property
    def kernel_stride(self) -> int:
        return self["kernel_stride"]

    @property
    def init_blocks(self) -> int:
        return self["init_blocks"]

    @property
    def block_size(self) -> int:
        return self["block_size"]

    @property
    def window_size(self) -> int:
        return self["window_size"]

    @property
    def topk(self) -> int:
        return self["topk"]

    @property
    def use_nope(self) -> bool:
        return self["use_nope"]

    @property
    def dense_len(self) -> int:
        return self["dense_len"]


@dataclass(frozen=True)
class MiniCPMSALALightningConfig(FlatConfigGroup):
    """Projection geometry and operations for a Lightning attention layer."""

    attention_heads: int
    key_value_heads: int
    head_dim: int
    scale: str
    use_rope: bool
    qk_norm: bool
    output_norm: bool
    output_gate: bool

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


class MiniCPMSALAConfig(GroupedConfigMixin, ModelingConfig):
    """Configuration for the MiniCPM-SALA hybrid sparse/linear decoder."""

    model_type = "minicpm_sala"
    keys_to_ignore_at_inference = ["cache"]
    config_groups = {"lightning": MiniCPMSALALightningConfig}

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 4096,
        intermediate_size: int = 11008,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = None,
        hidden_act: str = "silu",
        max_position_embeddings: int = 2048,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int | list[int] = 2,
        pretraining_tp: int = 1,
        tie_word_embeddings: bool = True,
        rope_theta: float = 10000.0,
        rope_scaling: dict | None = None,
        rope_parameters: dict | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        scale_emb: float = 1,
        dim_model_base: float = 1,
        scale_depth: float = 1,
        mup_denominator: int = 32,
        sparse_config: dict | None = None,
        mixer_types: list[str] | None = None,
        head_dim: int | None = None,
        use_output_gate: bool = False,
        use_output_norm: bool = False,
        lightning_use_rope: bool = True,
        lightning_nkv: int | None = None,
        lightning_nh: int | None = None,
        qk_norm: bool = False,
        lightning_head_dim: int | None = None,
        rand_init: bool = False,
        train_mlp: bool = True,
        attn_use_rope: bool = True,
        lightning_scale: str = "1/sqrt(d)",
        shift_labels: bool = True,
        attn_use_output_gate: bool = False,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = _integer("vocab_size", vocab_size)
        self.hidden_size = _integer("hidden_size", hidden_size)
        self.intermediate_size = _integer("intermediate_size", intermediate_size)
        self.num_hidden_layers = _integer("num_hidden_layers", num_hidden_layers)
        self.num_attention_heads = _integer("num_attention_heads", num_attention_heads)
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = _integer("num_key_value_heads", num_key_value_heads)
        self.hidden_act = hidden_act
        if not isinstance(hidden_act, str) or not hidden_act:
            raise ValueError("hidden_act must be a non-empty activation name")
        self.max_position_embeddings = _integer("max_position_embeddings", max_position_embeddings)
        self.initializer_range = _finite_positive("initializer_range", initializer_range)
        self.rms_norm_eps = _finite_positive("rms_norm_eps", rms_norm_eps)
        self.use_cache = bool(use_cache)
        self.pretraining_tp = _integer("pretraining_tp", pretraining_tp)
        if self.pretraining_tp != 1:
            raise ValueError("MiniCPM-SALA supports only pretraining_tp=1")
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.attention_bias = bool(attention_bias)
        if (
            not isinstance(attention_dropout, (int, float))
            or isinstance(attention_dropout, bool)
            or not 0 <= attention_dropout < 1
        ):
            raise ValueError("attention_dropout must be in [0, 1)")
        self.attention_dropout = float(attention_dropout)
        self.scale_emb = _finite_positive("scale_emb", scale_emb)
        self.dim_model_base = _finite_positive("dim_model_base", dim_model_base)
        self.scale_depth = _finite_positive("scale_depth", scale_depth)
        self.mup_denominator = _integer("mup_denominator", mup_denominator)

        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        derived_head_dim = self.hidden_size // self.num_attention_heads
        if head_dim is None:
            head_dim = derived_head_dim
        if _integer("head_dim", head_dim) != derived_head_dim:
            raise ValueError(
                "MiniCPM-SALA full attention uses head_dim = hidden_size // num_attention_heads"
            )
        if head_dim % 2:
            raise ValueError("head_dim must be even")
        self.head_dim = head_dim
        if lightning_head_dim is None:
            lightning_head_dim = head_dim
        if _integer("lightning_head_dim", lightning_head_dim) != head_dim:
            raise ValueError("MiniCPM-SALA uses one rotary width; lightning_head_dim must equal head_dim")
        self.lightning_head_dim = lightning_head_dim
        if lightning_nh is None:
            lightning_nh = self.num_attention_heads
        self.lightning_nh = _integer("lightning_nh", lightning_nh)
        if lightning_nkv is None:
            lightning_nkv = self.num_key_value_heads
        self.lightning_nkv = _integer("lightning_nkv", lightning_nkv)
        if self.lightning_nh % self.lightning_nkv:
            raise ValueError("lightning_nh must be divisible by lightning_nkv")
        if lightning_scale not in _LIGHTNING_SCALES:
            raise ValueError(f"lightning_scale must be one of {_LIGHTNING_SCALES}")
        self.lightning_scale = lightning_scale
        self.use_output_gate = bool(use_output_gate)
        self.use_output_norm = bool(use_output_norm)
        self.lightning_use_rope = bool(lightning_use_rope)
        self.qk_norm = bool(qk_norm)
        self.attn_use_rope = bool(attn_use_rope)
        self.attn_use_output_gate = bool(attn_use_output_gate)
        self.shift_labels = bool(shift_labels)

        if sparse_config is None:
            self.sparse_config = None
        elif isinstance(sparse_config, MiniCPMSALASparseConfig):
            self.sparse_config = sparse_config
        elif isinstance(sparse_config, dict):
            self.sparse_config = MiniCPMSALASparseConfig(**sparse_config)
        else:
            raise ValueError("sparse_config must be a mapping or None")

        if mixer_types is None or len(mixer_types) == 0:
            mixers = ["minicpm4"] * self.num_hidden_layers
        else:
            if not isinstance(mixer_types, (list, tuple)):
                raise ValueError("mixer_types must be a list or tuple")
            if len(mixer_types) > self.num_hidden_layers:
                raise ValueError("mixer_types has more entries than num_hidden_layers")
            repeated = list(mixer_types)
            if len(repeated) < self.num_hidden_layers:
                repeated = (repeated * self.num_hidden_layers)[: self.num_hidden_layers]
            mixers = []
            for value in repeated:
                if value == "minicpm4":
                    mixers.append(value)
                elif value in _LIGHTNING_ALIASES:
                    mixers.append("lightning-attn")
                else:
                    raise ValueError(f"Unsupported mixer type {value!r}")
            if not all(value in _MIXER_TYPES for value in mixers):
                raise ValueError("mixer_types must contain minicpm4 or lightning-attn")
        self.mixer_types = mixers

        params = dict(rope_parameters or rope_scaling or {})
        if "type" in params and "rope_type" not in params:
            params["rope_type"] = params.pop("type")
        params.pop("type", None)
        params.setdefault("rope_type", "default")
        theta = _finite_positive("rope_theta", params.get("rope_theta", rope_theta))
        params["rope_theta"] = theta
        self.rope_theta = theta
        self.rope_parameters = params
        self._validate_rope()

    def _validate_rope(self):
        kind = self.rope_parameters["rope_type"]
        if kind == "default":
            return
        if kind in ("linear", "dynamic"):
            factor = self.rope_parameters.get("factor")
            if (
                not isinstance(factor, (int, float))
                or isinstance(factor, bool)
                or not math.isfinite(factor)
                or factor <= 1
            ):
                raise ValueError("rope_scaling.factor must be finite and greater than one")
            if kind == "dynamic" and self.head_dim <= 2:
                raise ValueError("dynamic RoPE requires head_dim > 2")
            return
        if kind != "longrope":
            raise ValueError("MiniCPM-SALA supports only linear, dynamic or longrope RoPE scaling")
        original = self.rope_parameters.get("original_max_position_embeddings")
        if not isinstance(original, int) or isinstance(original, bool) or original <= 1:
            raise ValueError("longrope requires original_max_position_embeddings > 1")
        for name in ("short_factor", "long_factor"):
            factors = self.rope_parameters.get(name)
            if (
                not isinstance(factors, (list, tuple))
                or len(factors) != self.head_dim // 2
                or not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    and value > 0
                    for value in factors
                )
            ):
                raise ValueError(
                    f"longrope {name} must contain {self.head_dim // 2} finite positive values"
                )
        ratio = self.max_position_embeddings / original
        attention_factor = self.rope_parameters.get("attention_factor")
        if attention_factor is None:
            attention_factor = (
                1.0 if ratio <= 1 else math.sqrt(1 + math.log(ratio) / math.log(original))
            )
        if (
            not isinstance(attention_factor, (int, float))
            or isinstance(attention_factor, bool)
            or not math.isfinite(attention_factor)
            or attention_factor <= 0
        ):
            raise ValueError("longrope attention_factor must be finite and positive")
        self.rope_parameters["attention_factor"] = float(attention_factor)

    @property
    def layer_types(self) -> list[str]:
        return [
            "full_attention" if mixer == "minicpm4" else "linear_attention"
            for mixer in self.mixer_types
        ]


__all__ = ["MiniCPMSALAConfig", "MiniCPMSALASparseConfig"]
