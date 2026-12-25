# SPDX-FileCopyrightText: Microsoft Corporation
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: MIT
"""Phi-3-small configuration normalized for the package modeling boundary."""

import math
from copy import deepcopy

from ..configuration import ModelingConfig


_REAL_SPECIAL_TOKENS = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|system|>": 100261,
    "<|user|>": 100262,
    "<|assistant|>": 100263,
    "<|end|>": 100266,
    "<|endofprompt|>": 100276,
}

_DUMMY_ID_TO_TOKEN_ID = {
    0: 100264,
    1: 100265,
    2: 100256,
    **{index: 100267 + (index - 3) for index in range(3, 12)},
    **{index: 100277 + (index - 12) for index in range(12, 87)},
}

SPECIAL_TOKEN_IDS = {
    **_REAL_SPECIAL_TOKENS,
    **{f"<|dummy_id_{index}|>": token_id for index, token_id in _DUMMY_ID_TO_TOKEN_ID.items()},
}

_UNSUPPRESSED_TOKEN_IDS = frozenset({
    100257,  # endoftext
    100261,  # system
    100262,  # user
    100263,  # assistant
    100266,  # end
})

SUPPRESSED_TOKEN_IDS = tuple(
    sorted(token_id for token_id in SPECIAL_TOKEN_IDS.values() if token_id not in _UNSUPPRESSED_TOKEN_IDS)
)

_DEFAULT_ROPE_KEYS = frozenset({"rope_type", "rope_theta"})
_LONG_ROPE_KEYS = frozenset({
    "rope_type",
    "rope_theta",
    "original_max_position_embeddings",
    "short_factor",
    "long_factor",
    "short_mscale",
    "long_mscale",
})


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Phi3Small {name} must be a positive integer")


def _finite_positive(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Phi3Small {name} must be positive and finite")


def _dropout(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Phi3Small {name} must be between 0 and 1")


class Phi3SmallConfig(ModelingConfig):
    model_type = "phi3small"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        vocab_size=100352,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        max_position_embeddings=8192,
        ff_intermediate_size=14336,
        ff_dim_multiplier=None,
        gegelu_pad_to_256=True,
        gegelu_limit=20.0,
        hidden_act="gegelu",
        blocksparse_block_size=64,
        blocksparse_num_local_blocks=16,
        blocksparse_vert_stride=8,
        blocksparse_homo_head_pattern=False,
        blocksparse_triton_kernel_block_size=64,
        dense_attention_every_n_layers=2,
        dummy_token_indices=None,
        mup_use_scaling=True,
        mup_attn_multiplier=1.0,
        mup_embedding_multiplier=10.0,
        mup_width_multiplier=8.0,
        attention_dropout_prob=0.0,
        embedding_dropout_prob=0.1,
        ffn_dropout_prob=0.1,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        rope_embedding_base=1000000,
        rope_position_scale=1.0,
        rope_parameters=None,
        rope_scaling=None,
        pad_sequence_to_multiple_of_64=True,
        reorder_and_upcast_attn=False,
        attention_bias=False,
        tie_word_embeddings=True,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=100257,
        eos_token_id=100257,
        tokenizer_class=None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.max_position_embeddings = max_position_embeddings
        self.ff_dim_multiplier = ff_dim_multiplier
        self.gegelu_pad_to_256 = gegelu_pad_to_256
        self.gegelu_limit = gegelu_limit
        self.hidden_act = hidden_act
        self.blocksparse_block_size = blocksparse_block_size
        self.blocksparse_num_local_blocks = blocksparse_num_local_blocks
        self.blocksparse_vert_stride = blocksparse_vert_stride
        self.blocksparse_homo_head_pattern = blocksparse_homo_head_pattern
        self.blocksparse_triton_kernel_block_size = blocksparse_triton_kernel_block_size
        self.dense_attention_every_n_layers = dense_attention_every_n_layers
        self.mup_use_scaling = mup_use_scaling
        self.mup_attn_multiplier = mup_attn_multiplier
        self.mup_embedding_multiplier = mup_embedding_multiplier
        self.mup_width_multiplier = mup_width_multiplier
        self.attention_dropout_prob = attention_dropout_prob
        self.embedding_dropout_prob = embedding_dropout_prob
        self.ffn_dropout_prob = ffn_dropout_prob
        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_range = initializer_range
        self.rope_embedding_base = rope_embedding_base
        self.rope_position_scale = rope_position_scale
        self.pad_sequence_to_multiple_of_64 = pad_sequence_to_multiple_of_64
        self.reorder_and_upcast_attn = reorder_and_upcast_attn
        self.attention_bias = attention_bias

        for name, value in (
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("max_position_embeddings", self.max_position_embeddings),
            ("blocksparse_block_size", self.blocksparse_block_size),
            ("blocksparse_vert_stride", self.blocksparse_vert_stride),
            ("blocksparse_triton_kernel_block_size", self.blocksparse_triton_kernel_block_size),
        ):
            _positive_int(name, value)
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Phi3Small key_value_heads must divide attention_heads")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("Phi3Small hidden_size must be divisible by attention_heads")
        if self.head_dim % 2:
            raise ValueError("Phi3Small requires even head_dim for rotary embeddings")
        if not isinstance(self.blocksparse_num_local_blocks, int) or isinstance(
            self.blocksparse_num_local_blocks, bool
        ) or self.blocksparse_num_local_blocks < 0:
            raise ValueError("Phi3Small blocksparse_num_local_blocks must be a non-negative integer")
        if self.dense_attention_every_n_layers is not None:
            _positive_int("dense_attention_every_n_layers", self.dense_attention_every_n_layers)
        for flag in (
            self.blocksparse_homo_head_pattern,
            self.mup_use_scaling,
            self.pad_sequence_to_multiple_of_64,
            self.reorder_and_upcast_attn,
            self.attention_bias,
            self.gegelu_pad_to_256,
        ):
            if not isinstance(flag, bool):
                raise ValueError("Phi3Small boolean configuration fields must be booleans")
        if not isinstance(self.hidden_act, str) or self.hidden_act != "gegelu":
            raise ValueError("Phi3Small supports hidden_act='gegelu' only")

        if (ff_intermediate_size is None) == (ff_dim_multiplier is None):
            raise ValueError("Phi3Small requires exactly one of ff_intermediate_size and ff_dim_multiplier")
        if ff_intermediate_size is not None:
            _positive_int("ff_intermediate_size", ff_intermediate_size)
            self.ff_intermediate_size = ff_intermediate_size
        else:
            if isinstance(ff_dim_multiplier, bool) or not isinstance(ff_dim_multiplier, (int, float)):
                raise ValueError("Phi3Small ff_dim_multiplier must be a number")
            raw = 2.0 * ff_dim_multiplier * (self.hidden_size // 3)
            if not math.isfinite(raw) or raw <= 0:
                raise ValueError("Phi3Small ff_dim_multiplier produces an invalid FF width")
            if self.gegelu_pad_to_256:
                width = int(math.ceil(raw / 256.0)) * 256
            else:
                if raw != int(raw):
                    raise ValueError("Phi3Small ff_dim_multiplier must produce an integer FF width")
                width = int(raw)
            self.ff_intermediate_size = width

        if self.gegelu_limit is not None:
            _finite_positive("gegelu_limit", self.gegelu_limit)
        for name, value in (
            ("attention_dropout_prob", self.attention_dropout_prob),
            ("embedding_dropout_prob", self.embedding_dropout_prob),
            ("ffn_dropout_prob", self.ffn_dropout_prob),
        ):
            _dropout(name, value)
        _finite_positive("layer_norm_epsilon", self.layer_norm_epsilon)
        _finite_positive("initializer_range", self.initializer_range)
        _finite_positive("rope_embedding_base", self.rope_embedding_base)
        _finite_positive("rope_position_scale", self.rope_position_scale)
        for name, value in (
            ("mup_attn_multiplier", self.mup_attn_multiplier),
            ("mup_embedding_multiplier", self.mup_embedding_multiplier),
            ("mup_width_multiplier", self.mup_width_multiplier),
        ):
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Phi3Small {name} must be finite or null")
        if self.mup_width_multiplier is not None and self.mup_width_multiplier < 0:
            raise ValueError("Phi3Small mup_width_multiplier must be non-negative or null")
        if self.mup_attn_multiplier is not None and self.mup_attn_multiplier < 0:
            raise ValueError("Phi3Small mup_attn_multiplier must be non-negative or null")

        if dummy_token_indices is None:
            dummy_token_indices = list(SUPPRESSED_TOKEN_IDS)
        if not isinstance(dummy_token_indices, (list, tuple)):
            raise ValueError("Phi3Small dummy_token_indices must be a sequence of integers")
        for index in dummy_token_indices:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError("Phi3Small dummy_token_indices must be non-negative integers")
        self.dummy_token_indices = tuple(dummy_token_indices)

        self.rope_parameters = self._normalize_rope_parameters(rope_parameters, rope_scaling)
        self.rope_embedding_base = self.rope_parameters["rope_theta"]

        super().__init__(
            tokenizer_class=tokenizer_class,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )
        self.use_cache = use_cache
        if self._attn_implementation is None:
            self._attn_implementation = "eager"

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @property
    def intermediate_size(self):
        return self.ff_intermediate_size

    @property
    def layer_types(self):
        return ["full_attention"] * self.layers_hidden

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        values = dict(config_dict)
        ff_size = values.get("ff_intermediate_size")
        multiplier = values.get("ff_dim_multiplier")
        if ff_size is not None and multiplier is not None:
            hidden = values.get("hidden_size", 4096)
            pad = values.get("gegelu_pad_to_256", True)
            if isinstance(multiplier, (int, float)) and not isinstance(multiplier, bool):
                raw = 2.0 * multiplier * (hidden // 3)
                if math.isfinite(raw) and raw > 0:
                    derived = int(math.ceil(raw / 256.0)) * 256 if pad else raw
                    if derived == ff_size:
                        values["ff_dim_multiplier"] = None
        return super().from_dict(values, **kwargs)

    def _normalize_rope_parameters(self, rope_parameters, rope_scaling):
        if rope_parameters is not None and rope_scaling is not None:
            if deepcopy(rope_parameters) != deepcopy(rope_scaling):
                raise ValueError("Phi3Small received conflicting rope_parameters and rope_scaling")
        raw = rope_parameters if rope_parameters is not None else rope_scaling
        if raw is None:
            raw = {"rope_type": "default", "rope_theta": self.rope_embedding_base}
        if not isinstance(raw, dict):
            raise ValueError("Phi3Small rope_parameters must be a mapping")
        entry = deepcopy(raw)
        if "type" in entry:
            legacy_type = entry.pop("type")
            if "rope_type" in entry and entry["rope_type"] != legacy_type:
                raise ValueError("Phi3Small rope_parameters has conflicting type and rope_type")
            entry["rope_type"] = legacy_type
        implicit_type = "longrope" if "short_factor" in entry or "long_factor" in entry else "default"
        rope_type = entry.get("rope_type", implicit_type)
        if rope_type == "su":
            rope_type = "longrope"
        entry["rope_type"] = rope_type
        if rope_type == "default":
            unknown = set(entry) - _DEFAULT_ROPE_KEYS
            if unknown:
                raise ValueError(f"Phi3Small default rope_parameters have unsupported keys: {sorted(unknown)}")
            theta = entry.get("rope_theta", self.rope_embedding_base)
            _finite_positive("rope_theta", theta)
            return {"rope_type": "default", "rope_theta": float(theta)}
        if rope_type == "longrope":
            unknown = set(entry) - _LONG_ROPE_KEYS
            if unknown:
                raise ValueError(f"Phi3Small longrope rope_parameters have unsupported keys: {sorted(unknown)}")
            theta = entry.get("rope_theta", self.rope_embedding_base)
            _finite_positive("rope_theta", theta)
            original = entry.get("original_max_position_embeddings")
            if isinstance(original, bool) or not isinstance(original, int) or original <= 1:
                raise ValueError("Phi3Small longrope requires integer original_max_position_embeddings > 1")
            width = self.head_dim // 2
            factors = {}
            for key in ("short_factor", "long_factor"):
                value = entry.get(key)
                if not isinstance(value, (list, tuple)) or len(value) != width:
                    raise ValueError(f"Phi3Small longrope requires {key} of length {width}")
                normalized = []
                for item in value:
                    if isinstance(item, bool) or not isinstance(item, (int, float)):
                        raise ValueError(f"Phi3Small longrope {key} values must be numbers")
                    if not math.isfinite(item) or item <= 0:
                        raise ValueError(f"Phi3Small longrope {key} values must be positive and finite")
                    normalized.append(float(item))
                factors[key] = normalized
            default_long_mscale = math.sqrt(
                1 + math.log(max(1.0, self.max_position_embeddings / original)) / math.log(original)
            )
            mscales = {}
            for key, default in (("short_mscale", 1.0), ("long_mscale", default_long_mscale)):
                value = entry.get(key, default)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Phi3Small {key} must be finite")
                # Earlier config files used nonpositive values to request the default.
                mscales[key] = float(value) if value > 0 else default
            return {
                "rope_type": "longrope",
                "rope_theta": float(theta),
                "original_max_position_embeddings": original,
                "short_factor": factors["short_factor"],
                "long_factor": factors["long_factor"],
                **mscales,
            }
        raise ValueError(f"Phi3Small does not support rope_type={rope_type!r}")


__all__ = ["Phi3SmallConfig", "SPECIAL_TOKEN_IDS", "SUPPRESSED_TOKEN_IDS"]
