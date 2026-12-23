# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PLaMo 3 configuration for the package-owned Transformers 5.26 port."""

import math
from copy import deepcopy

from ..configuration import ModelingConfig


_ROPE_FULL_KEYS = frozenset({
    "rope_type", "rope_theta", "factor", "original_max_position_embeddings",
    "beta_fast", "beta_slow", "attention_factor", "mscale", "mscale_all_dim",
    "truncate", "partial_rotary_factor",
})
_ROPE_DEFAULT_KEYS = frozenset({"rope_type", "rope_theta", "partial_rotary_factor"})


class Plamo3Config(ModelingConfig):
    model_type = "plamo3"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        hidden_size=4096,
        num_hidden_layers=32,
        rms_norm_eps=1e-6,
        scale_embedding=False,
        tie_word_embeddings=True,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=2048,
        window_size=2048,
        sliding_window_pattern=8,
        rope_theta=150000,
        rope_local_theta=10000,
        rope_scaling_factor=1,
        initial_context_length=None,
        intermediate_size=13312,
        vocab_size=32000,
        tokenizer_class="Plamo3Tokenizer",
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        image_token_id=None,
        image_feature_size=None,
        image_proj_type="linear",
        linear_type="normal",
        use_cache=True,
        rope_parameters=None,
        layer_types=None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        if head_dim is None:
            if hidden_size % num_attention_heads:
                raise ValueError("PLaMo3 hidden_size must be divisible by num_attention_heads when head_dim is omitted")
            head_dim = hidden_size // num_attention_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.window_size = window_size
        self.sliding_window_pattern = sliding_window_pattern
        self.rope_theta = rope_theta
        self.rope_local_theta = rope_local_theta
        self.rope_scaling_factor = rope_scaling_factor
        self.initial_context_length = initial_context_length
        self.scale_embedding = scale_embedding
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.tokenizer_class = tokenizer_class
        self.image_token_id = image_token_id
        self.image_feature_size = image_feature_size
        self.image_proj_type = image_proj_type
        self.linear_type = linear_type

        for name, value in (
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("max_position_embeddings", self.max_position_embeddings),
        ):
            if value < 1:
                raise ValueError(f"PLaMo3 {name} must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("PLaMo3 num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("PLaMo3 head_dim must be even for RoPE")
        if self.window_size < 1:
            raise ValueError("PLaMo3 window_size must be positive")
        if self.sliding_window_pattern < 1:
            raise ValueError("PLaMo3 sliding_window_pattern must be positive")
        if not isinstance(self.scale_embedding, bool):
            raise ValueError("PLaMo3 scale_embedding must be a boolean")
        if self.rope_scaling_factor < 1:
            raise ValueError("PLaMo3 rope_scaling_factor must be at least 1")

        if layer_types is None:
            layer_types = [
                "full_attention" if (index + 1) % self.sliding_window_pattern == 0 else "sliding_attention"
                for index in range(self.num_hidden_layers)
            ]
        self.layer_types = list(layer_types)
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("PLaMo3 layer_types length must match num_hidden_layers")
        if any(kind not in ("full_attention", "sliding_attention") for kind in self.layer_types):
            raise ValueError("PLaMo3 layer_types must be full_attention or sliding_attention")
        self.rope_parameters = self._normalize_rope_parameters(rope_parameters)

        super().__init__(
            tokenizer_class=self.tokenizer_class,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def sliding_window(self):
        return self.window_size

    @property
    def interleaved_sliding_window(self):
        return [
            None if kind == "full_attention" else self.window_size
            for kind in self.layer_types
        ]

    def _derived_rope_parameters(self):
        full = {"rope_type": "default", "rope_theta": self.rope_theta}
        if self.rope_scaling_factor != 1:
            if self.initial_context_length is None:
                raise ValueError("PLaMo3 YaRN rope_parameters require initial_context_length")
            full = {
                "rope_type": "yarn",
                "rope_theta": self.rope_theta,
                "factor": self.rope_scaling_factor,
                "original_max_position_embeddings": self.initial_context_length,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "truncate": False,
            }
        return {
            "full_attention": full,
            "sliding_attention": {"rope_type": "default", "rope_theta": self.rope_local_theta},
        }

    def _validate_rope_entry(self, layer_type, entry):
        if not isinstance(entry, dict):
            raise ValueError(f"PLaMo3 {layer_type} rope_parameters must be a mapping")
        entry = deepcopy(entry)
        rope_type = entry.get("rope_type", "default")
        entry["rope_type"] = rope_type
        if entry.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("PLaMo3 supports full-head rotary embeddings only")
        entry.pop("partial_rotary_factor", None)
        if rope_type == "default":
            unknown = set(entry) - _ROPE_DEFAULT_KEYS
            if unknown:
                raise ValueError(f"PLaMo3 default rope_parameters have unsupported keys: {sorted(unknown)}")
            theta = entry.get("rope_theta")
            if not isinstance(theta, (int, float)) or theta <= 0:
                raise ValueError("PLaMo3 default rope_parameters require a positive rope_theta")
            return entry
        if rope_type == "yarn":
            unknown = set(entry) - _ROPE_FULL_KEYS
            if unknown:
                raise ValueError(f"PLaMo3 yarn rope_parameters have unsupported keys: {sorted(unknown)}")
            required = ("rope_theta", "factor", "original_max_position_embeddings")
            missing = [key for key in required if key not in entry]
            if missing:
                raise ValueError(
                    f"PLaMo3 yarn rope_parameters require {missing} for {layer_type}"
                )
            if entry["rope_theta"] <= 0 or entry["factor"] < 1:
                raise ValueError("PLaMo3 yarn rope_parameters require positive rope_theta and factor >= 1")
            entry.setdefault("beta_fast", 32.0)
            entry.setdefault("beta_slow", 1.0)
            entry.setdefault("truncate", False)
            original = entry["original_max_position_embeddings"]
            if not isinstance(original, (int, float)) or original <= 0:
                raise ValueError("PLaMo3 yarn rope_parameters require positive original_max_position_embeddings")
            half = self.head_dim // 2
            base = entry["rope_theta"]
            beta_fast = entry["beta_fast"]
            beta_slow = entry["beta_slow"]
            if beta_fast <= beta_slow or beta_fast <= 0 or beta_slow <= 0:
                raise ValueError("PLaMo3 yarn rope_parameters require beta_fast > beta_slow > 0")
            low = half * math.log(original / (beta_fast * 2 * math.pi)) / math.log(base)
            high = half * math.log(original / (beta_slow * 2 * math.pi)) / math.log(base)
            if not 0 < low < high < half - 1:
                raise ValueError(
                    f"PLaMo3 yarn rope_parameters produce invalid correction range ({low}, {high})"
                )
            return entry
        raise ValueError(f"PLaMo3 does not support rope_type={rope_type!r}")

    def _normalize_rope_parameters(self, rope_parameters):
        used = sorted(set(self.layer_types))
        if rope_parameters is None:
            derived = self._derived_rope_parameters()
            return {layer_type: self._validate_rope_entry(layer_type, derived[layer_type]) for layer_type in used}
        if not isinstance(rope_parameters, dict):
            raise ValueError("PLaMo3 rope_parameters must be a mapping keyed by layer type")
        derived = None
        normalized = {}
        for layer_type in used:
            entry = rope_parameters.get(layer_type)
            if entry is None:
                if derived is None:
                    derived = self._derived_rope_parameters()
                entry = derived[layer_type]
            normalized[layer_type] = self._validate_rope_entry(layer_type, entry)
        return normalized


__all__ = ["Plamo3Config"]
