# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the pinned Phi-3-small checkpoint layout."""

import math
from copy import deepcopy

from ..configuration import ModelingConfig
from .tokens import DUMMY_IDS


def _next_multiple(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _validate_longrope(parameters: dict, head_dim: int) -> None:
    allowed = {
        "rope_type",
        "rope_theta",
        "short_factor",
        "long_factor",
        "original_max_position_embeddings",
        "short_mscale",
        "long_mscale",
    }
    unknown = set(parameters) - allowed
    if unknown:
        raise ValueError(
            f"Phi3Small longrope parameters contain unsupported keys {sorted(unknown)}"
        )
    required = {
        "short_factor",
        "long_factor",
        "original_max_position_embeddings",
    }
    missing = required - set(parameters)
    if missing:
        raise ValueError(
            f"Phi3Small longrope parameters are missing {sorted(missing)}"
        )
    original = parameters["original_max_position_embeddings"]
    if (
        isinstance(original, bool)
        or not isinstance(original, int)
        or original <= 1
    ):
        raise ValueError(
            "Phi3Small longrope original_max_position_embeddings must be an integer > 1"
        )
    width = head_dim // 2
    for name in ("short_factor", "long_factor"):
        factors = parameters[name]
        if not isinstance(factors, (list, tuple)) or len(factors) != width:
            raise ValueError(
                f"Phi3Small longrope {name} must contain {width} finite positive values"
            )
        for value in factors:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(
                    f"Phi3Small longrope {name} must contain {width} finite positive values"
                )
    for name in ("short_mscale", "long_mscale"):
        if name in parameters:
            value = parameters[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"Phi3Small longrope {name} must be a finite number"
                )


class Phi3SmallConfig(ModelingConfig):
    model_type = "phi3small"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        vocab_size=100352,
        max_position_embeddings=8192,
        rope_embedding_base=1_000_000.0,
        rope_position_scale=1.0,
        rope_scaling=None,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_act="gegelu",
        gegelu_limit=20.0,
        gegelu_pad_to_256=True,
        ff_dim_multiplier=None,
        ff_intermediate_size=14336,
        blocksparse_homo_head_pattern=False,
        blocksparse_block_size=64,
        blocksparse_num_local_blocks=16,
        blocksparse_vert_stride=8,
        blocksparse_triton_kernel_block_size=64,
        dense_attention_every_n_layers=2,
        embedding_dropout_prob=0.1,
        attention_dropout_prob=0.0,
        ffn_dropout_prob=0.1,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        mup_use_scaling=True,
        mup_width_multiplier=8.0,
        mup_embedding_multiplier=10.0,
        mup_attn_multiplier=1.0,
        use_cache=True,
        bos_token_id=100257,
        eos_token_id=100257,
        reorder_and_upcast_attn=False,
        pad_sequence_to_multiple_of_64=True,
        rope_parameters=None,
        dummy_token_indices=None,
        layer_types=None,
        tie_word_embeddings=True,
        **kwargs,
    ):
        if ff_dim_multiplier is None and ff_intermediate_size is None:
            raise ValueError("Phi3Small requires ff_dim_multiplier or ff_intermediate_size")
        if ff_dim_multiplier is not None and ff_intermediate_size is not None:
            raise ValueError("Phi3Small accepts only one of ff_dim_multiplier and ff_intermediate_size")
        if hidden_act != "gegelu":
            raise ValueError("Phi3Small only implements hidden_act='gegelu'")
        for name, value in (
            ("num_attention_heads", num_attention_heads),
            ("num_key_value_heads", num_key_value_heads),
            ("blocksparse_block_size", blocksparse_block_size),
            ("blocksparse_vert_stride", blocksparse_vert_stride),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"Phi3Small {name} must be a positive integer")
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        head_dim = hidden_size // num_attention_heads
        if head_dim % 2:
            raise ValueError("Phi3Small rotary embeddings require an even head_dim")

        if ff_intermediate_size is not None:
            intermediate_size = ff_intermediate_size
        else:
            intermediate_size = ff_dim_multiplier * (hidden_size // 3) * 2
            if gegelu_pad_to_256:
                intermediate_size = _next_multiple(intermediate_size, 256)

        if rope_parameters is not None:
            parameters = deepcopy(rope_parameters)
        elif rope_scaling is not None:
            parameters = deepcopy(rope_scaling)
        else:
            parameters = {
                "rope_type": "default",
                "rope_theta": rope_embedding_base,
            }
        if "type" in parameters:
            legacy_type = parameters.pop("type")
            parameters.setdefault("rope_type", legacy_type)
        if "rope_type" not in parameters:
            has_factors = "short_factor" in parameters or "long_factor" in parameters
            parameters["rope_type"] = "longrope" if has_factors else "default"
        if parameters["rope_type"] == "su":
            parameters["rope_type"] = "longrope"
        parameters.setdefault("rope_theta", rope_embedding_base)
        rope_type = parameters.get("rope_type", "default")
        if rope_type not in ("default", "longrope"):
            raise ValueError(f"Unsupported Phi3Small rotary type: {rope_type}")
        if rope_type == "longrope":
            _validate_longrope(parameters, head_dim)
            original = parameters["original_max_position_embeddings"]
            for name, default in (
                ("short_mscale", 1.0),
                (
                    "long_mscale",
                    1.0
                    if max_position_embeddings / original <= 1.0
                    else math.sqrt(
                        1
                        + math.log(max_position_embeddings / original)
                        / math.log(original)
                    ),
                ),
            ):
                value = parameters.get(name, -1)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or value <= 0
                ):
                    parameters[name] = default
        elif set(parameters) - {"rope_type", "rope_theta"}:
            raise ValueError(
                "Phi3Small default rotary parameters only accept rope_type and rope_theta"
            )

        self.max_position_embeddings = max_position_embeddings
        self.rope_embedding_base = rope_embedding_base
        self.rope_position_scale = rope_position_scale
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.gegelu_limit = gegelu_limit
        self.gegelu_pad_to_256 = gegelu_pad_to_256
        self.ff_dim_multiplier = ff_dim_multiplier
        self.ff_intermediate_size = ff_intermediate_size
        self.intermediate_size = intermediate_size
        self.blocksparse_homo_head_pattern = blocksparse_homo_head_pattern
        self.blocksparse_block_size = blocksparse_block_size
        self.blocksparse_num_local_blocks = blocksparse_num_local_blocks
        self.blocksparse_vert_stride = blocksparse_vert_stride
        self.blocksparse_triton_kernel_block_size = blocksparse_triton_kernel_block_size
        self.dense_attention_every_n_layers = dense_attention_every_n_layers
        self.embedding_dropout_prob = embedding_dropout_prob
        self.attention_dropout_prob = attention_dropout_prob
        self.ffn_dropout_prob = ffn_dropout_prob
        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_range = initializer_range
        self.mup_use_scaling = mup_use_scaling
        self.mup_width_multiplier = mup_width_multiplier
        self.mup_embedding_multiplier = mup_embedding_multiplier
        self.mup_attn_multiplier = mup_attn_multiplier
        self.use_cache = use_cache
        self.reorder_and_upcast_attn = reorder_and_upcast_attn
        self.pad_sequence_to_multiple_of_64 = pad_sequence_to_multiple_of_64
        self.rope_parameters = parameters
        self.layer_types = (
            list(layer_types)
            if layer_types is not None
            else ["full_attention"] * num_hidden_layers
        )
        if dummy_token_indices is None:
            dummy_token_indices = tuple(index for index in DUMMY_IDS if index < vocab_size)
        self.dummy_token_indices = tuple(
            sorted({int(index) for index in dummy_token_indices if 0 <= int(index) < vocab_size})
        )
        super().__init__(
            vocab_size=vocab_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
