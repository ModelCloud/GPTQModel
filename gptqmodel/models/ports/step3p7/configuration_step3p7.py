# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalized configuration for Step-3.7-Flash text, vision and composite models."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..configuration import ModelingConfig
from ..runtime import PreTrainedConfig
from .configuration_text_step3p7 import Step3p7TextBaseConfig


_VISION_MODEL_TYPES = {"step3p5_vision", "perception_encoder"}
_MLP_LAYER_TYPES = {"dense", "sparse"}
_ROPE_TYPES = {"axial", "default"}


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    raise ValueError(f"{name} must be a boolean or 'true'/'false' string, got {value!r}")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _positive_float(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


class Step3p7TextConfig(Step3p7TextBaseConfig):
    """Step-3.7 text decoder config; serializes under the nested ``step3p5`` tag."""

    model_type = "step3p5"

    def __init__(self, **kwargs):
        kwargs = dict(kwargs)
        raw_per_layer = kwargs.pop("per_layer_config", None)
        num_sliding_heads = kwargs.pop("num_sliding_attention_heads", None)
        n_routed_experts = kwargs.pop("n_routed_experts", None)
        num_experts_per_tok = kwargs.pop("num_experts_per_tok", None)
        mlp_layer_types = kwargs.pop("mlp_layer_types", None)
        attention_bias = kwargs.pop("attention_bias", False)
        mlp_bias = kwargs.pop("mlp_bias", False)

        kwargs.setdefault("vocab_size", 128815)
        kwargs.setdefault("pad_token_id", 1)
        if "max_seq_len" not in kwargs and "max_position_embeddings" not in kwargs:
            kwargs["max_seq_len"] = 128000
            kwargs["max_position_embeddings"] = 128000

        if attention_bias:
            raise ValueError("Step3p7 text attention_bias=True is not supported")
        if mlp_bias:
            raise ValueError("Step3p7 text mlp_bias=True is not supported")

        if n_routed_experts is not None:
            _positive_int(n_routed_experts, "n_routed_experts")
            moe_num_experts = kwargs.get("moe_num_experts")
            experts = kwargs.get("experts")
            if moe_num_experts is not None and moe_num_experts != n_routed_experts:
                raise ValueError(
                    f"Conflicting n_routed_experts={n_routed_experts} and "
                    f"moe_num_experts={moe_num_experts}"
                )
            if experts is not None and experts != n_routed_experts:
                raise ValueError(
                    f"Conflicting n_routed_experts={n_routed_experts} and experts={experts}"
                )
            kwargs["moe_num_experts"] = n_routed_experts

        if num_experts_per_tok is not None:
            _positive_int(num_experts_per_tok, "num_experts_per_tok")
            for existing_name in ("moe_top_k", "experts_per_token"):
                existing = kwargs.get(existing_name)
                if existing is not None and existing != num_experts_per_tok:
                    raise ValueError(
                        f"Conflicting num_experts_per_tok={num_experts_per_tok} and "
                        f"{existing_name}={existing}"
                    )
            kwargs["moe_top_k"] = num_experts_per_tok

        num_hidden_layers = kwargs.get("num_hidden_layers", 45)
        num_nextn = kwargs.get("num_nextn_predict_layers", 0)
        layer_types = kwargs.get("layer_types")
        if layer_types is not None:
            layer_types = list(layer_types)

        if mlp_layer_types is not None:
            if not isinstance(mlp_layer_types, Sequence) or isinstance(
                mlp_layer_types, (str, bytes)
            ):
                raise ValueError("mlp_layer_types must be a sequence")
            mlp_types = list(mlp_layer_types)
            if len(mlp_types) not in {num_hidden_layers, num_hidden_layers + num_nextn}:
                raise ValueError(
                    f"mlp_layer_types must have length {num_hidden_layers} or "
                    f"{num_hidden_layers + num_nextn}, got {len(mlp_types)}"
                )
            unknown = [value for value in mlp_types if value not in _MLP_LAYER_TYPES]
            if unknown:
                raise ValueError(f"Unsupported mlp_layer_types entries: {unknown!r}")
            sparse_layers = [
                index
                for index, value in enumerate(mlp_types[:num_hidden_layers])
                if value == "sparse"
            ]
            sparse_enum = ",".join(str(index) for index in sparse_layers)
            existing = kwargs.get("moe_layers_enum")
            if existing is not None:
                existing_values = (
                    [int(item.strip()) for item in existing.split(",") if item.strip()]
                    if isinstance(existing, str)
                    else list(existing)
                )
                if sorted(existing_values) != sparse_layers:
                    raise ValueError("mlp_layer_types and moe_layers_enum disagree")
            kwargs["moe_layers_enum"] = sparse_enum

        other = kwargs.get("attention_other_setting")
        if other is not None:
            if not isinstance(other, Mapping):
                raise ValueError("attention_other_setting must be a mapping")
            other = dict(other)

        base_heads = kwargs.get("num_attention_heads", 64)
        base_groups = kwargs.get(
            "num_attention_groups", kwargs.get("num_key_value_heads", 8)
        )
        base_head_dim = kwargs.get("head_dim", 128)
        sliding_values: dict[str, Any] = {}

        if raw_per_layer is not None:
            if not isinstance(raw_per_layer, Mapping):
                raise ValueError("per_layer_config must be a mapping")
            for layer_index, overrides in raw_per_layer.items():
                try:
                    index = int(layer_index)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid per_layer_config index {layer_index!r}"
                    ) from error
                if index < 0 or index >= num_hidden_layers:
                    raise ValueError(
                        f"per_layer_config index {index} is outside [0, {num_hidden_layers})"
                    )
                if not isinstance(overrides, Mapping):
                    raise ValueError(f"per_layer_config[{index}] must be a mapping")
                layer_type = (
                    layer_types[index]
                    if layer_types is not None and index < len(layer_types)
                    else None
                )
                if layer_type not in {None, "sliding_attention"}:
                    continue
                heads = overrides.get("num_attention_heads")
                groups = overrides.get(
                    "num_attention_groups", overrides.get("num_key_value_heads")
                )
                head_dim = overrides.get("head_dim")
                for name, value in (
                    ("num_attention_heads", heads),
                    ("num_attention_groups", groups),
                    ("head_dim", head_dim),
                ):
                    if value is None:
                        continue
                    if name in sliding_values and sliding_values[name] != value:
                        raise ValueError(
                            f"Sliding attention {name} disagrees across "
                            f"per_layer_config: {sliding_values[name]!r} vs {value!r}"
                        )
                    sliding_values[name] = value

        if num_sliding_heads is not None:
            _positive_int(num_sliding_heads, "num_sliding_attention_heads")
            previous = sliding_values.get("num_attention_heads")
            if previous is not None and previous != num_sliding_heads:
                raise ValueError(
                    f"Conflicting num_sliding_attention_heads={num_sliding_heads} and "
                    f"per_layer_config heads={previous}"
                )
            sliding_values["num_attention_heads"] = num_sliding_heads

        if other is not None:
            normalized_other = {
                "attention_type": other.get("attention_type", "sliding_attention"),
                "num_attention_heads": other.get("num_attention_heads", base_heads),
                "num_attention_groups": other.get(
                    "num_attention_groups", base_groups
                ),
                "head_dim": other.get("head_dim", base_head_dim),
            }
            if "true_head_dim" in other:
                normalized_other["true_head_dim"] = other["true_head_dim"]
            for name, value in sliding_values.items():
                if name in normalized_other and normalized_other[name] != value:
                    raise ValueError(
                        f"Conflicting attention_other_setting.{name}="
                        f"{normalized_other[name]!r} and sliding override {value!r}"
                    )
                normalized_other[name] = value
            kwargs["attention_other_setting"] = normalized_other
        elif sliding_values:
            kwargs["attention_other_setting"] = {
                "attention_type": "sliding_attention",
                "num_attention_heads": sliding_values.get(
                    "num_attention_heads", base_heads
                ),
                "num_attention_groups": sliding_values.get(
                    "num_attention_groups", base_groups
                ),
                "head_dim": sliding_values.get("head_dim", base_head_dim),
            }

        super().__init__(**kwargs)
        self.attention_bias = False
        self.mlp_bias = False
        self.n_routed_experts = self.moe_num_experts
        self._source_per_layer_config = (
            copy.deepcopy(dict(raw_per_layer)) if raw_per_layer is not None else None
        )

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        source = data.pop("_source_per_layer_config", None)
        if source is not None:
            data["per_layer_config"] = source
        else:
            data.pop("per_layer_config", None)
        data["n_routed_experts"] = self.moe_num_experts
        data["attention_bias"] = False
        data["mlp_bias"] = False
        return data


class Step3p7VisionConfig(ModelingConfig):
    """Vision encoder configuration preserving the released nested tag."""

    model_type = "step3p5_vision"

    def __init__(
        self,
        *,
        hidden_size: int | None = None,
        width: int | None = None,
        num_hidden_layers: int | None = None,
        layers: int | None = None,
        num_attention_heads: int | None = None,
        heads: int | None = None,
        intermediate_size: int | None = None,
        mlp_ratio: float | None = None,
        layer_scale_init_value: float | None = None,
        ls_init_value: float | None = None,
        image_size: int = 728,
        patch_size: int = 14,
        num_channels: int = 3,
        hidden_act: str = "quick_gelu",
        layer_norm_eps: float = 1e-5,
        attention_dropout: float = 0.0,
        rope_parameters: Mapping[str, Any] | None = None,
        rope_theta: float | None = None,
        rope_type: str | None = None,
        max_position_embeddings: int = 2704,
        pool_type: str = "none",
        output_dim: int | None = None,
        use_cls_token: bool = False,
        use_ln_pre: bool = True,
        use_ln_post: bool = False,
        initializer_range: float = 0.02,
        model_type: str | None = None,
        **kwargs,
    ):
        if hidden_size is not None and width is not None and hidden_size != width:
            raise ValueError(f"Conflicting hidden_size={hidden_size} and width={width}")
        if (
            num_hidden_layers is not None
            and layers is not None
            and num_hidden_layers != layers
        ):
            raise ValueError(
                f"Conflicting num_hidden_layers={num_hidden_layers} and layers={layers}"
            )
        if (
            num_attention_heads is not None
            and heads is not None
            and num_attention_heads != heads
        ):
            raise ValueError(
                f"Conflicting num_attention_heads={num_attention_heads} and heads={heads}"
            )
        if (
            layer_scale_init_value is not None
            and ls_init_value is not None
            and layer_scale_init_value != ls_init_value
        ):
            raise ValueError(
                f"Conflicting layer_scale_init_value={layer_scale_init_value} and "
                f"ls_init_value={ls_init_value}"
            )

        hidden = _positive_int(
            hidden_size
            if hidden_size is not None
            else width if width is not None else 1536,
            "vision hidden_size",
        )
        depth = _positive_int(
            num_hidden_layers
            if num_hidden_layers is not None
            else layers if layers is not None else 47,
            "vision num_hidden_layers",
        )
        attention_heads = _positive_int(
            num_attention_heads
            if num_attention_heads is not None
            else heads if heads is not None else 16,
            "vision num_attention_heads",
        )
        if hidden % attention_heads:
            raise ValueError("vision hidden_size must be divisible by attention heads")

        default_ratio = 8960 / 1536
        if mlp_ratio is None:
            if intermediate_size is not None:
                ratio = float(intermediate_size) / hidden
            else:
                ratio = default_ratio
        else:
            ratio = _positive_float(mlp_ratio, "vision mlp_ratio")
        hidden_mlp = int(math.floor(hidden * ratio))
        if intermediate_size is not None:
            intermediate = _positive_int(intermediate_size, "vision intermediate_size")
            if hidden_mlp != intermediate:
                raise ValueError(
                    f"vision intermediate_size={intermediate} conflicts with "
                    f"floor(hidden_size * mlp_ratio)={hidden_mlp}"
                )
        else:
            intermediate = hidden_mlp
        if intermediate <= 0:
            raise ValueError("vision intermediate_size must be positive")

        scale = (
            layer_scale_init_value
            if layer_scale_init_value is not None
            else ls_init_value
        )
        if scale is None:
            scale = 0.1
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise ValueError(f"vision layer scale must be numeric, got {scale!r}")

        if rope_parameters is not None:
            if not isinstance(rope_parameters, Mapping):
                raise ValueError("vision rope_parameters must be a mapping")
            params = dict(rope_parameters)
            if rope_theta is not None and params.get("rope_theta", rope_theta) != rope_theta:
                raise ValueError("vision rope_theta conflicts with rope_parameters")
            if rope_type is not None and params.get("rope_type", rope_type) != rope_type:
                raise ValueError("vision rope_type conflicts with rope_parameters")
            rope_theta = params.get("rope_theta", rope_theta)
            rope_type = params.get("rope_type", rope_type)
        if rope_theta is None:
            rope_theta = 10_000.0
        if rope_type is None:
            rope_type = "axial"
        rope_theta = _positive_float(rope_theta, "vision rope_theta")
        if rope_type not in _ROPE_TYPES:
            raise ValueError(f"Unsupported vision rope_type {rope_type!r}")

        if model_type is not None and model_type not in _VISION_MODEL_TYPES:
            raise ValueError(f"Unsupported Step3p7 vision model_type {model_type!r}")

        self.hidden_size = hidden
        self.layers_hidden = depth
        self.attention_heads = attention_heads
        self.image_size = _positive_int(image_size, "vision image_size")
        self.patch_size = _positive_int(patch_size, "vision patch_size")
        self.num_channels = _positive_int(num_channels, "vision num_channels")
        self.hidden_act = hidden_act
        self.mlp_ratio = float(ratio)
        self.intermediate_size = intermediate
        self.layer_norm_eps = float(layer_norm_eps)
        self.attention_dropout = float(attention_dropout)
        self.layer_scale_init_value = float(scale)
        self.rope_theta = float(rope_theta)
        self.rope_type = str(rope_type)
        self.rope_parameters = {
            "rope_theta": self.rope_theta,
            "rope_type": self.rope_type,
        }
        self.max_position_embeddings = _positive_int(
            max_position_embeddings, "vision max_position_embeddings"
        )
        self.pool_type = pool_type
        self.output_dim = output_dim
        self.use_cls_token = _parse_bool(use_cls_token, "use_cls_token")
        self.use_ln_pre = _parse_bool(use_ln_pre, "use_ln_pre")
        self.use_ln_post = _parse_bool(use_ln_post, "use_ln_post")
        self.initializer_range = _positive_float(
            initializer_range, "initializer_range"
        )
        self._model_type_tag = model_type or type(self).model_type
        super().__init__(**kwargs)
        self.model_type = self._model_type_tag

    @property
    def width(self) -> int:
        return self.hidden_size

    @property
    def layers(self) -> int:
        return self.layers_hidden

    @property
    def heads(self) -> int:
        return self.attention_heads

    @property
    def ls_init_value(self) -> float:
        return self.layer_scale_init_value

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.pop("_model_type_tag", None)
        data["model_type"] = self._model_type_tag
        for alias in (
            "width",
            "layers",
            "heads",
            "ls_init_value",
            "layer_scale_init_value",
        ):
            data.pop(alias, None)
        data.update(
            {
                "hidden_size": self.hidden_size,
                "num_hidden_layers": self.layers_hidden,
                "num_attention_heads": self.attention_heads,
                "intermediate_size": self.intermediate_size,
                "mlp_ratio": self.mlp_ratio,
                "layer_scale_init_value": self.layer_scale_init_value,
                "image_size": self.image_size,
                "patch_size": self.patch_size,
                "num_channels": self.num_channels,
                "hidden_act": self.hidden_act,
                "layer_norm_eps": self.layer_norm_eps,
                "attention_dropout": self.attention_dropout,
                "rope_parameters": dict(self.rope_parameters),
                "max_position_embeddings": self.max_position_embeddings,
                "pool_type": self.pool_type,
                "output_dim": self.output_dim,
                "use_cls_token": self.use_cls_token,
                "use_ln_pre": self.use_ln_pre,
                "use_ln_post": self.use_ln_post,
                "initializer_range": self.initializer_range,
            }
        )
        return data


class Step3p7Config(ModelingConfig):
    """Composite Step-3.7-Flash configuration."""

    model_type = "step3p7"
    architectures = ["Step3p7ForConditionalGeneration"]
    sub_configs = {
        "text_config": Step3p7TextConfig,
        "vision_config": Step3p7VisionConfig,
    }

    def __init__(
        self,
        text_config: Step3p7TextConfig | dict[str, Any] | None = None,
        vision_config: Step3p7VisionConfig | dict[str, Any] | None = None,
        projector_bias: bool = False,
        image_token_id: int = 151679,
        image_token_len: int = 169,
        patch_token_len: int = 81,
        understand_projector_stride: int = 2,
        use_im_start_end: bool | str = "true",
        im_start_token: str = "<im_start>",
        im_end_token: str = "<im_end>",
        im_patch_token: str = "<im_patch>",
        vision_select_layer: int = -1,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.text_config = self._component(text_config, Step3p7TextConfig)
        self.vision_config = self._component(vision_config, Step3p7VisionConfig)
        self.projector_bias = _parse_bool(projector_bias, "projector_bias")
        self.image_token_id = _positive_int(image_token_id, "image_token_id")
        self.image_token_len = _positive_int(image_token_len, "image_token_len")
        self.patch_token_len = _positive_int(patch_token_len, "patch_token_len")
        self.understand_projector_stride = _positive_int(
            understand_projector_stride, "understand_projector_stride"
        )
        self.use_im_start_end = _parse_bool(use_im_start_end, "use_im_start_end")
        self.im_start_token = im_start_token
        self.im_end_token = im_end_token
        self.im_patch_token = im_patch_token
        self.vision_select_layer = int(vision_select_layer)
        self.tie_word_embeddings = _parse_bool(
            tie_word_embeddings, "tie_word_embeddings"
        )
        if self.tie_word_embeddings:
            self.text_config.tie_word_embeddings = True
        super().__init__(**kwargs)

    @staticmethod
    def _component(value, config_class):
        if isinstance(value, PreTrainedConfig):
            return value
        return config_class(**(value or {}))

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["text_config"] = self.text_config.to_dict()
        data["vision_config"] = self.vision_config.to_dict()
        data["use_im_start_end"] = "true" if self.use_im_start_end else "false"
        return data


__all__ = [
    "Step3p7Config",
    "Step3p7TextConfig",
    "Step3p7VisionConfig",
]
