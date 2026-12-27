# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the Step3-VL-10B / Step Robotics family."""

from __future__ import annotations

from typing import Any

from huggingface_hub.dataclasses import strict

from ..configuration import ModelingConfig
from ..native.qwen3.configuration_qwen3 import Qwen3Config


def _positive_int(name: str, value: int) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _positive_float(name: str, value: float) -> float:
    value = float(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _parse_bool(value, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"{name} must be a boolean, got {value!r}")


@strict
class StepRoboticsTextConfig(Qwen3Config):
    """Qwen3 text configuration with the Step3-VL-10B published defaults."""

    model_type = "qwen3"

    vocab_size: int = 151936
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int | None = 8
    head_dim: int = 128
    max_position_embeddings: int = 65536
    default_theta = 1_000_000.0
    bos_token_id: int | None = 151643
    eos_token_id: int | list[int] | None = (151643, 151645, 151679)
    pad_token_id: int | None = None


class StepRoboticsVisionConfig(ModelingConfig):
    """CLIP-style vision tower used by Step3-VL-10B."""

    model_type = "step_robotics_vision"
    attribute_map = {
        "layers": "layers_hidden",
        "heads": "attention_heads",
        "width": "hidden_size",
    }

    def __init__(
        self,
        width: int = 1536,
        layers: int = 47,
        heads: int = 16,
        num_channels: int = 3,
        image_size: int = 728,
        patch_size: int = 14,
        mlp_ratio: float = 8960 / 1536,
        hidden_act: str = "quick_gelu",
        ls_init_value: float = 0.1,
        vision_select_layer: int = -1,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        self.hidden_size = _positive_int("vision width", width)
        self.layers_hidden = _positive_int("vision layers", layers)
        self.attention_heads = _positive_int("vision heads", heads)
        self.num_channels = _positive_int("vision channels", num_channels)
        self.image_size = _positive_int("vision image_size", image_size)
        self.patch_size = _positive_int("vision patch_size", patch_size)
        if self.hidden_size % self.attention_heads:
            raise ValueError("vision width must be divisible by heads")
        if self.hidden_size % (4 * self.attention_heads):
            raise ValueError("vision head width must be divisible by four")
        self.mlp_ratio = _positive_float("vision mlp_ratio", mlp_ratio)
        self.hidden_act = hidden_act
        self.ls_init_value = float(ls_init_value)
        self.vision_select_layer = int(vision_select_layer)
        self.initializer_range = _positive_float("initializer_range", initializer_range)
        super().__init__(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        for canonical in (
            "hidden_size",
            "layers_hidden",
            "attention_heads",
            "num_channels",
        ):
            data.pop(canonical, None)
        data.update(
            width=self.hidden_size,
            layers=self.layers_hidden,
            heads=self.attention_heads,
            num_channels=self.num_channels,
            image_size=self.image_size,
            patch_size=self.patch_size,
            mlp_ratio=self.mlp_ratio,
            hidden_act=self.hidden_act,
            ls_init_value=self.ls_init_value,
            vision_select_layer=self.vision_select_layer,
        )
        return data


class StepRoboticsConfig(ModelingConfig):
    """Composite configuration for the Step3-VL-10B multimodal model."""

    model_type = "step_robotics"
    sub_configs = {
        "text_config": StepRoboticsTextConfig,
        "vision_config": StepRoboticsVisionConfig,
    }
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_id: int = 151679,
        projector_bias: bool = False,
        vision_select_layer: int = -1,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.text_config = self._component("text_config", text_config)
        self.vision_config = self._component("vision_config", vision_config)
        self.image_token_id = int(image_token_id)
        self.projector_bias = _parse_bool(projector_bias, "projector_bias")
        self.vision_select_layer = int(vision_select_layer)
        self.bos_token_id = self.text_config.bos_token_id if bos_token_id is None else bos_token_id
        self.eos_token_id = self.text_config.eos_token_id if eos_token_id is None else eos_token_id
        self.pad_token_id = self.text_config.pad_token_id if pad_token_id is None else pad_token_id
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def _component(self, field: str, value):
        if value is None:
            return self.sub_configs[field]()
        if isinstance(value, self.sub_configs[field]):
            return value
        if isinstance(value, dict):
            return self.sub_configs[field](**value)
        raise ValueError(f"{field} must be a mapping or config instance")

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["text_config"] = self.text_config.to_dict()
        data["vision_config"] = self.vision_config.to_dict()
        return data


Step3VL10BConfig = StepRoboticsConfig
StepVLConfig = StepRoboticsConfig

__all__ = [
    "Step3VL10BConfig",
    "StepRoboticsConfig",
    "StepRoboticsTextConfig",
    "StepRoboticsVisionConfig",
    "StepVLConfig",
]
