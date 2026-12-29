# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step3-VL-10B / Step Robotics multimodal model port."""

from .configuration_step_robotics import (
    Step3VL10BConfig,
    StepRoboticsConfig,
    StepRoboticsTextConfig,
    StepRoboticsVisionConfig,
    StepVLConfig,
)
from .modeling_step_robotics import (
    Step3VL10BForCausalLM,
    Step3VLModel,
    StepRoboticsVisionModel,
    StepVLForConditionalGeneration,
)
from .tokenization_step_robotics import Step3VLTokenizer


def __getattr__(name: str):
    if name == "Step3VLImageProcessor":
        from .image_processing_step_robotics import Step3VLImageProcessor

        return Step3VLImageProcessor
    if name == "Step3VLProcessor":
        from .processing_step_robotics import Step3VLProcessor

        return Step3VLProcessor
    raise AttributeError(name)


__all__ = [
    "Step3VL10BConfig",
    "Step3VL10BForCausalLM",
    "Step3VLImageProcessor",
    "Step3VLModel",
    "Step3VLProcessor",
    "Step3VLTokenizer",
    "StepRoboticsConfig",
    "StepRoboticsTextConfig",
    "StepRoboticsVisionConfig",
    "StepRoboticsVisionModel",
    "StepVLConfig",
    "StepVLForConditionalGeneration",
]
