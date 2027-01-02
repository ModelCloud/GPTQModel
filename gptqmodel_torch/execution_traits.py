# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bind model-owned execution properties once when creating a dispatcher."""

from dataclasses import dataclass

from .audio_traits import AudioGeneration, audio_generation
from .diffusion_traits import DiffusionTraits
from .media_config import ConditionalInputTraits, conditional_input_traits
from .text_traits import TextTraits, text_traits
from .visual_prompt import VisualPreparation


@dataclass(frozen=True, slots=True, kw_only=True)
class CompileTraits:
    prefill: bool = True
    decode: bool = True


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelExecutionTraits:
    text: TextTraits | None = None
    inputs: ConditionalInputTraits = ConditionalInputTraits()
    visual: VisualPreparation | None = None
    audio: AudioGeneration | None = None
    diffusion: DiffusionTraits | None = None
    compilation: CompileTraits = CompileTraits()

    def __post_init__(self):
        if not isinstance(self.inputs, ConditionalInputTraits) or not isinstance(self.compilation, CompileTraits):
            raise TypeError("Expected ConditionalInputTraits and CompileTraits")
        for value, expected in (
            (self.text, TextTraits), (self.visual, VisualPreparation),
            (self.audio, AudioGeneration), (self.diffusion, DiffusionTraits),
        ):
            if value is not None and not isinstance(value, expected):
                raise TypeError(f"Expected {expected.__name__}")
        if sum(x is not None for x in (self.text, self.audio, self.diffusion)) > 1:
            raise ValueError("Conflicting generation strategies on one head")


def model_execution_traits(model) -> ModelExecutionTraits:
    """Snapshot live declarations without caching state across model changes."""
    return ModelExecutionTraits(
        text=text_traits(model),
        inputs=conditional_input_traits(model),
        visual=getattr(model, "visual_preparation", None),
        audio=audio_generation(model),
        diffusion=getattr(model, "diffusion_traits", None),
        compilation=getattr(model, "compile_traits", CompileTraits()),
    )
