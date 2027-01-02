# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bind model-owned execution properties once when creating a dispatcher."""

from dataclasses import dataclass
from enum import Enum

from .audio_traits import AudioGeneration, audio_generation
from .cache_traits import CacheTraits
from .diffusion_traits import DiffusionTraits
from .media_config import ConditionalInputTraits, conditional_input_traits
from .placement_traits import RESIDENT
from .text_traits import TextTraits, text_traits
from .visual_prompt import VisualPreparation


class Objective(str, Enum):
    """Head objective with the corresponding loss registry key."""

    CAUSAL_LM = "ForCausalLM"
    MASKED_LM = "ForMaskedLM"
    QUESTION_ANSWERING = "ForQuestionAnswering"
    SEQUENCE_CLASSIFICATION = "ForSequenceClassification"
    TOKEN_CLASSIFICATION = "ForTokenClassification"
    SEMANTIC_SEGMENTATION = "ForSemanticSegmentation"
    IMAGE_CLASSIFICATION = "ForImageClassification"
    AUDIO_CLASSIFICATION = "ForAudioClassification"
    VIDEO_CLASSIFICATION = "ForVideoClassification"
    CTC = "ForCTC"
    DECISION = "JevForDecision"
    TRANSDUCER = "ParakeetForRNNT"
    DURATION_TRANSDUCER = "ParakeetForTDT"


@dataclass(frozen=True, slots=True, kw_only=True)
class CompileTraits:
    prefill: bool = True
    decode: bool = True
    fullgraph: bool = True


def effective_compile_traits(model) -> CompileTraits:
    """Intersect component capabilities with the current placement and execution policy."""
    if not getattr(model, "placement_traits", RESIDENT).allows_compile:
        return CompileTraits(prefill=False, decode=False, fullgraph=False)
    traits = getattr(model, "compile_traits", CompileTraits())
    policy = getattr(model, "_execution_policy", None)
    if policy is None or not (traits.prefill or traits.decode):
        return traits
    return CompileTraits(
        prefill=traits.prefill and policy.compile_prefill,
        decode=traits.decode and policy.compile_decode,
        fullgraph=traits.fullgraph and policy.fullgraph,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ForwardTraits:
    """Generation inputs and projection controls accepted through wrappers."""

    attention_mask: bool = False
    position_ids: bool = False
    logits_to_keep: bool = False
    mm_encoder_outputs: bool = False
    inputs_embeds: bool = False
    primary_input: str | None = None
    preparation_inputs: frozenset[str] = frozenset()
    decoder_inputs: frozenset[str] = frozenset()

    @property
    def accepted_inputs(self):
        flags = ("attention_mask", "position_ids", "logits_to_keep", "mm_encoder_outputs", "inputs_embeds")
        inputs = {key for key in flags if getattr(self, key)}
        if self.primary_input:
            inputs.add(self.primary_input)
        inputs.update(self.preparation_inputs)
        inputs.update(f"decoder_{key}" for key in self.decoder_inputs)
        return frozenset(inputs)


TOKEN_FORWARD = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, inputs_embeds=True)
MEDIA_FORWARD = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, inputs_embeds=True,
                              mm_encoder_outputs=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelExecutionTraits:
    objective: Objective | None = None
    cache: CacheTraits | None = None
    forward: ForwardTraits | None = None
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
            (self.objective, Objective), (self.cache, CacheTraits), (self.forward, ForwardTraits), (self.text, TextTraits), (self.visual, VisualPreparation),
            (self.audio, AudioGeneration), (self.diffusion, DiffusionTraits),
        ):
            if value is not None and not isinstance(value, expected):
                raise TypeError(f"Expected {expected.__name__}")
        if sum(x is not None for x in (self.text, self.audio, self.diffusion)) > 1:
            raise ValueError("Conflicting generation strategies on one head")


def model_execution_traits(model) -> ModelExecutionTraits:
    """Snapshot live declarations without caching state across model changes."""
    return ModelExecutionTraits(
        objective=getattr(model, "objective", None),
        cache=getattr(model, "cache_traits", None),
        forward=getattr(model, "forward_traits", None),
        text=text_traits(model),
        inputs=conditional_input_traits(model),
        visual=getattr(model, "visual_preparation", None),
        audio=audio_generation(model),
        diffusion=getattr(model, "diffusion_traits", None),
        compilation=effective_compile_traits(model),
    )
