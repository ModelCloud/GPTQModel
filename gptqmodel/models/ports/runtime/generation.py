# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The generation surface the ports build on.

The generation-mode enum, cache-implementation constants, logits processors,
stopping criteria and streamers are package-owned in
:mod:`runtime.generation_primitives`; ``GenerationConfig``, the watermarking
configuration objects and ``CompileConfig`` are package-owned in
:mod:`runtime.generation_config`; the generate output dataclasses and union
are package-owned in :mod:`runtime.generation_outputs`. The continuous-batching
configuration is package-owned in :mod:`runtime.generation_config` with a
compatibility subclass here. The decode loop (``GenerationMixin``) remains
framework-owned until generation itself is package-owned; the paged-attention
cache is package-owned in :mod:`runtime.paged_attention_cache`.
"""

from transformers.generation import (
    ContinuousBatchingConfig as _FrameworkContinuousBatchingConfig,
)
from transformers.generation import (
    GenerationMixin,
)

from .generation_config import (
    CompileConfig,
    GenerationConfig,
    SynthIDTextWatermarkingConfig,
    WatermarkingConfig,
)
from .generation_config import (
    ContinuousBatchingConfig as _PackageContinuousBatchingConfig,
)
from .generation_outputs import (
    GenerateBeamDecoderOnlyOutput,
    GenerateBeamEncoderDecoderOutput,
    GenerateDecoderOnlyOutput,
    GenerateEncoderDecoderOutput,
    GenerateOutput,
)
from .generation_primitives import (
    ALL_CACHE_IMPLEMENTATIONS,
    ALL_STATIC_CACHE_IMPLEMENTATIONS,
    DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS,
    LOGITS_PROCESSOR_INPUTS_DOCSTRING,
    STATIC_CACHE_IMPLEMENTATIONS,
    BaseStreamer,
    ClassifierFreeGuidanceLogitsProcessor,
    EosTokenCriteria,
    GenerationMode,
    LogitsProcessor,
    LogitsProcessorList,
    MaxLengthCriteria,
    MinPLogitsWarper,
    NoRepeatNGramLogitsProcessor,
    RepetitionPenaltyLogitsProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
    SuppressTokensAtBeginLogitsProcessor,
    SuppressTokensLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
    WhisperNoSpeechDetection,
    WhisperTimeStampLogitsProcessor,
)
from .paged_attention_cache import PagedAttentionCache


class ContinuousBatchingConfig(_PackageContinuousBatchingConfig, _FrameworkContinuousBatchingConfig):
    """Package-owned continuous-batching config with framework isinstance compatibility."""


__all__ = [
    "ALL_CACHE_IMPLEMENTATIONS",
    "ALL_STATIC_CACHE_IMPLEMENTATIONS",
    "BaseStreamer",
    "ClassifierFreeGuidanceLogitsProcessor",
    "CompileConfig",
    "ContinuousBatchingConfig",
    "DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS",
    "EosTokenCriteria",
    "GenerateBeamDecoderOnlyOutput",
    "GenerateBeamEncoderDecoderOutput",
    "GenerateDecoderOnlyOutput",
    "GenerateEncoderDecoderOutput",
    "GenerateOutput",
    "GenerationConfig",
    "GenerationMixin",
    "GenerationMode",
    "LOGITS_PROCESSOR_INPUTS_DOCSTRING",
    "LogitsProcessor",
    "LogitsProcessorList",
    "MaxLengthCriteria",
    "MinPLogitsWarper",
    "NoRepeatNGramLogitsProcessor",
    "PagedAttentionCache",
    "RepetitionPenaltyLogitsProcessor",
    "STATIC_CACHE_IMPLEMENTATIONS",
    "StoppingCriteria",
    "StoppingCriteriaList",
    "SuppressTokensAtBeginLogitsProcessor",
    "SynthIDTextWatermarkingConfig",
    "SuppressTokensLogitsProcessor",
    "TemperatureLogitsWarper",
    "TopKLogitsWarper",
    "TopPLogitsWarper",
    "WatermarkingConfig",
    "WhisperNoSpeechDetection",
    "WhisperTimeStampLogitsProcessor",
]
