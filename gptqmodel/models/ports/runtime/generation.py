# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The generation surface the ports build on.

The generation-mode enum, cache-implementation constants, logits processors,
stopping criteria and streamers are package-owned in
:mod:`runtime.generation_primitives`. The decode loop (``GenerationMixin``),
``GenerationConfig``, the continuous-batching config/cache objects and the
generate output union stay framework-owned until generation itself is
package-owned.
"""

from transformers.generation import (
    GenerationConfig,
    GenerationMixin,
)
from transformers.generation.configuration_utils import (
    ContinuousBatchingConfig,
)
from transformers.generation.continuous_batching.cache import PagedAttentionCache
from transformers.generation.utils import GenerateOutput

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


__all__ = [
    "ALL_CACHE_IMPLEMENTATIONS",
    "ALL_STATIC_CACHE_IMPLEMENTATIONS",
    "BaseStreamer",
    "ClassifierFreeGuidanceLogitsProcessor",
    "ContinuousBatchingConfig",
    "DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS",
    "EosTokenCriteria",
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
    "SuppressTokensLogitsProcessor",
    "TemperatureLogitsWarper",
    "TopKLogitsWarper",
    "TopPLogitsWarper",
    "WhisperNoSpeechDetection",
    "WhisperTimeStampLogitsProcessor",
]
