# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The generation surface the ports build on.

These are re-exports, not copies. Generation owns the decode loop, and its
``GenerationMixin`` constructs the caches the ports accept, so a partial copy
would split class identity. Owning generation is a later step; this module is
the single seam where it will land, so no port imports ``transformers.generation``
directly.
"""

from transformers.generation import (
    BaseStreamer,
    ClassifierFreeGuidanceLogitsProcessor,
    EosTokenCriteria,
    GenerationConfig,
    GenerationMixin,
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
    WhisperTimeStampLogitsProcessor,
)
from transformers.generation.configuration_utils import (
    ALL_CACHE_IMPLEMENTATIONS,
    ALL_STATIC_CACHE_IMPLEMENTATIONS,
    DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS,
    STATIC_CACHE_IMPLEMENTATIONS,
    ContinuousBatchingConfig,
)
from transformers.generation.continuous_batching.cache import PagedAttentionCache
from transformers.generation.logits_process import LOGITS_PROCESSOR_INPUTS_DOCSTRING, WhisperNoSpeechDetection
from transformers.generation.utils import GenerateOutput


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
