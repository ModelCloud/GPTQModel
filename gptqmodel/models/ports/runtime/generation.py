# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The generation surface the ports build on.

The generation-mode enum, cache-implementation constants, logits processors and
stopping criteria are package-owned in :mod:`runtime.generation_primitives`
(with the remaining logits processors and stopping criteria in
:mod:`runtime.generation_logits` and :mod:`runtime.generation_stopping`).
Streamers are package-owned in :mod:`runtime.generation_streamers` and
re-exported through :mod:`runtime.generation_primitives`. ``GenerationConfig``,
the watermarking configuration objects and ``CompileConfig`` are package-owned
in :mod:`runtime.generation_config`; the generate output dataclasses and union
are package-owned in :mod:`runtime.generation_outputs`; and the decode loop
``GenerationMixin`` is package-owned in :mod:`runtime.generation_mixin`. The
continuous-batching configuration is package-owned in
:mod:`runtime.generation_config` with a compatibility subclass here so
framework continuous batching still accepts it. The paged-attention cache is
package-owned in :mod:`runtime.paged_attention_cache`.
"""

try:
    from transformers.generation import (
        ContinuousBatchingConfig as _FrameworkContinuousBatchingConfig,
    )
except ImportError:
    _FrameworkContinuousBatchingConfig = None

from .generation_config import (
    CompileConfig,
    GenerationConfig,
    SynthIDTextWatermarkingConfig,
    WatermarkingConfig,
)
from .generation_config import (
    ContinuousBatchingConfig as _PackageContinuousBatchingConfig,
)
from .generation_continuous import ContinuousMixin
from .generation_logits import (
    EncoderNoRepeatNGramLogitsProcessor,
    EncoderRepetitionPenaltyLogitsProcessor,
    EpsilonLogitsWarper,
    EtaLogitsWarper,
    ExponentialDecayLengthPenalty,
    ForcedBOSTokenLogitsProcessor,
    ForcedEOSTokenLogitsProcessor,
    InfNanRemoveLogitsProcessor,
    LogitNormalization,
    MinLengthLogitsProcessor,
    MinNewTokensLengthLogitsProcessor,
    NoBadWordsLogitsProcessor,
    PrefixConstrainedLogitsProcessor,
    SequenceBiasLogitsProcessor,
    TopHLogitsWarper,
    TypicalLogitsWarper,
    UnbatchedClassifierFreeGuidanceLogitsProcessor,
)
from .generation_mixin import GenerationMixin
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
    AsyncTextIteratorStreamer,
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
    TextDiffusionStreamer,
    TextIteratorStreamer,
    TextStreamer,
    TopKLogitsWarper,
    TopPLogitsWarper,
    WhisperNoSpeechDetection,
    WhisperTimeStampLogitsProcessor,
)
from .generation_stopping import (
    ConfidenceCriteria,
    MaxTimeCriteria,
    StopStringCriteria,
    validate_stopping_criteria,
)
from .paged_attention_cache import PagedAttentionCache


if _FrameworkContinuousBatchingConfig is not None:

    class ContinuousBatchingConfig(_PackageContinuousBatchingConfig, _FrameworkContinuousBatchingConfig):
        """Package-owned continuous-batching config with framework isinstance compatibility."""

else:

    class ContinuousBatchingConfig(_PackageContinuousBatchingConfig):
        """Package-owned continuous-batching config (framework not installed)."""


__all__ = [
    "ALL_CACHE_IMPLEMENTATIONS",
    "ALL_STATIC_CACHE_IMPLEMENTATIONS",
    "AsyncTextIteratorStreamer",
    "BaseStreamer",
    "ClassifierFreeGuidanceLogitsProcessor",
    "CompileConfig",
    "ConfidenceCriteria",
    "ContinuousBatchingConfig",
    "ContinuousMixin",
    "DEPRECATED_STATIC_CACHE_IMPLEMENTATIONS",
    "EncoderNoRepeatNGramLogitsProcessor",
    "EncoderRepetitionPenaltyLogitsProcessor",
    "EosTokenCriteria",
    "EpsilonLogitsWarper",
    "EtaLogitsWarper",
    "ExponentialDecayLengthPenalty",
    "ForcedBOSTokenLogitsProcessor",
    "ForcedEOSTokenLogitsProcessor",
    "GenerateBeamDecoderOnlyOutput",
    "GenerateBeamEncoderDecoderOutput",
    "GenerateDecoderOnlyOutput",
    "GenerateEncoderDecoderOutput",
    "GenerateOutput",
    "GenerationConfig",
    "GenerationMixin",
    "GenerationMode",
    "InfNanRemoveLogitsProcessor",
    "LOGITS_PROCESSOR_INPUTS_DOCSTRING",
    "LogitNormalization",
    "LogitsProcessor",
    "LogitsProcessorList",
    "MaxLengthCriteria",
    "MaxTimeCriteria",
    "MinLengthLogitsProcessor",
    "MinNewTokensLengthLogitsProcessor",
    "MinPLogitsWarper",
    "NoBadWordsLogitsProcessor",
    "NoRepeatNGramLogitsProcessor",
    "PagedAttentionCache",
    "PrefixConstrainedLogitsProcessor",
    "RepetitionPenaltyLogitsProcessor",
    "STATIC_CACHE_IMPLEMENTATIONS",
    "SequenceBiasLogitsProcessor",
    "StopStringCriteria",
    "StoppingCriteria",
    "StoppingCriteriaList",
    "SuppressTokensAtBeginLogitsProcessor",
    "SynthIDTextWatermarkingConfig",
    "SuppressTokensLogitsProcessor",
    "TemperatureLogitsWarper",
    "TextDiffusionStreamer",
    "TextIteratorStreamer",
    "TextStreamer",
    "TopHLogitsWarper",
    "TopKLogitsWarper",
    "TopPLogitsWarper",
    "TypicalLogitsWarper",
    "UnbatchedClassifierFreeGuidanceLogitsProcessor",
    "WatermarkingConfig",
    "WhisperNoSpeechDetection",
    "WhisperTimeStampLogitsProcessor",
    "validate_stopping_criteria",
]
