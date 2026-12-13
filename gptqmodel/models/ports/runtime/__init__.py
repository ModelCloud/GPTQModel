# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned modeling primitives shared by every port.

These replace the ``transformers.modeling_*`` helper modules that modeling code
used to import: attention backends, gradient checkpointing, flash-attention
kwargs, the output dataclasses and the KV cache primitives. Modeling code
imports from here, never from ``transformers.modeling_*`` or
``transformers.cache_utils``.
"""

from transformers.utils import ModelOutput

from .attention import ALL_ATTENTION_FUNCTIONS, AttentionInterface, slice_logits_to_keep
from .base import PreTrainedAudioTokenizerBase, PreTrainedModel, load_checkpoint
from .cache import (
    Cache,
    CacheLayerMixin,
    DynamicCache,
    DynamicLayer,
    EncoderDecoderCache,
    KVSharingDict,
    LinearAttentionLayer,
    StaticCache,
    StaticLayer,
)
from .kwargs import FlashAttentionKwargs
from .layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from .outputs import (
    BaseModelOutput,
    BaseModelOutputWithNoAttention,
    BaseModelOutputWithPast,
    BaseModelOutputWithPastAndCrossAttentions,
    BaseModelOutputWithPooling,
    BaseModelOutputWithPoolingAndCrossAttentions,
    CausalLMOutput,
    CausalLMOutputWithCrossAttentions,
    CausalLMOutputWithPast,
    ImageClassifierOutput,
    MaskedLMOutput,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    MultipleChoiceModelOutput,
    QuestionAnsweringModelOutput,
    Seq2SeqLMOutput,
    Seq2SeqModelOutput,
    Seq2SeqQuestionAnsweringModelOutput,
    Seq2SeqSequenceClassifierOutput,
    SequenceClassifierOutput,
    SequenceClassifierOutputWithPast,
    TokenClassifierOutput,
)


__all__ = [
    "ModelOutput",
    "ALL_ATTENTION_FUNCTIONS",
    "AttentionInterface",
    "slice_logits_to_keep",
    "PreTrainedAudioTokenizerBase",
    "PreTrainedModel",
    "load_checkpoint",
    "Cache",
    "CacheLayerMixin",
    "DynamicCache",
    "DynamicLayer",
    "EncoderDecoderCache",
    "KVSharingDict",
    "LinearAttentionLayer",
    "StaticCache",
    "StaticLayer",
    "FlashAttentionKwargs",
    "GradientCheckpointingLayer",
    "GenericForQuestionAnswering",
    "GenericForSequenceClassification",
    "GenericForTokenClassification",
    "BaseModelOutput",
    "BaseModelOutputWithPooling",
    "BaseModelOutputWithPast",
    "BaseModelOutputWithPastAndCrossAttentions",
    "BaseModelOutputWithPoolingAndCrossAttentions",
    "BaseModelOutputWithNoAttention",
    "CausalLMOutput",
    "CausalLMOutputWithPast",
    "CausalLMOutputWithCrossAttentions",
    "MoeModelOutputWithPast",
    "MoeCausalLMOutputWithPast",
    "SequenceClassifierOutput",
    "SequenceClassifierOutputWithPast",
    "TokenClassifierOutput",
    "MaskedLMOutput",
    "ImageClassifierOutput",
    "MultipleChoiceModelOutput",
    "QuestionAnsweringModelOutput",
    "Seq2SeqModelOutput",
    "Seq2SeqLMOutput",
    "Seq2SeqSequenceClassifierOutput",
    "Seq2SeqQuestionAnsweringModelOutput",
    "MultimodalBaseModelOutputWithPast",
    "MultimodalCausalLMOutputWithPast",
    "MultimodalMoeBaseModelOutputWithPast",
    "MultimodalMoeCausalLMOutputWithPast",
]
