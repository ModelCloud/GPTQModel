# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned modeling primitives shared by every port.

These replace the ``transformers.modeling_*`` helper modules that modeling code
used to import: attention backends, gradient checkpointing, flash-attention
kwargs and the output dataclasses. Modeling code imports from here, never from
``transformers.modeling_*``.
"""

from transformers.utils import ModelOutput

from . import initialization
from .attention import ALL_ATTENTION_FUNCTIONS, AttentionInterface, slice_logits_to_keep
from .base import PreTrainedAudioTokenizerBase, PreTrainedModel, load_checkpoint
from .compiler import is_torchdynamo_compiling, is_tracing, torch_compilable_check, torch_int
from .decorators import can_return_tuple, deprecate_attr, deprecate_kwarg, merge_with_config_defaults
from .generic import (
    ExplicitEnum,
    PaddingStrategy,
    TensorType,
    is_flash_attention_requested,
    maybe_autocast,
)
from .kwargs import FlashAttentionKwargs, TransformersKwargs, Unpack, accepts_precomputed_kwargs
from .layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from .output_capturing import (
    OutputRecorder,
    capture_outputs,
    install_all_output_capturing_hooks,
    maybe_install_capturing_hooks,
    resolve_hidden_states_indices,
    select_hidden_states,
    selected_hidden_states,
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
from .vision import (
    get_max_seqlen,
    get_vision_attention_seqlens,
    get_vision_cu_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_merged_shape,
    get_vision_nearest_position_ids,
    get_vision_position_ids,
    get_vision_window_index,
)


__all__ = [
    "ModelOutput",
    "ALL_ATTENTION_FUNCTIONS",
    "AttentionInterface",
    "slice_logits_to_keep",
    "PreTrainedAudioTokenizerBase",
    "PreTrainedModel",
    "load_checkpoint",
    "FlashAttentionKwargs",
    "TransformersKwargs",
    "Unpack",
    "accepts_precomputed_kwargs",
    "can_return_tuple",
    "deprecate_attr",
    "deprecate_kwarg",
    "merge_with_config_defaults",
    "ExplicitEnum",
    "PaddingStrategy",
    "TensorType",
    "initialization",
    "get_max_seqlen",
    "get_vision_attention_seqlens",
    "get_vision_cu_seqlens",
    "get_vision_interpolation_indices_and_weights",
    "get_vision_merged_shape",
    "get_vision_nearest_position_ids",
    "get_vision_position_ids",
    "get_vision_window_index",
    "is_flash_attention_requested",
    "maybe_autocast",
    "is_torchdynamo_compiling",
    "is_tracing",
    "torch_compilable_check",
    "torch_int",
    "OutputRecorder",
    "capture_outputs",
    "select_hidden_states",
    "selected_hidden_states",
    "resolve_hidden_states_indices",
    "maybe_install_capturing_hooks",
    "install_all_output_capturing_hooks",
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
