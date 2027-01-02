# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Wav2Vec2-BERT's relative-key Conformer encoder and strided CTC adapter."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, SDPA
from gptqmodel_torch.execution_traits import ForwardTraits, Objective

from ..model_entry import TypedModelBase
from ..runtime import (
    BaseModelOutput,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..seamless_m4t.modeling import SeamlessM4TFeatureProjection, SeamlessM4TSubsampler
from ..speech_to_text.modeling import Speech2TextMLP
from ..wav2vec2.modeling import (
    Wav2Vec2BaseModelOutput,
    Wav2Vec2ForAudioFrameClassification,
    Wav2Vec2ForCTC,
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2MaskEmbedding,
)
from ..wav2vec2.xvector import XVectorModel
from ..wav2vec2_conformer.modeling import (
    Wav2Vec2ConformerAttn,
    Wav2Vec2ConformerConvolution,
    Wav2Vec2ConformerEncoderLayer,
)
from .configuration import Wav2Vec2BertConfig


class Wav2Vec2BertRelativePositions(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.left = config.relative_left
        self.right = config.relative_right

    def forward(self, state):
        frames = torch.arange(state.size(1), device=state.device)
        return (frames[None, :] - frames[:, None]).clamp(-self.left, self.right) + self.left


class Wav2Vec2BertAttn(Wav2Vec2ConformerAttn):
    def _init_relative_positions(self, config):
        self.relative_left = config.relative_left
        self.relative_right = config.relative_right
        self.relative_key_embedding = nn.Embedding(self.relative_left + self.relative_right + 1, self.head_dim)

    def relative_bias(self, q, positions):
        batch, heads, queries, _ = q.shape
        keys = positions.shape[-1]
        bias = q.new_zeros((batch, heads, queries, keys))
        embedding = self.relative_key_embedding.weight.to(q.dtype)
        for offset in range(-self.relative_left + 1, self.relative_right):
            start = max(0, -offset)
            stop = min(queries, keys - offset)
            if start >= stop:
                continue
            rows = torch.arange(start, stop, device=q.device)
            values = (q[:, :, start:stop] * embedding[offset + self.relative_left]).sum(-1)
            bias[:, :, rows, rows + offset] = values.mul_(self.scaling)
        left_bias = (q * embedding[0]).sum(-1).mul_(self.scaling)
        for row in range(self.relative_left, queries):
            stop = min(keys, row - self.relative_left + 1)
            if stop > 0:
                bias[:, :, row, :stop] = left_bias[:, :, row, None]
        right_bias = (q * embedding[-1]).sum(-1).mul_(self.scaling)
        for row in range(queries):
            start = max(0, row + self.relative_right)
            if start < keys:
                bias[:, :, row, start:] = right_bias[:, :, row, None]
        return bias


class Wav2Vec2BertConvolution(Wav2Vec2ConformerConvolution):
    def _init_depthwise(self, config, width, kernel):
        self.depth_conv = nn.Conv1d(width, width, kernel, groups=width, bias=False)
        self.depth_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def _depthwise(self, state):
        state = self.depth_conv(F.pad(state, (self.depth_conv.kernel_size[0] - 1, 0)))
        return self.depth_layernorm(state.transpose(1, 2)).transpose(1, 2)


class Wav2Vec2BertEncoderLayer(Wav2Vec2ConformerEncoderLayer):
    attn_class = Wav2Vec2BertAttn
    convolution_class = Wav2Vec2BertConvolution

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.self_attn_dropout = nn.Dropout(config.attention_dropout)

    def _dropout_attn(self, attn):
        return self.self_attn_dropout(attn)


class Wav2Vec2BertEncoder(TypedModelBase):
    config_class = Wav2Vec2BertConfig
    attn_features = SDPA
    _can_record_outputs = {
        "hidden_states": Wav2Vec2BertEncoderLayer,
        "attentions": OutputRecorder(Wav2Vec2BertAttn, index=1, layer_name="self_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(Wav2Vec2BertEncoderLayer(config, index) for index in range(config.layers_hidden))
        self.positions = Wav2Vec2BertRelativePositions(config)
        self.dropout = nn.Dropout(config.dropout)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, state, attention_mask=None, **kwargs):
        if attention_mask is not None:
            attention_mask = attention_mask.bool()
            state = state.masked_fill(~attention_mask[:, :, None], 0)
        mask = create_bidirectional_mask(self.config, state, attention_mask)
        positions = self.positions(state)
        state = self.dropout(state)
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand((), device=state.device) < self.config.layerdrop:
                continue
            state = layer(state, attention_mask=mask, position_embeddings=positions, conv_attention_mask=attention_mask)
        return BaseModelOutput(last_hidden_state=state)


class Wav2Vec2BertSubsampler(SeamlessM4TSubsampler):
    def __init__(self, config):
        width = config.output_hidden_size
        super().__init__(config, hidden_size=width, padding=1, mlp_dropout=config.dropout)
        self.projection = self.projection_layernorm = None
        if width != config.hidden_size:
            self.projection = nn.Linear(config.hidden_size, width)
            self.projection_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, state, attention_mask):
        if self.projection is not None:
            state = self.projection_layernorm(self.projection(state))
        return super().forward(state, attention_mask)


class Wav2Vec2BertModel(TypedModelBase):
    config_class = Wav2Vec2BertConfig
    attn_features = SDPA
    main_input_name = "input_features"

    def __init__(self, config):
        super().__init__(config)
        self.feature_projection = SeamlessM4TFeatureProjection(config, dropout=config.feat_proj_dropout)
        self.encoder = Wav2Vec2BertEncoder(config)
        self.mask_embedding = Wav2Vec2MaskEmbedding(config.hidden_size) if config.mask_time_prob or config.mask_feature_prob else None
        self.mlp = Speech2TextMLP(config, activation_function=config.adapter_activation) if config.pre_subsampler_mlp else None
        self.mlp_dropout = nn.Dropout(config.dropout)
        self.subsampler = Wav2Vec2BertSubsampler(config) if config.add_adapter else None
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, Wav2Vec2MaskEmbedding):
            init.uniform_(module.weight)
        else:
            super()._init_weights(module)

    def get_input_embeddings(self):
        return None

    def feature_lengths(self, lengths):
        if self.subsampler is not None:
            for layer in self.subsampler.layers:
                lengths = layer.feature_lengths(lengths)
        return lengths.clamp_min(0)

    def feature_mask(self, attention_mask, frames):
        lengths = self.feature_lengths(attention_mask.sum(-1))
        return torch.arange(frames, device=lengths.device) < lengths[:, None]

    @can_return_tuple
    def forward(self, input_features, attention_mask=None, mask_time_indices=None, **kwargs):
        if input_features.ndim != 3 or not input_features.shape[0] or not input_features.shape[1]:
            raise ValueError("Wav2Vec2-BERT requires nonempty [batch, frames, channels] acoustic features")
        state, features = self.feature_projection(input_features, return_features=True)
        if self.config.apply_spec_augment and mask_time_indices is not None and self.mask_embedding is not None:
            state = self.mask_embedding(state, mask_time_indices)
        output = self.encoder(state, attention_mask=attention_mask, **kwargs)
        state = output.last_hidden_state
        if self.mlp is not None:
            state = state + 0.5 * self.mlp_dropout(self.mlp(state))
        if self.subsampler is not None:
            state = self.subsampler(state, attention_mask)
        return Wav2Vec2BaseModelOutput(
            last_hidden_state=state,
            extract_features=features,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


class Wav2Vec2BertForCTC(Wav2Vec2ForCTC):
    forward_traits = ForwardTraits(attention_mask=True, inputs_embeds=True)
    objective = Objective.CTC
    config_class = Wav2Vec2BertConfig
    base_model_prefix = "wav2vec2_bert"
    main_input_name = "input_features"
    no_split_modules = ["Wav2Vec2BertEncoderLayer", "SeamlessM4TAdapterLayer"]
    attn_features = Wav2Vec2ForCTC.attn_features | {FEATURE.ATTN_SDPA}

    def __init__(self, config):
        TypedModelBase.__init__(self, config)
        self.wav2vec2_bert = Wav2Vec2BertModel(config)
        self.dropout = nn.Dropout(config.final_dropout)
        self.lm_head = nn.Linear(config.output_hidden_size, config.vocab)
        self.post_init()

    def forward(self, input_features, attention_mask=None, labels=None, mask_time_indices=None, **kwargs):
        return super().forward(
            input_features, attention_mask=attention_mask, labels=labels, mask_time_indices=mask_time_indices, **kwargs,
        )

    def generate(self, input_features=None, attention_mask=None, *, inputs=None, **kwargs):
        if input_features is None and inputs is None:
            raise ValueError("CTC inference requires input_features")
        if input_features is not None and inputs is not None:
            raise ValueError("Pass the acoustic features once using inputs or input_features")
        return super().generate(input_features, attention_mask=attention_mask, inputs=inputs, **kwargs)


class _BertAcousticHead:
    config_class = Wav2Vec2BertConfig
    base_model_prefix = "wav2vec2_bert"
    acoustic_model_class = Wav2Vec2BertModel
    main_input_name = "input_features"
    no_split_modules = Wav2Vec2BertForCTC.no_split_modules

    def forward(self, input_features, attention_mask=None, labels=None, **kwargs):
        return super().forward(input_features, attention_mask=attention_mask, labels=labels, **kwargs)


class Wav2Vec2BertForSequenceClassification(_BertAcousticHead, Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    pass


class Wav2Vec2BertForAudioFrameClassification(_BertAcousticHead, Wav2Vec2ForAudioFrameClassification):
    def __init__(self, config):
        if config.add_adapter:
            raise ValueError("Frame classification requires add_adapter=False")
        super().__init__(config)


class Wav2Vec2BertForXVector(_BertAcousticHead, XVectorModel):
    def __init__(self, config):
        if config.add_adapter:
            raise ValueError("Speaker embeddings require add_adapter=False")
        super().__init__(config)
