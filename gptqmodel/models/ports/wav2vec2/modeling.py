# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Wav2Vec2 acoustic encoder, CTC decoder and audio classifier."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits, Objective

from ..ctc import Wav2Vec2CTCOutput as Wav2Vec2CTCOutput
from ..ctc import greedy_ctc_output
from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartAttn
from ..runtime import (
    BaseModelOutput,
    CausalLMOutput,
    GenerationMixin,
    GradientCheckpointingLayer,
    ModelOutput,
    OutputRecorder,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import ForCTCLoss
from ..runtime.output_capturing import public_hidden_states
from ..speech_to_text.modeling import Speech2TextMLP
from .configuration import Wav2Vec2Config


class Wav2Vec2FeatureLayer(nn.Module):
    def __init__(self, config, index, in_channels, out_channels, kernel, stride):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, stride, bias=config.conv_bias)
        self.channel_last_norm = config.feat_extract_norm == "layer"
        if self.channel_last_norm:
            self.layernorm = nn.LayerNorm(out_channels, eps=config.feature_norm_eps)
        elif index == 0:
            self.layernorm = nn.GroupNorm(out_channels, out_channels, eps=config.feature_norm_eps)
        else:
            self.layernorm = nn.Identity()
        self.activation = ACT2FN[config.feat_extract_activation]

    def forward(self, state):
        state = self.conv(state)
        if self.channel_last_norm:
            state = self.layernorm(state.transpose(1, 2)).transpose(1, 2)
        else:
            state = self.layernorm(state)
        return self.activation(state)


class Wav2Vec2FeatureEncoder(nn.Module):
    encoder_inputs = EncoderInputTraits("input_values")

    def __init__(self, config):
        super().__init__()
        stages = list(zip((1, *config.conv_dim[:-1]), config.conv_dim, config.conv_kernel, config.conv_stride, strict=True))
        self.layers = nn.ModuleList(Wav2Vec2FeatureLayer(config, index, *stage) for index, stage in enumerate(stages))
        minimum = 1
        for _, _, kernel, stride in reversed(stages):
            minimum = (minimum - 1) * stride + kernel
        self.minimum_samples = minimum

    def forward(self, input_values):
        if input_values.ndim != 2 or input_values.size(0) == 0 or input_values.size(1) < self.minimum_samples:
            raise ValueError(f"Wav2Vec2 expects a nonempty batch of mono waveforms with at least {self.minimum_samples} samples")
        state = input_values[:, None].to(dtype=self.layers[0].conv.weight.dtype)
        for layer in self.layers:
            state = layer(state)
        return state.transpose(1, 2)


class Wav2Vec2FeatureProjection(nn.Module):
    project_equal_width = True

    def __init__(self, config):
        super().__init__()
        channels = config.conv_dim[-1]
        self.layernorm = (
            nn.LayerNorm(channels, eps=config.feature_projection_norm_eps)
            if config.feat_proj_layer_norm else nn.Identity()
        )
        self.projection = (
            nn.Linear(channels, config.hidden_size)
            if self.project_equal_width or channels != config.hidden_size else nn.Identity()
        )
        self.dropout = nn.Dropout(config.feat_proj_dropout)

    def forward(self, state, *, return_features=False):
        features = self.layernorm(state)
        projected = self.dropout(self.projection(features))
        return (projected, features) if return_features else projected


class Wav2Vec2PositionEmbedding(nn.Module):
    _init_target_attrs = (
        "conv.bias", "conv.parametrizations.weight.original0", "conv.parametrizations.weight.original1",
    )

    def __init__(self, config, *, stride=1):
        super().__init__()
        width, kernel = config.hidden_size, config.position_kernel
        self.conv = nn.utils.parametrizations.weight_norm(
            nn.Conv1d(width, width, kernel, stride=stride, padding=kernel // 2, groups=config.position_groups),
            dim=2,
        )
        self.trim = 1 - kernel % 2
        self.activation = ACT2FN[config.feat_extract_activation]

    def forward(self, state):
        features = self.conv(state.transpose(1, 2))
        if self.trim:
            features = features[..., :-self.trim]
        return self.activation(features).transpose(1, 2)


class Wav2Vec2EncoderLayer(GradientCheckpointingLayer):
    attn_class = BartAttn

    def __init__(self, config, layer_idx):
        super().__init__()
        width = config.hidden_size
        self.self_attn = self.attn_class(width, config.attn_heads, config.attention_dropout, config=config,
                                       layer_idx=layer_idx)
        self.self_attn_layer_norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = Speech2TextMLP(config)
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
        self.pre_norm = config.do_stable_layer_norm

    def forward(self, state, attention_mask=None, **kwargs):
        if self.pre_norm:
            delta, _ = self.self_attn(self.self_attn_layer_norm(state), attention_mask=attention_mask, **kwargs)
            state = state + self.dropout(delta)
            return state + self.dropout(self.mlp(self.final_layernorm(state)))

        delta, _ = self.self_attn(state, attention_mask=attention_mask, **kwargs)
        state = self.self_attn_layer_norm(state + self.dropout(delta))
        return self.final_layernorm(state + self.dropout(self.mlp(state)))


class Wav2Vec2Encoder(TypedModelBase):
    config_class = Wav2Vec2Config
    position_embedding_class = Wav2Vec2PositionEmbedding
    layer_class = Wav2Vec2EncoderLayer
    has_input_transform = True
    attn_features = SDPA
    _can_record_outputs = {
        "hidden_states": Wav2Vec2EncoderLayer,
        "attentions": OutputRecorder(BartAttn, index=1, layer_name="self_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.position_embedding = self.position_embedding_class(config)
        self.layernorm = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            if self.has_input_transform else nn.Identity()
        )
        self.layers = nn.ModuleList(self.layer_class(config, index) for index in range(config.layers_hidden))
        self.dropout = nn.Dropout(config.dropout) if self.has_input_transform else nn.Identity()
        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, Wav2Vec2PositionEmbedding):
            params = module.conv.parametrizations.weight
            init.normal_(params.original1, std=2 * (self.config.position_kernel * self.config.hidden_size) ** -0.5)
            init.copy_(params.original0, torch.linalg.vector_norm(params.original1, dim=(0, 1), keepdim=True))
            init.zeros_(module.conv.bias)
        else:
            super()._init_weights(module)

    def _attn_inputs(self, state, attention_mask):
        return {"attention_mask": create_bidirectional_mask(self.config, state, attention_mask)}

    def _encode_layers(self, state, attn_inputs, **kwargs):
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand((), device=state.device) < self.config.layerdrop:
                continue
            state = layer(state, **attn_inputs, **kwargs)
        return state

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, state, attention_mask=None, **kwargs):
        if attention_mask is not None:
            state = state.masked_fill(~attention_mask[:, :, None], 0)
        attn_inputs = self._attn_inputs(state, attention_mask)
        state = state + self.position_embedding(state)
        if not self.config.do_stable_layer_norm:
            state = self.layernorm(state)
        state = self.dropout(state)
        state = self._encode_layers(state, attn_inputs, **kwargs)
        if self.config.do_stable_layer_norm:
            state = self.layernorm(state)
        return BaseModelOutput(last_hidden_state=state)


class Wav2Vec2MaskEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))

    def forward(self, state, mask):
        return torch.where(mask[..., None], self.weight.to(state), state)


@dataclass
class Wav2Vec2BaseModelOutput(ModelOutput):
    last_hidden_state: torch.Tensor
    extract_features: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class Wav2Vec2Model(TypedModelBase):
    return_extract_features = True
    config_class = Wav2Vec2Config
    encoder_class = Wav2Vec2Encoder
    feature_projection_class = Wav2Vec2FeatureProjection
    attn_features = SDPA
    main_input_name = "input_values"

    def __init__(self, config):
        super().__init__(config)
        self.feature_encoder = Wav2Vec2FeatureEncoder(config)
        self.feature_projection = self.feature_projection_class(config)
        self.encoder = self.encoder_class(config)
        self.mask_embedding = (
            Wav2Vec2MaskEmbedding(config.hidden_size) if config.mask_time_prob or config.mask_feature_prob else None
        )
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, Wav2Vec2MaskEmbedding):
            init.uniform_(module.weight)
        else:
            super()._init_weights(module)

    def get_input_embeddings(self):
        return None

    def feature_lengths(self, lengths):
        for kernel, stride in zip(self.config.conv_kernel, self.config.conv_stride, strict=True):
            lengths = (lengths - kernel) // stride + 1
        return lengths.clamp_min(0)

    def feature_mask(self, attention_mask, frames):
        lengths = self.feature_lengths(attention_mask.sum(-1))
        return torch.arange(frames, device=lengths.device) < lengths[:, None]

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_values, attention_mask=None, mask_time_indices=None, **kwargs):
        state, features = self.feature_projection(self.feature_encoder(input_values), return_features=True)
        if self.config.apply_spec_augment and mask_time_indices is not None and self.mask_embedding is not None:
            state = self.mask_embedding(state, mask_time_indices)
        mask = None if attention_mask is None else self.feature_mask(attention_mask, state.size(1))
        output = self.encoder(state, attention_mask=mask, **kwargs)
        if not self.return_extract_features:
            return output
        return Wav2Vec2BaseModelOutput(
            last_hidden_state=output.last_hidden_state,
            extract_features=features,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


class Wav2Vec2ForCTC(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, inputs_embeds=True)
    objective = Objective.CTC
    config_class = Wav2Vec2Config
    base_model_prefix = "wav2vec2"
    acoustic_model_class = Wav2Vec2Model
    main_input_name = "input_values"
    attn_features = SDPA
    no_split_modules = ["Wav2Vec2EncoderLayer"]
    supports_gradient_checkpointing = True

    def __init__(self, config):
        super().__init__(config)
        setattr(self, self.base_model_prefix, self.acoustic_model_class(config))
        self.dropout = nn.Dropout(config.final_dropout)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab)
        self.post_init()

    def get_input_embeddings(self):
        return None

    def get_output_embeddings(self):
        return self.lm_head

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_values, attention_mask=None, labels=None, mask_time_indices=None, **kwargs):
        output = self.base_model(input_values, attention_mask=attention_mask, mask_time_indices=mask_time_indices, **kwargs)
        logits = self.lm_head(self.dropout(output.last_hidden_state))
        loss = None
        if labels is not None:
            lengths = (
                logits.new_full((logits.size(0),), logits.size(1), dtype=torch.long)
                if attention_mask is None else self.base_model.feature_lengths(attention_mask.sum(-1)).to(logits.device)
            )
            loss = ForCTCLoss(
                logits, labels, lengths, self.config.pad_token_id,
                reduction=self.config.ctc_loss_reduction, zero_infinity=self.config.ctc_zero_infinity,
            )
        return CausalLMOutput(loss=loss, logits=logits, hidden_states=output.hidden_states, attentions=output.attentions)

    @torch.no_grad()
    def generate(self, input_values=None, attention_mask=None, return_dict_in_generate=False,
                 compile_config=None, pad_token_id=None, *, inputs=None, **kwargs):
        if inputs is not None:
            if input_values is not None:
                raise ValueError("Pass the waveform once, using inputs or input_values")
            input_values = inputs
        if input_values is None:
            raise ValueError("CTC inference requires input_values")
        output = self(input_values, attention_mask=attention_mask, return_dict=True, **kwargs)
        return greedy_ctc_output(
            output, attention_mask, self.base_model.feature_mask, self.config.pad_token_id,
            return_dict_in_generate=return_dict_in_generate,
        )


class Wav2Vec2UtteranceModel(TypedModelBase):
    config_class = Wav2Vec2Config
    base_model_prefix = "wav2vec2"
    acoustic_model_class = Wav2Vec2Model
    main_input_name = "input_values"
    attn_features = SDPA
    no_split_modules = ["Wav2Vec2EncoderLayer"]
    supports_gradient_checkpointing = True

    def __init__(self, config):
        super().__init__(config)
        setattr(self, self.base_model_prefix, self.acoustic_model_class(config))
        self.layer_weights = None
        if config.use_weighted_layer_sum:
            count = config.layers_hidden + 1
            self.layer_weights = nn.Parameter(torch.full((count,), 1 / count))

    def get_input_embeddings(self):
        return None

    def encode_utterance(self, input_values, attention_mask, **kwargs):
        request = kwargs.get("output_hidden_states", self.config.output_hidden_states)
        if self.layer_weights is not None:
            kwargs["output_hidden_states"] = True
        output = self.base_model(input_values, attention_mask=attention_mask, **kwargs)
        state = output.last_hidden_state
        if self.layer_weights is not None:
            weights = self.layer_weights.softmax(0)
            state = (torch.stack(output.hidden_states) * weights[:, None, None, None]).sum(0)
        output.hidden_states = public_hidden_states(self.base_model, output.hidden_states, request)
        return state, output


class Wav2Vec2ForSequenceClassification(Wav2Vec2UtteranceModel):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.projector = nn.Linear(config.hidden_size, config.classifier_proj_size)
        self.classifier = nn.Linear(config.classifier_proj_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_values, attention_mask=None, labels=None, **kwargs):
        state, output = self.encode_utterance(input_values, attention_mask, **kwargs)
        frames = self.projector(state)
        if attention_mask is None:
            pooled = frames.mean(1)
        else:
            valid = self.base_model.feature_mask(attention_mask, frames.size(1)).unsqueeze(-1)
            pooled = frames.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
        logits = self.classifier(pooled)
        loss = None if labels is None else nn.functional.cross_entropy(logits, labels.reshape(-1))
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=output.hidden_states, attentions=output.attentions,
        )


class Wav2Vec2ForAudioFrameClassification(Wav2Vec2UtteranceModel):
    """Classify each acoustic frame, retaining the padded time dimension."""

    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_values, attention_mask=None, labels=None, **kwargs):
        state, output = self.encode_utterance(input_values, attention_mask, **kwargs)
        logits = self.classifier(state)
        loss = None
        if labels is not None:
            targets = labels.reshape(-1, logits.size(-1)).argmax(-1)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets)
        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )
