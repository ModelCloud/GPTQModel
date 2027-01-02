# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Divided space-time attention for video features and classification."""

from functools import partial

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.attention import eager_attn
from gptqmodel_torch.execution_traits import Objective

from ..depth_anything.modeling import DinoV2Embeddings
from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutput, SequenceClassifierOutput, can_return_tuple, capture_outputs
from ..runtime import initialization as init
from ..vit.modeling import ViTEncoder, ViTLayer
from .checkpoint import feature_key, normalize_checkpoint_state
from .configuration import TimesformerConfig


class TimesformerEmbeddings(DinoV2Embeddings):
    def __init__(self, config):
        super().__init__(config)
        self.time_embedding = nn.Parameter(torch.zeros(1, config.num_frames, config.hidden_size))

    def forward(self, pixels):
        batch, frames = pixels.shape[:2]
        tokens = super().forward(pixels.flatten(0, 1)).unflatten(0, (batch, frames))
        # Each spatial location owns a contiguous sequence of frame tokens.
        patches = tokens[:, :, 1:].transpose(1, 2) + self.time_embedding
        return torch.cat((tokens[:, 0, :1], self.dropout(patches).flatten(1, 2)), dim=1)


class TimesformerAttn(nn.Module):
    is_causal = False

    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.head_dim = width // config.attn_heads
        self.fused_qkv = nn.Linear(width, width * 3, bias=config.qkv_bias)
        self.out = nn.Linear(width, width)

    def forward(self, hidden_states):
        shape = (*hidden_states.shape[:2], 3, self.config.attn_heads, self.head_dim)
        query, key, value = self.fused_qkv(hidden_states).reshape(shape).permute(2, 0, 3, 1, 4)
        attend = self.config.attention_plan.kernel or eager_attn
        attended, weights = attend(
            self, query, key, value, None, scaling=self.head_dim ** -0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
        )
        return self.out(attended.reshape_as(hidden_states)), weights


class TimesformerSpatialAttn(TimesformerAttn):
    """Only spatial attention weights belong to the classifier's attention output."""


class TimesformerLayer(ViTLayer):
    attn_class = TimesformerSpatialAttn

    def __init__(self, config):
        super().__init__(config)
        self.frames = config.num_frames
        self.temporal_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.temporal_attn = TimesformerAttn(config)
        self.temporal_projection = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states, attention_mask=None, use_cache=False):
        batch, _, width = hidden_states.shape
        patches = hidden_states[:, 1:].reshape(-1, self.frames, width)
        motion, _ = self.temporal_attn(self.temporal_layernorm(patches))
        patches = patches + self.temporal_projection(motion)

        # Attend within each frame, then average the frame updates to the shared class token.
        spatial = patches.unflatten(0, (batch, -1)).transpose(1, 2)
        prefix = hidden_states[:, :1].unsqueeze(1).expand(-1, self.frames, -1, -1)
        frame_tokens = torch.cat((prefix, spatial), dim=2).flatten(0, 1)
        update, _ = self.self_attn(self.input_layernorm(frame_tokens))
        update = update.unflatten(0, (batch, self.frames))
        pooled = hidden_states[:, :1] + update[:, :, :1].mean(dim=1)
        patches = (spatial + update[:, :, 1:]).transpose(1, 2).flatten(1, 2)
        states = torch.cat((pooled, patches), dim=1)
        return states + self.mlp(self.post_attn_layernorm(states))


class TimesformerEncoder(ViTEncoder):
    layer_class = TimesformerLayer


class TimesformerBase(TypedModelBase):
    config_class = TimesformerConfig
    base_model_prefix = "timesformer"
    main_input_name = "pixel_values"
    input_modalities = ("video",)
    attn_features = SDPA
    no_split_modules = ["TimesformerLayer"]
    _can_record_outputs = {"attentions": TimesformerSpatialAttn, "hidden_states": TimesformerLayer}
    _owns_checkpoint_key_normalization = True
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, TimesformerEmbeddings):
            init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)
            init.trunc_normal_(module.position_embedding, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return None


class TimesformerModel(TimesformerBase):
    _normalize_checkpoint_state_dict = staticmethod(partial(normalize_checkpoint_state, key_fn=feature_key))
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.embedder = TimesformerEmbeddings(config)
        self.encoder = TimesformerEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        config = self.config
        if pixel_values.shape[1:] != (config.num_frames, config.channels, config.image_size, config.image_size):
            raise ValueError("TimeSformer expects a batch of clips with the configured frame count and dimensions")
        hidden = self.encoder(self.embedder(pixel_values)).last_hidden_state
        return BaseModelOutput(last_hidden_state=self.final_layernorm(hidden))


class TimesformerForVideoClassification(TimesformerBase):
    objective = Objective.VIDEO_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.timesformer = TimesformerModel(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("TimeSformer supports classifier inference only")
        features = self.timesformer(pixel_values, return_dict=True, **kwargs)
        return SequenceClassifierOutput(
            logits=self.classifier(features.last_hidden_state[:, 0]),
            hidden_states=features.hidden_states,
            attentions=features.attentions,
        )
