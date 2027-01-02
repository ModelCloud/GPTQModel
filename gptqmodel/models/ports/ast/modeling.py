# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AudioSet features and classification from overlapping time-frequency patches."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPAttn, CLIPEncoder, CLIPEncoderLayer
from ..runtime import BaseModelOutputWithPooling, SequenceClassifierOutput, can_return_tuple, capture_outputs
from .checkpoint import normalize_checkpoint_state
from .configuration import ASTConfig


class ASTEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        stride = (config.frequency_stride, config.time_stride)
        self.patch_embedding = nn.Conv2d(1, width, config.patch_size, stride=stride)
        bins = 1 + (config.num_mel_bins - config.patch_size) // config.frequency_stride
        frames = 1 + (config.max_length - config.patch_size) // config.time_stride
        self.class_embedding = nn.Parameter(torch.zeros(1, 1, width))
        self.distillation_embedding = nn.Parameter(torch.zeros(1, 1, width))
        self.position_embedding = nn.Parameter(torch.zeros(1, bins * frames + 2, width))

    def forward(self, values):
        grid = values.transpose(1, 2).unsqueeze(1).to(self.patch_embedding.weight.dtype)
        patches = self.patch_embedding(grid).flatten(2).transpose(1, 2)
        prefix = torch.cat((self.class_embedding, self.distillation_embedding), dim=1)
        return torch.cat((prefix.expand(len(values), -1, -1), patches), dim=1) + self.position_embedding


class ASTAttn(CLIPAttn):
    is_causal = False

    def __init__(self, config):
        super().__init__(config, qkv_bias=config.qkv_bias)


class ASTLayer(CLIPEncoderLayer):
    attn_class = ASTAttn

    def forward(self, hidden_states, attention_mask=None, use_cache=False):
        return super().forward(hidden_states, attention_mask)


class ASTEncoder(CLIPEncoder):
    layer_class = ASTLayer


class ASTModel(TypedModelBase):
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(layernorm|dense)\.(weight|bias)$"]
    config_class = ASTConfig
    base_model_prefix = ""
    main_input_name = "input_values"
    attn_features = SDPA
    _owns_checkpoint_key_normalization = True
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    _can_record_outputs = {"hidden_states": ASTLayer, "attentions": ASTAttn}

    def __init__(self, config):
        super().__init__(config)
        self.embedder = ASTEmbeddings(config)
        self.encoder = ASTEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self._init_head(config)
        self.post_init()

    def _init_head(self, config):
        pass

    def get_input_embeddings(self):
        return None

    def _encode(self, input_values):
        if input_values.ndim != 3 or input_values.shape[1:] != (self.config.max_length, self.config.num_mel_bins):
            raise ValueError("AST expects a batch of configured time-by-mel spectrograms")
        return self.encoder(self.embedder(input_values)).last_hidden_state

    @can_return_tuple
    @capture_outputs
    def forward(self, input_values, **kwargs):
        states = self.final_layernorm(self._encode(input_values))
        return BaseModelOutputWithPooling(last_hidden_state=states, pooler_output=states[:, :2].mean(dim=1))


class ASTForAudioClassification(ASTModel):
    objective = Objective.AUDIO_CLASSIFICATION
    _keys_to_ignore_on_load_unexpected = []

    def _init_head(self, config):
        self.classifier = nn.Module()
        self.classifier.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.classifier.dense = nn.Linear(config.hidden_size, config.num_labels)

    @can_return_tuple
    @capture_outputs
    def forward(self, input_values, **kwargs):
        states = self._encode(input_values)
        pooled = self.final_layernorm(states[:, :2]).mean(dim=1)
        return SequenceClassifierOutput(logits=self.classifier.dense(self.classifier.layernorm(pooled)))
