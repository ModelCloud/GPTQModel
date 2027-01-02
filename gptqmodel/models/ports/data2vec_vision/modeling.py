# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..beit.modeling import BeitEmbeddings, BeitForImageClassification, BeitModelBase, BeitQvAttn, BeitRelativeBias
from ..depth_anything.modeling import DinoV2Layer
from ..native.clip.modeling_clip import CLIPEncoder
from ..runtime import BaseModelOutput, can_return_tuple, capture_outputs
from .checkpoint import normalize_checkpoint_state
from .configuration import Data2VecVisionConfig


class Data2VecVisionForImageClassification(BeitForImageClassification):
    objective = Objective.IMAGE_CLASSIFICATION
    config_class = Data2VecVisionConfig
    base_model_prefix = "data2vec_vision"
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)


class SharedPositionBias(BeitRelativeBias, nn.Module):
    def __init__(self, config):
        super().__init__()
        self._setup_relative_bias(config)

    def forward(self):
        return self.position_bias()


class Data2VecVisionLayer(DinoV2Layer):
    attn_class = BeitQvAttn


class Data2VecVisionEncoder(CLIPEncoder):
    layer_class = Data2VecVisionLayer


class Data2VecVisionModel(BeitModelBase):
    config_class = Data2VecVisionConfig
    base_model_prefix = "data2vec_vision"
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    no_split_modules = ["Data2VecVisionLayer"]
    _can_record_outputs = {"attentions": BeitQvAttn, "hidden_states": Data2VecVisionLayer}

    def __init__(self, config):
        super().__init__(config)
        self.embedder = BeitEmbeddings(config)
        self.position_bias = SharedPositionBias(config)
        self.encoder = Data2VecVisionEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedder.patch_embedding

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        if pixel_values.ndim != 4 or pixel_values.shape[1:] != (self.config.channels, self.config.image_size, self.config.image_size):
            raise ValueError("Data2Vec Vision requires batched channel-first pixels at the configured image size")
        tokens = self.encoder(self.embedder(pixel_values), self.position_bias()).last_hidden_state
        return BaseModelOutput(last_hidden_state=self.final_layernorm(tokens))
