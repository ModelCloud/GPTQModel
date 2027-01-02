# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Extract normalized ViT-MSN class and patch features."""

from functools import partial

from torch import nn

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import Objective

from ..depth_anything.modeling import DinoV2Embeddings, DinoV2ModelBase
from ..runtime import BaseModelOutput, can_return_tuple, capture_outputs
from ..vit.checkpoint import normalize_checkpoint_state as normalize_vit_state
from ..vit.modeling import ViTAttn, ViTEncoder, ViTForImageClassification, ViTLayer
from .checkpoint import classifier_key, normalize_checkpoint_state
from .configuration import ViTMSNConfig


class ViTMSNModel(DinoV2ModelBase):
    config_class = ViTMSNConfig
    embedding_class = DinoV2Embeddings
    base_model_prefix = "vit"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = DinoV2ModelBase.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttn, "hidden_states": ViTLayer}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embedder = self.embedding_class(config)
        self.encoder = ViTEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedder.patch_embedding

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        if pixel_values.ndim != 4 or pixel_values.shape[1] != self.config.channels:
            raise ValueError("Image encoder requires batched channel-first pixels")
        if not interpolate_pos_encoding and pixel_values.shape[-2:] != (self.config.image_size,) * 2:
            raise ValueError("Image encoder requires the configured image size or interpolate_pos_encoding=True")
        encoded = self.encoder(self.embedder(pixel_values))
        return BaseModelOutput(last_hidden_state=self.final_layernorm(encoded.last_hidden_state))


class ViTMSNForImageClassification(ViTForImageClassification):
    objective = Objective.IMAGE_CLASSIFICATION
    config_class = ViTMSNConfig
    _normalize_checkpoint_state_dict = staticmethod(partial(normalize_vit_state, key_fn=classifier_key))
