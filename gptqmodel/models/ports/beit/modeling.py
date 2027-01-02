# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import Objective

from ..depth_anything.modeling import DinoV2Attn, DinoV2Layer, DinoV2ModelBase
from ..native.clip.modeling_clip import CLIPEncoder
from ..runtime import BaseModelOutputWithPooling, ImageClassifierOutput, can_return_tuple, capture_outputs
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import BeitConfig


class BeitEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embedding = nn.Conv2d(config.channels, config.hidden_size, config.patch_size, stride=config.patch_size)
        self.class_embedding = nn.Parameter(torch.empty(1, 1, config.hidden_size))

        self.position_embedding = None
        if config.use_absolute_position_embeddings:
            tokens = 1 + (config.image_size // config.patch_size) ** 2
            self.position_embedding = nn.Parameter(torch.zeros(1, tokens, config.hidden_size))

    def forward(self, pixels):
        grid = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        patches = grid.flatten(2).transpose(1, 2)
        tokens = torch.cat((self.class_embedding.expand(pixels.shape[0], -1, -1), patches), dim=1)
        return tokens if self.position_embedding is None else tokens + self.position_embedding


class BeitRelativeBias:
    def _setup_relative_bias(self, config):
        self.side = config.image_size // config.patch_size
        self.patch_offsets = (2 * self.side - 1) ** 2
        self.relative_position_bias = nn.Parameter(torch.empty(self.patch_offsets + 3, config.attn_heads))
        self.register_buffer("relative_position_index", self.position_index())

    def position_index(self, device=None):
        side = self.side
        offsets = torch.arange(side ** 2, device=device)
        linear = (offsets // side) * (2 * side - 1) + offsets % side
        index = offsets.new_empty((1 + side ** 2, 1 + side ** 2))
        index[1:, 1:] = linear[:, None] - linear[None, :] + self.patch_offsets // 2
        # Last three entries encode CLS to patch, patch to CLS and CLS to CLS.
        index[0, 1:] = self.patch_offsets
        index[1:, 0] = self.patch_offsets + 1
        index[0, 0] = self.patch_offsets + 2
        return index

    def position_bias(self):
        return self.relative_position_bias[self.relative_position_index].permute(2, 0, 1).unsqueeze(0)


class BeitQvAttn(DinoV2Attn):
    def __init__(self, config, *, qkv_bias):
        super().__init__(config, qkv_bias=qkv_bias)
        self.k.register_parameter("bias", None)


class BeitAttn(BeitRelativeBias, BeitQvAttn):
    def __init__(self, config, *, qkv_bias):
        super().__init__(config, qkv_bias=qkv_bias)
        if config.use_relative_position_bias:
            self._setup_relative_bias(config)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        if not hasattr(self, "relative_position_bias"):
            return super().forward(hidden_states, attention_mask, **kwargs)
        bias = self.position_bias()
        return super().forward(hidden_states, bias if attention_mask is None else bias + attention_mask, **kwargs)


class BeitLayer(DinoV2Layer):
    attn_class = BeitAttn


class BeitEncoder(CLIPEncoder):
    layer_class = BeitLayer


class BeitTokenEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedder = BeitEmbeddings(config)
        self.encoder = BeitEncoder(config)


class BeitBackbone(BeitTokenEncoder):
    def __init__(self, config):
        super().__init__(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixels):
        config = self.encoder.config
        if pixels.ndim != 4 or pixels.shape[1:] != (config.channels, config.image_size, config.image_size):
            raise ValueError(f"{config.model_type} requires batched channel-first pixels at the configured image size")
        tokens = self.encoder(self.embedder(pixels)).last_hidden_state
        pooled = self.final_layernorm(tokens[:, 1:].mean(dim=1))
        return BaseModelOutputWithPooling(last_hidden_state=tokens, pooler_output=pooled)


class BeitModelBase(DinoV2ModelBase):
    config_class = BeitConfig
    base_model_prefix = "beit"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = DinoV2ModelBase.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["BeitLayer"]
    _can_record_outputs = {"attentions": BeitAttn, "hidden_states": BeitLayer}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, BeitEmbeddings):
            init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)
        elif isinstance(module, BeitRelativeBias) and hasattr(module, "relative_position_bias"):
            init.zeros_(module.relative_position_bias)
            init.copy_(module.relative_position_index, module.position_index(module.relative_position_index.device))

    def get_input_embeddings(self):
        return None


class BeitModel(BeitModelBase):
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.beit = BeitBackbone(config)
        self.post_init()

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        return self.beit(pixel_values)


class BeitForImageClassification(BeitModelBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.add_module(self.base_model_prefix, BeitBackbone(config))
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError(f"{self.config.model_type} supports classifier inference only")
        return ImageClassifierOutput(logits=self.classifier(self.base_model(pixel_values).pooler_output))
