# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from ..data2vec_vision.modeling import Data2VecVisionEncoder, Data2VecVisionLayer, SharedPositionBias
from ..runtime import MaskedLMOutput, can_return_tuple, capture_outputs
from .modeling import BeitEmbeddings, BeitModelBase, BeitQvAttn


class MaskedBeitBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedder = BeitEmbeddings(config)
        self.embedder.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.position_bias = SharedPositionBias(config)
        self.encoder = Data2VecVisionEncoder(config)

    def forward(self, pixels, mask):
        tokens = self.embedder(pixels)
        if mask is not None:
            if mask.dtype != torch.bool or mask.shape != tokens[:, 1:].shape[:2]:
                raise ValueError("bool_masked_pos requires one boolean per patch per image")
            patches = torch.where(mask.unsqueeze(-1), self.embedder.mask_token, tokens[:, 1:])
            tokens = torch.cat((tokens[:, :1], patches), dim=1)
        return self.encoder(tokens, self.position_bias()).last_hidden_state[:, 1:]


class BeitForMaskedImageModeling(BeitModelBase):
    _no_split_modules = ["Data2VecVisionLayer"]
    _can_record_outputs = {"attentions": BeitQvAttn, "hidden_states": Data2VecVisionLayer}

    def __init__(self, config):
        super().__init__(config)
        self.beit = MaskedBeitBackbone(config)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.post_init()

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, bool_masked_pos=None, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("Masked BEiT supports inference only")
        if pixel_values.shape[1:] != (self.config.channels, self.config.image_size, self.config.image_size):
            raise ValueError("Masked BEiT requires batched pixels on the configured image grid")
        patches = self.beit(pixel_values, bool_masked_pos)
        return MaskedLMOutput(logits=self.lm_head(self.layernorm(patches)))
