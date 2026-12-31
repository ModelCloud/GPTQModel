# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from ..vitmatte.modeling import MatteLayer
from .checkpoint import normalize_checkpoint_state
from .configuration import SegGptConfig


class PromptEmbedding(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, p = c.hidden_size, c.patch_size
        self.patch_embeddings = nn.Module()
        self.patch_embeddings.projection = nn.Conv2d(3, d, p, p)
        self.position_embeddings = nn.Parameter(torch.zeros(1, (c.pretrain_image_size // p) ** 2 + 1, d))
        for name in (
            "segment_token_input",
            "segment_token_prompt",
            "type_token_instance",
            "type_token_semantic",
            "mask_token",
        ):
            self.register_parameter(name, nn.Parameter(torch.zeros(1, 1, 1, d)))

    def forward(self, pixels, prompt, masks, kind):
        pair = torch.cat((prompt, pixels), 2)
        x = self.patch_embeddings.projection(pair).movedim(1, -1)
        y = self.patch_embeddings.projection(masks).movedim(1, -1)
        y = torch.cat((y, self.mask_token.expand_as(y)), 1)
        n = int((self.position_embeddings.shape[1] - 1) ** 0.5)
        table = self.position_embeddings[:, 1:].transpose(1, 2).reshape(1, -1, n, n)
        pos = F.interpolate(table, size=x.shape[1:3], mode="bicubic", align_corners=False).movedim(1, -1)
        token = self.type_token_instance if kind != "semantic" else self.type_token_semantic
        return torch.cat((x + self.segment_token_input, y + self.segment_token_prompt), 0) + pos + token


class PromptLayer(MatteLayer):
    def __init__(self, c, index):
        super().__init__(
            c.hidden_size,
            {"window_block_indices": [], "residual_block_indices": [], "num_attention_heads": c.attn_heads},
            index,
            grid_shape=tuple(size // c.patch_size for size in c.image_size),
        )
        self.streams = 2 if index < c.merge_index else 1
        self.merge = index == c.merge_index

    def forward(self, hidden_states, feature_ensemble=False, **kwargs):
        if feature_ensemble and hidden_states.shape[0] > self.streams:
            # The upper grid belongs to the prompt. Pool only the query attention
            # across examples, keeping image and mask streams separate until the merge layer.
            delta = self._attend(self.input_layernorm(hidden_states))
            prompt, query = delta.chunk(2, dim=1)
            groups = query.unflatten(0, (self.streams, -1))
            shared = groups.mean(1, keepdim=True).expand_as(groups).flatten(0, 1)
            x = hidden_states + torch.cat((prompt, shared), dim=1)
            y = self.mlp.up(self.post_attn_layernorm(x).flatten(1, 2))
            x = x + self.mlp.down(F.gelu(y)).reshape_as(x)
        else:
            x = super().forward(hidden_states)
        if self.merge:
            # Keep the stream transition inside the replayed block during calibration.
            image, mask = x.chunk(2, 0)
            return (image + mask) * 0.5
        return x


class MaskDecoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        p, d = c.patch_size, c.decoder_hidden_size
        self.patch_size = p
        self.decoder_embed = nn.Linear(len(c.intermediate_hidden_state_indices) * c.hidden_size, p * p * d)
        self.decoder_pred = nn.Module()
        self.decoder_pred.conv = nn.Conv2d(d, d, 3, padding=1)
        self.decoder_pred.layernorm = nn.LayerNorm(d, eps=c.layer_norm_eps)
        self.decoder_pred.head = nn.Conv2d(d, 3, 1)

    def forward(self, features):
        p = self.patch_size
        x = self.decoder_embed(torch.cat(features, -1))
        b, h, w, _ = x.shape
        x = x.unflatten(-1, (p, p, -1)).transpose(2, 3).reshape(b, h * p, w * p, -1)
        pred = self.decoder_pred
        x = pred.conv(x.movedim(-1, 1))
        x = F.gelu(pred.layernorm(x.movedim(1, -1)))
        return pred.head(x.movedim(-1, 1))


@dataclass
class SegGptOutput(ModelOutput):
    pred_masks: torch.Tensor | None = None


class SegGptForImageSegmentation(TypedModelBase):
    config_class = SegGptConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = PromptEmbedding(config)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(PromptLayer(config, i) for i in range(config.layers_hidden))
        self.encoder.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = MaskDecoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.patch_embeddings.projection

    @can_return_tuple
    def forward(
        self,
        pixel_values,
        prompt_pixel_values,
        prompt_masks,
        embedding_type=None,
        bool_masked_pos=None,
        feature_ensemble=False,
        labels=None,
        **kwargs,
    ):
        if labels is not None or bool_masked_pos is not None:
            raise NotImplementedError("SegGPT supports inference with the query half masked")
        if embedding_type not in (None, "instance", "semantic"):
            raise ValueError("Expected instance or semantic prompt type")
        if (
            pixel_values.shape != prompt_pixel_values.shape
            or pixel_values.shape != prompt_masks.shape
            or pixel_values.shape[1:] != (3, self.config.image_size[1], self.config.image_size[1])
        ):
            raise ValueError("Expected matching batches of square RGB images and prompt masks")
        x = self.embeddings(pixel_values, prompt_pixel_values, prompt_masks, embedding_type)
        features = []
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x, feature_ensemble=feature_ensemble) if feature_ensemble else layer(x)
            if i in self.config.intermediate_hidden_state_indices:
                features.append(self.encoder.layernorm(x))
        return SegGptOutput(pred_masks=self.decoder(features))
