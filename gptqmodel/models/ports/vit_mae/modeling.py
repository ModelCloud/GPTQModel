# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn

from ..depth_anything.modeling import DinoV2Embeddings
from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from ..runtime import initialization as init
from ..vit.modeling import ViTBackbone, ViTEncoder
from .checkpoint import normalize_checkpoint_state
from .configuration import ViTMAEConfig


@dataclass
class ViTMAEOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    ids_restore: torch.Tensor | None = None


def _select(tokens, indices):
    return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))


class ReconstructionDecoder(ViTEncoder):
    def __init__(self, config):
        super().__init__(config.decoder_config())
        width = config.decoder_hidden_size
        patches = (config.image_size // config.patch_size) ** 2
        self.input_projection = nn.Linear(config.hidden_size, width)
        self.mask_embedding = nn.Parameter(torch.empty(1, 1, width))
        self.position_embedding = nn.Parameter(torch.empty(1, patches + 1, width), requires_grad=False)
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.prediction = nn.Linear(width, config.patch_size ** 2 * config.channels)

    def forward(self, encoded, restore):
        visible = self.input_projection(encoded)
        missing = restore.size(1) + 1 - visible.size(1)
        masks = self.mask_embedding.expand(visible.size(0), missing, -1)
        patches = _select(torch.cat((visible[:, 1:], masks), dim=1), restore)
        tokens = torch.cat((visible[:, :1], patches), dim=1) + self.position_embedding
        decoded = super().forward(tokens).last_hidden_state
        return self.prediction(self.final_layernorm(decoded))[:, 1:]


class ViTMAEForPreTraining(TypedModelBase):
    config_class = ViTMAEConfig
    base_model_prefix = "vit"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["ViTLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.vit = ViTBackbone(config)
        self.vit.embedder.position_embedding.requires_grad_(False)
        self.decoder = ReconstructionDecoder(config)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (DinoV2Embeddings, ReconstructionDecoder)):
            token = module.class_embedding if isinstance(module, DinoV2Embeddings) else module.mask_embedding
            init.normal_(token, std=self.config.initializer_range)
            table = module.position_embedding
            side = self.config.image_size // self.config.patch_size
            count = table.size(-1) // 4
            axis = torch.arange(side, device=table.device, dtype=torch.float32)
            phase = axis[:, None] * 10000 ** (-torch.arange(count, device=table.device) / count)
            xy = torch.cat((phase.sin(), phase.cos()), dim=1)
            patch = torch.cat((xy.repeat(side, 1), xy.repeat_interleave(side, dim=0)), dim=1)
            init.zeros_(table)
            with torch.no_grad():
                table[:, 1:].copy_(patch)

    def get_input_embeddings(self):
        return None

    def patchify(self, pixels):
        patch = self.config.patch_size
        side = self.config.image_size // patch
        grid = pixels.reshape(pixels.size(0), self.config.channels, side, patch, side, patch)
        return grid.permute(0, 2, 4, 3, 5, 1).reshape(pixels.size(0), side**2, -1)

    def unpatchify(self, patches):
        patch = self.config.patch_size
        side = self.config.image_size // patch
        grid = patches.reshape(patches.size(0), side, side, patch, patch, self.config.channels)
        return grid.permute(0, 5, 1, 3, 2, 4).flatten(2, 3).flatten(3, 4)

    @can_return_tuple
    def forward(self, pixel_values, noise=None, **kwargs):
        if pixel_values.shape[1:] != (self.config.channels, self.config.image_size, self.config.image_size):
            raise ValueError("ViT-MAE requires batched pixels at the configured image size")
        tokens = self.vit.embedder(pixel_values)
        batch, count = tokens.size(0), tokens.size(1) - 1
        if noise is None:
            noise = torch.rand(batch, count, device=tokens.device)
        if noise.shape != (batch, count):
            raise ValueError("Provide one noise value per image patch")
        keep = int(count * (1 - self.config.mask_ratio))
        order = noise.to(tokens.device).argsort(dim=1, stable=True)
        restore = order.argsort(dim=1, stable=True)
        mask = (restore >= keep).float()
        visible = _select(tokens[:, 1:], order[:, :keep])
        sequence = torch.cat((tokens[:, :1], visible), dim=1)
        hidden = self.vit.encoder(sequence).last_hidden_state
        logits = self.decoder(self.vit.final_layernorm(hidden), restore)
        target = self.patchify(pixel_values).to(logits.device)
        if self.config.norm_pix_loss:
            variance, mean = torch.var_mean(target, dim=-1, keepdim=True)
            target = (target - mean) / (variance + 1e-6).sqrt()
        errors = (logits - target).square().mean(dim=-1)
        loss = (errors * mask).sum() / mask.sum()
        return ViTMAEOutput(loss=loss, logits=logits, mask=mask, ids_restore=restore)
