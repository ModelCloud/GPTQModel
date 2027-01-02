# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math
from copy import copy
from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..backbone import BackboneOutput
from ..model_entry import TypedModelBase
from ..runtime import ImageClassifierOutput, ModelOutput, can_return_tuple
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import HieraConfig, PatchLayout


class HieraEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.raster_order = config.raster_order
        self.patch_embedding = nn.Conv2d(
            config.channels,
            config.embed_dim,
            config.patch_size,
            stride=config.patch_stride,
            padding=config.patch_padding,
        )
        self.position_embedding = nn.Parameter(torch.empty(1, math.prod(config.grid_size), config.embed_dim))

    def forward(self, pixels):
        grid = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        batch, width, height, length = grid.shape
        tokens = grid.flatten(2).transpose(1, 2) + self.position_embedding
        # Backbone checkpoints feed raster-order patches directly into the encoder.
        if self.raster_order:
            return tokens
        # Put the three pairs of intra-unit row/column bits in pooling order.
        # The innermost token index then enumerates independent mask units.
        tiles = tokens.reshape(batch, height // 8, 2, 2, 2, length // 8, 2, 2, 2, width)
        return tiles.permute(0, 4, 8, 3, 7, 2, 6, 1, 5, 9).reshape_as(tokens)


class HieraAttn(nn.Module):
    def __init__(self, source, width, heads, windows, pool):
        super().__init__()
        self.attn_heads = heads
        self.windows = windows
        self.pool = pool
        self.head_dim = width // heads
        self.fused_qkv = nn.Linear(source, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, states):
        batch, count, _ = states.shape
        qkv = self.fused_qkv(states).reshape(batch, count // self.windows, self.windows, 3, self.attn_heads, self.head_dim)
        query, key, value = qkv.permute(3, 0, 4, 2, 1, 5).unbind(0)
        if self.pool:
            query = query.unflatten(-2, (4, -1)).amax(dim=-3)
        scores = (query * self.head_dim**-0.5) @ key.transpose(-2, -1)
        weights = scores.softmax(dim=-1)
        context = (weights @ value).permute(0, 3, 2, 1, 4).reshape(batch, -1, self.attn_heads * self.head_dim)
        return self.out(context), weights


class HieraMLP(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.up = nn.Linear(width, intermediate)
        self.down = nn.Linear(intermediate, width)

    def forward(self, states):
        return self.down(nn.functional.gelu(self.up(states)))


class HieraBlock(nn.Module):
    def __init__(self, config, stage, transition, *, decoder=False):
        super().__init__()
        width = config.decoder_hidden_size if decoder else config.embed_dim << stage
        pool = transition and stage <= config.num_query_pool
        source = width // 2 if transition else width
        # Transition blocks still attend over the preceding stage's keys.
        local = not decoder and config.masked_unit_attention[stage - int(transition)]
        windows = config.visible_units if local else 1
        self.input_layernorm = nn.LayerNorm(source, eps=config.layer_norm_eps)
        self.residual_projection = nn.Linear(source, width) if transition else None
        self.self_attn = HieraAttn(
            source, width, config.decoder_num_heads if decoder else config.heads[stage], windows, pool
        )
        self.post_attn_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = HieraMLP(width, int(width * config.mlp_ratio))

    def forward(self, states, output_attentions=False, **kwargs):
        normalized = self.input_layernorm(states)
        if self.residual_projection is not None:
            states = self.residual_projection(normalized)
            if self.self_attn.pool:
                states = states.unflatten(1, (4, -1)).amax(dim=1)
        attn, weights = self.self_attn(normalized)
        states = states + attn
        states = states + self.mlp(self.post_attn_layernorm(states))
        return (states, weights) if output_attentions else states


class HieraEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList()
        self.stage_ends = set()
        for stage, depth in enumerate(config.depths):
            for index in range(depth):
                self.layers.append(HieraBlock(config, stage, stage > 0 and index == 0))
            self.stage_ends.add(len(self.layers))

    def forward(self, states, output_hidden_states, output_attentions):
        hidden = [states] if output_hidden_states else []
        attentions = []
        for index, layer in enumerate(self.layers, 1):
            if output_attentions and index in self.stage_ends:
                states, weights = layer(states, output_attentions=True)
                attentions.append(weights)
            else:
                states = layer(states)
            if output_hidden_states and index in self.stage_ends:
                hidden.append(states)
        return states, tuple(hidden) or None, tuple(attentions) or None


class HieraBase(TypedModelBase):
    patch_layout = PatchLayout()
    config_class = HieraConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        config = copy(config)
        config.bind_layout(self.patch_layout)
        super().__init__(config)
        self.embeddings = HieraEmbeddings(config)
        self.encoder = HieraEncoder(config)

    def _spatial(self, tokens):
        # Stitch the interleaved mask units into a channel-last feature map.
        height, width = (n // 8 for n in self.config.grid_size)
        units = _units(tokens, height * width).unflatten(1, (height, width))
        return units.transpose(2, 3).flatten(1, 2).flatten(2, 3)

    def _encode(self, pixel_values, output_hidden_states, output_attentions):
        if pixel_values.shape[1:] != (self.config.channels, *self.config.image_size):
            raise ValueError("Hiera requires batched channel-first pixels at the configured image size")
        return self.encoder(self.embeddings(pixel_values), output_hidden_states, output_attentions)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HieraEmbeddings):
            init.trunc_normal_(module.position_embedding, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return self.embeddings.patch_embedding


@dataclass
class HieraModelOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    pooler_output: torch.Tensor | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None
    reshaped_hidden_states: tuple | None = None


class HieraBackbone(HieraBase):
    patch_layout = PatchLayout(raster=True)

    def __init__(self, config):
        super().__init__(config)
        config = self.config
        self.hidden_states_norms = nn.ModuleDict({
            name: nn.LayerNorm(config.embed_dim << max(0, i - 1))
            for i, name in zip(config.out_indices, config.out_features)
        })
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, output_attentions=False, **kwargs):
        _, hidden, attentions = self._encode(pixel_values, True, output_attentions)
        maps = tuple(
            norm(self._spatial(hidden[i])).permute(0, 3, 1, 2).contiguous()
            for i, norm in zip(self.config.out_indices, self.hidden_states_norms.values())
        )
        return BackboneOutput(maps, hidden if output_hidden_states else None, attentions)


class HieraFeatureBase(HieraBase):
    def __init__(self, config):
        super().__init__(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def _features(self, pixel_values, output_hidden_states, output_attentions):
        states, hidden, attentions = self._encode(pixel_values, output_hidden_states, output_attentions)
        return states, self.final_layernorm(states.mean(dim=1)), hidden, attentions


class HieraModel(HieraFeatureBase):
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, output_attentions=False, **kwargs):
        states, pooled, hidden, attn = self._features(pixel_values, output_hidden_states, output_attentions)
        spatial = tuple(self._spatial(x) for x in hidden) if hidden else None
        return HieraModelOutput(states, pooled, hidden, attn, spatial)


class HieraForImageClassification(HieraFeatureBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, output_attentions=False, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("Hiera supports classifier inference only")
        _, pooled, hidden, attentions = self._features(pixel_values, output_hidden_states, output_attentions)
        return ImageClassifierOutput(logits=self.classifier(pooled), hidden_states=hidden, attentions=attentions)


def _units(x, count):
    # Undo the interleaved pooling bits inside each surviving unit.
    levels = (x.shape[1] // count).bit_length() // 2
    y = x.reshape(x.shape[0], *([2, 2] * levels), count, x.shape[-1])
    order = list(range(2 * levels - 1, 0, -2)) + list(range(2 * levels, 0, -2))
    return y.permute(0, 2 * levels + 1, *order, 2 * levels + 2).reshape(x.shape[0], count, 2**levels, 2**levels, -1)


class HieraDecoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.decoder_hidden_size
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.decoder_position_embeddings = nn.Parameter(torch.zeros(1, math.prod(c.grid_size) // 16, d))
        self.decoder_embeddings = nn.Linear(c.hidden_size, d)
        self.layers = nn.ModuleList(HieraBlock(c, 0, False, decoder=True) for _ in range(c.decoder_depth))
        self.decoder_norm = nn.LayerNorm(d, eps=c.layer_norm_eps)
        self.decoder_pred = nn.Linear(d, c.channels * 256)

    def forward(self, x, visible, h, w):
        b = visible.shape[0]
        x = self.decoder_embeddings(x)
        grid = self.mask_token.expand(b, h * w, 4, -1).clone()
        grid[visible] = x.reshape(-1, 4, x.shape[-1])
        grid = grid.reshape(b, h, w, 2, 2, -1).transpose(2, 3).reshape(b, h * w * 4, -1)
        x = grid + self.decoder_position_embeddings
        for layer in self.layers:
            x = layer(x)
        return self.decoder_pred(self.decoder_norm(x))


@dataclass
class HieraMAEOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    bool_masked_pos: torch.Tensor | None = None
    ids_restore: torch.Tensor | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


class HieraForPreTraining(HieraBase):
    patch_layout = PatchLayout(masked=True)

    def __init__(self, config):
        super().__init__(config)
        config = self.config
        self.encoder_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.multiscale_fusion = nn.Module()
        self.multiscale_fusion.multi_scale_fusion_heads = nn.ModuleList(
            nn.Conv2d(config.embed_dim << i, config.hidden_size, k, stride=k) for i, k in enumerate((4, 2))
        )
        self.decoder = HieraDecoder(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, noise=None, output_hidden_states=False, output_attentions=False, **kwargs):
        c = self.config
        b = pixel_values.shape[0]
        h, w = (n // 8 for n in c.grid_size)
        if pixel_values.shape[1:] != (c.channels, *c.image_size):
            raise ValueError("Expected channel-first Hiera pixels at configured size")
        if noise is None:
            noise = torch.rand(b, h * w, device=pixel_values.device)
        if noise.shape != (b, h * w):
            raise ValueError("Expected one noise value per mask unit")
        restore = noise.argsort(1).argsort(1)
        visible = restore < c.visible_units
        mask = visible.view(b, 1, h, w)
        pixels = pixel_values * nn.functional.interpolate(mask.float(), scale_factor=32)
        tokens = self.embeddings(pixels)
        tokens = tokens[visible.repeat(1, 64)].reshape(b, -1, c.embed_dim)
        _, hidden, attn = self.encoder(tokens, True, output_attentions)
        fused = []
        for conv, state in zip(self.multiscale_fusion.multi_scale_fusion_heads, hidden[1:3]):
            patches = _units(state, c.visible_units).flatten(0, 1).movedim(-1, 1)
            fused.append(conv(patches).movedim(1, -1).unflatten(0, (b, c.visible_units)))
        states = self.encoder_norm(fused[0] + fused[1] + _units(hidden[-1], c.visible_units))
        logits = self.decoder(states, visible, h, w)
        keep = mask.repeat_interleave(2, 2).repeat_interleave(2, 3).flatten(1)
        target = pixel_values.reshape(b, c.channels, 2 * h, 16, 2 * w, 16).permute(0, 2, 4, 1, 3, 5).reshape_as(logits)
        if c.norm_pix_loss:
            target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()
        loss = nn.functional.mse_loss(logits[~keep].float(), target[~keep].float())
        return HieraMAEOutput(loss, logits, keep, restore, hidden if output_hidden_states else None, attn)
