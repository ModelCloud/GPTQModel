# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.nn import sinusoidal_2d_positions
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.visual_tokens import validate_media_groups

from ..native.auto import NativeModelBase
from ..native.granite.modeling_granite import GraniteModel
from ..native.siglip.modeling_siglip import SiglipEncoder, SiglipModelBase, SiglipVisionEmbeddings
from ..runtime import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    DynamicCache,
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
)
from .configuration import GraniteDoclingConfig, GraniteDoclingTextConfig, GraniteDoclingVisionConfig


@dataclass
class ImageFeatures(BaseModelOutputWithPooling):
    deepstack_features: list | None = None
    router_logits: torch.Tensor | None = None


@dataclass
class DoclingOutput(MultimodalBaseModelOutputWithPast):
    image_outputs: ImageFeatures | None = None
    router_logits: torch.Tensor | None = None


@dataclass
class DoclingLMOutput(MultimodalCausalLMOutputWithPast):
    router_logits: torch.Tensor | None = None
    image_outputs: ImageFeatures | None = None


def pack_patches(x, factor):
    n, patches, channels = x.shape
    side = isqrt(patches)
    grid = side // factor
    return x.reshape(n, grid, factor, grid, factor, channels).transpose(2, 3).reshape(n, grid * grid, -1)


class StackMerger(nn.Module):
    def __init__(self, channels, out):
        super().__init__()
        self.layer_norm = nn.LayerNorm(channels)
        self.linear_1 = nn.Linear(channels, out)
        self.linear_2 = nn.Linear(out, out)

    def forward(self, x):
        return self.linear_2(F.gelu(self.linear_1(self.layer_norm(x))))


class ConnectorPath(nn.Module):
    def __init__(self, config, factor):
        super().__init__()
        self.factor = factor
        out = config.out_hidden_size
        channels = config.hidden_size * factor**2
        self.projection = nn.Linear(channels, out, bias=False)
        tokens_per_side = config.image_size // config.patch_size
        self.register_buffer(
            "pos_embed",
            sinusoidal_2d_positions(tokens_per_side // factor, out),
            persistent=False,
        )
        self.deepstack_mergers = nn.ModuleList(StackMerger(channels, out) for _ in config.deepstack_visual_indexes)

    def forward(self, final, intermediate):
        x = self.projection(pack_patches(final, self.factor))
        deep = [
            layer(pack_patches(h, self.factor)).flatten(0, 1)
            for layer, h in zip(self.deepstack_mergers, intermediate, strict=True)
        ]
        return x + self.pos_embed.to(x.dtype), deep


class Connector(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln_in = nn.LayerNorm(c.hidden_size)
        self.coarse = ConnectorPath(c, c.scale_factor)
        self.fine = ConnectorPath(c, c.scale_factor // 2) if c.use_fine_route else None
        self.ln_mid = nn.LayerNorm(c.out_hidden_size)
        self.mlp_fc2 = nn.Linear(c.out_hidden_size, c.out_hidden_size, bias=False)
        self.ln_out = nn.LayerNorm(c.out_hidden_size)

    def forward(self, x, intermediate, fine):
        path = self.fine if fine else self.coarse
        if path is None:
            raise ValueError("This vision encoder has no fine route")
        x, deep = path(self.ln_in(x), intermediate)
        return self.ln_out(self.mlp_fc2(F.gelu(self.ln_mid(x)))).flatten(0, 1), deep


class GraniteDoclingVisionModel(SiglipModelBase):
    config_class = GraniteDoclingVisionConfig
    attn_features = SiglipModelBase.attn_features | {FEATURE.ATTN_SDPA}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.connector = Connector(config)
        self.post_init()

    def encode(self, pixel_values):
        x = self.embeddings(pixel_values)
        deep = []
        for index, layer in enumerate(self.encoder.layers):
            x = layer(x, attention_mask=None)
            if index in self.config.deepstack_visual_indexes:
                deep.append(x)
        return self.final_layernorm(x), deep

    def forward(self, pixel_values, fine=False, **kwargs):
        final, intermediate = self.encode(pixel_values)
        pooled, deep = self.connector(final, intermediate, fine)
        return ImageFeatures(last_hidden_state=final, pooler_output=pooled, deepstack_features=deep)


class DensityRouter(nn.Module):
    def __init__(self, c):
        super().__init__()
        dim = c.vision_config.hidden_size
        self.att = nn.Linear(dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, c.density_router_hidden_size)
        self.fc2 = nn.Linear(c.density_router_hidden_size, 1)

    def forward(self, x, counts):
        weights = self.att(x).softmax(1)
        tiles = (x * weights).sum(1)
        counts = torch.as_tensor(counts, dtype=torch.long, device=x.device)
        sample_index = torch.repeat_interleave(torch.arange(counts.shape[0], device=x.device), counts)
        samples = tiles.new_zeros(counts.shape[0], tiles.shape[-1]).index_add_(0, sample_index, tiles)
        num_tiles = tiles.new_zeros(counts.shape[0]).index_add_(
            0, sample_index, tiles.new_ones(tiles.shape[0])
        )
        samples = samples / num_tiles.clamp(min=1).unsqueeze(-1)
        return self.fc2(F.gelu(self.fc1(self.norm(samples)))).squeeze(-1)


class GraniteDoclingTextModel(GraniteModel):
    config_class = GraniteDoclingTextConfig

    @staticmethod
    def _deepstack_process(x, visual_pos_masks, visual_embeds):
        x = x.clone()
        x[visual_pos_masks] += visual_embeds.to(x)
        return x

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=(),
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        x = inputs_embeds * self.embedding_multiplier
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.shape[1], device=x.device) + start)[None]
        mask = create_causal_mask(
            config=self.config, inputs_embeds=x, attention_mask=attention_mask, cache=cache, position_ids=position_ids
        )
        rope = self.rotary_emb(x, position_ids=position_ids)
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                attention_mask=mask,
                position_ids=position_ids,
                cache=cache,
                position_embeddings=rope,
                use_cache=use_cache,
                **kwargs,
            )
            if i < len(deepstack_visual_embeds):
                x = self._deepstack_process(x, visual_pos_masks, deepstack_visual_embeds[i])
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class GraniteDoclingModel(NativeModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("pixel_attention_mask", "tile_fine_mask"))

    config_class = GraniteDoclingConfig
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = GraniteDoclingVisionModel(config.vision_config)
        self.text_model = GraniteDoclingTextModel(config.text_config)
        self.density_router = DensityRouter(config) if config.density_router_hidden_size else None
        self.post_init()

    def get_input_embeddings(self):
        return self.text_model.token_embedding

    def get_image_features(self, pixel_values, pixel_attention_mask=None, tile_fine_mask=None, **kwargs):
        if pixel_attention_mask is None:
            pixel_attention_mask = torch.ones(pixel_values.shape[:2], device=pixel_values.device, dtype=torch.bool)
        counts = pixel_attention_mask.sum(-1).tolist()
        out = self.vision_model(pixel_values[pixel_attention_mask.bool()], fine=tile_fine_mask is not None)
        per_tile = out.pooler_output.shape[0] // sum(counts)
        sizes = [n * per_tile for n in counts]
        out.pooler_output = out.pooler_output.split(sizes)
        out.deepstack_features = [d.split(sizes) for d in out.deepstack_features]
        if self.density_router is not None:
            out.router_logits = self.density_router(out.last_hidden_state, counts)
        return out

    def predict_fine_route(self, pixel_values, pixel_attention_mask):
        if self.density_router is None:
            raise ValueError("This model has no density router")
        feats, _ = self.vision_model.encode(pixel_values[pixel_attention_mask.bool()])
        return (
            self.density_router(feats, pixel_attention_mask.sum(-1).tolist()).sigmoid()
            >= self.config.density_router_threshold
        )

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_attention_mask=None,
        tile_fine_mask=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image = (mm_encoder_outputs or {}).get("image")
        if image is None and pixel_values is not None:
            image = self.get_image_features(pixel_values, pixel_attention_mask, tile_fine_mask)
        mask = None
        if image is not None:
            mask = (
                input_ids.eq(self.config.image_token_id)
                if input_ids is not None
                else inputs_embeds.eq(self.get_input_embeddings().weight[self.config.image_token_id]).all(-1)
            )
            img = torch.cat(image.pooler_output).to(inputs_embeds)
            validate_media_groups(
                mask, (part.size(0) for part in image.pooler_output),
                "Image feature count does not match placeholder count",
            )
            inputs_embeds = inputs_embeds.masked_scatter(mask.unsqueeze(-1), img)
        out = self.text_model(
            inputs_embeds=inputs_embeds,
            visual_pos_masks=mask,
            deepstack_visual_embeds=[torch.cat(layer) for layer in image.deepstack_features]
            if image is not None
            else (),
            **kwargs,
        )
        return DoclingOutput(
            **out, image_outputs=image, router_logits=image.router_logits if image is not None else None
        )


class GraniteDoclingForConditionalGeneration(NativeModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("pixel_attention_mask", "tile_fine_mask"))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = GraniteDoclingConfig
    attn_features = SDPA
    _keys_to_ignore_on_load_unexpected = [r"^mtp\."]
    input_modalities = ("image", "text")
    _tied_weights_keys = {"lm_head.weight": "model.text_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = GraniteDoclingModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_image_features(self, pixel_values, pixel_attention_mask=None, tile_fine_mask=None, **kwargs):
        return self.model.get_image_features(
            pixel_values, pixel_attention_mask, tile_fine_mask=tile_fine_mask, **kwargs
        )

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        pixel_values=None,
        tile_fine_mask=None,
        pixel_attention_mask=None,
        mm_encoder_outputs=None,
        labels=None,
        router_labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            tile_fine_mask=tile_fine_mask,
            pixel_attention_mask=pixel_attention_mask,
            mm_encoder_outputs=mm_encoder_outputs,
            use_cache=use_cache,
            **kwargs,
        )
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, keep]) / self.config.text_config.logits_scaling
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=logits.size(-1), **kwargs)
            if labels is not None
            else None
        )
        if router_labels is not None and out.router_logits is not None:
            route_loss = F.binary_cross_entropy_with_logits(out.router_logits, router_labels.to(out.router_logits))
            loss = (loss if loss is not None else 0) + self.config.density_router_loss_weight * route_loss
        return DoclingLMOutput(
            logits=logits,
            loss=loss,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            image_outputs=out.image_outputs,
            router_logits=out.router_logits,
        )
