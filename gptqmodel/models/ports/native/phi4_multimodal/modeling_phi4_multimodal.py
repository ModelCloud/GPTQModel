# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi-4 decoder with tiled image and acoustic feature embeddings."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_bidirectional_mask
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.output_capturing import capture_outputs

from ...runtime import BaseModelOutputWithPooling
from ..clip.modeling_clip import eager_attention_forward as simple_eager_attention_forward
from ..phi3.modeling_phi3 import (
    Phi3Attention as Phi4MultimodalAttention,
)
from ..phi3.modeling_phi3 import (
    Phi3DecoderLayer as Phi4MultimodalDecoderLayer,
)
from ..phi3.modeling_phi3 import (
    Phi3ForCausalLM,
    Phi3Model,
    Phi3PreTrainedModel,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
    rotate_half,
)
from ..phi3.modeling_phi3 import (
    Phi3MLP as Phi4MultimodalMLP,
)
from ..phi3.modeling_phi3 import (
    Phi3RMSNorm as Phi4MultimodalRMSNorm,
)
from ..phi3.modeling_phi3 import (
    Phi3RotaryEmbedding as Phi4MultimodalRotaryEmbedding,
)
from ..siglip.modeling_siglip import (
    SiglipAttention,
    SiglipEncoder,
    SiglipEncoderLayer,
)
from ..siglip.modeling_siglip import (
    SiglipMLP as Phi4MultimodalVisionMLP,
)
from ..siglip.modeling_siglip import (
    SiglipMultiheadAttentionPoolingHead as Phi4MultimodalVisionMultiheadAttentionPoolingHead,
)
from .audio_encoder import (
    Phi4MultimodalAudioAttention,
    Phi4MultimodalAudioConformerEncoderLayer,
    Phi4MultimodalAudioConvModule,
    Phi4MultimodalAudioDepthWiseSeparableConv1d,
    Phi4MultimodalAudioEmbedding,
    Phi4MultimodalAudioGluPointWiseConv,
    Phi4MultimodalAudioMeanVarianceNormLayer,
    Phi4MultimodalAudioMLP,
    Phi4MultimodalAudioModel,
    Phi4MultimodalAudioNemoConvSubsampling,
    Phi4MultimodalAudioPreTrainedModel,
    Phi4MultimodalAudioRelativeAttentionBias,
    adaptive_enc_mask,
    unfold_tensor,
)
from .configuration_phi4_multimodal import Phi4MultimodalConfig, Phi4MultimodalVisionConfig


class Phi4MultimodalVisionAttention(SiglipAttention):
    is_causal = True


class Phi4MultimodalVisionEncoderLayer(SiglipEncoderLayer):
    attention_type = Phi4MultimodalVisionAttention


class Phi4MultimodalVisionEncoder(SiglipEncoder):
    layer_type = Phi4MultimodalVisionEncoderLayer


class Phi4MultimodalVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.num_patches_per_side = config.image_size // config.patch_size
        self.patch_embedding = nn.Conv2d(
            config.channels, config.hidden_size, self.patch_size, stride=self.patch_size, padding="valid"
        )
        self.position_embedding = nn.Embedding(self.num_patches_per_side**2, config.hidden_size)

    def interpolate_pos_encoding(self, embeddings, height, width):
        side = self.num_patches_per_side
        grid = self.position_embedding.weight.reshape(1, side, side, -1).permute(0, 3, 1, 2)
        return (
            F.interpolate(
                grid, size=(height // self.patch_size, width // self.patch_size), mode="bicubic", align_corners=False
            )
            .flatten(2)
            .transpose(1, 2)
        )

    def forward(self, pixel_values, patch_attention_mask):
        tokens = self.patch_embedding(pixel_values.to(self.patch_embedding.weight)).flatten(2).transpose(1, 2)
        mask = patch_attention_mask.bool()
        side = self.num_patches_per_side
        boundaries = torch.arange(1 / side, 1, 1 / side, device=tokens.device)

        def bins(lengths, extent):
            fractions = (torch.arange(extent, device=tokens.device)[None, :] * (1 / lengths[:, None])).clamp(
                max=1 - 1e-6
            )
            return torch.bucketize(fractions, boundaries, right=True)

        rows = bins(mask[:, :, 0].sum(1), mask.shape[1])
        cols = bins(mask[:, 0, :].sum(1), mask.shape[2])
        positions = (rows[:, :, None] * side + cols[:, None, :]).masked_fill(~mask, 0)
        return tokens + self.position_embedding(positions.flatten(1))


class Phi4MultimodalVisionPreTrainedModel(Phi3PreTrainedModel):
    config_class = Phi4MultimodalVisionConfig
    main_input_name = "pixel_values"
    _can_record_outputs = {
        "hidden_states": Phi4MultimodalVisionEncoderLayer,
        "attentions": Phi4MultimodalVisionAttention,
    }


class Phi4MultimodalVisionModel(Phi4MultimodalVisionPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = Phi4MultimodalVisionEmbeddings(config)
        self.encoder = Phi4MultimodalVisionEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.head = Phi4MultimodalVisionMultiheadAttentionPoolingHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.patch_embedding

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, patch_attention_mask=None, **kwargs):
        if patch_attention_mask is None:
            p = self.config.patch_size
            patch_attention_mask = torch.ones(
                pixel_values.size(0),
                pixel_values.size(-2) // p,
                pixel_values.size(-1) // p,
                dtype=torch.bool,
                device=pixel_values.device,
            )
        x = self.embeddings(pixel_values, patch_attention_mask)
        valid = patch_attention_mask.flatten(1).bool()
        mask = create_bidirectional_mask(self.config, x, valid)
        x = self.final_layernorm(self.encoder(x, mask, **kwargs).last_hidden_state)
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=self.head(x, valid))


class Phi4MultimodalImageEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        cfg = config.vision_config
        self.config = config
        self.layer_idx = cfg.feature_layer
        self.crop_size = cfg.crop_size
        self.image_dim_out = cfg.hidden_size
        self.num_img_tokens = (cfg.image_size // cfg.patch_size // 2) ** 2
        self.global_img_feature_extensor = nn.Parameter(torch.zeros(1, 1, cfg.hidden_size))
        self.sub_img_feature_extensor = nn.Parameter(torch.zeros(1, 1, 1, cfg.hidden_size))
        self.drop = nn.Dropout(config.embd_pdrop)
        self.img_processor = Phi4MultimodalVisionModel(cfg)
        self.image_token_compression = nn.AvgPool2d(2)
        self.img_projection_up = nn.Linear(cfg.hidden_size, config.hidden_size)
        self.img_projection_down = nn.Linear(config.hidden_size, config.hidden_size)

    def get_img_features(self, img_embeds, attention_mask=None):
        output = self.img_processor(
            img_embeds, patch_attention_mask=attention_mask, output_hidden_states=True, return_dict=True
        )
        tokens = output.hidden_states[self.layer_idx]
        side = math.isqrt(tokens.shape[1])
        raster = tokens.reshape(-1, side, side, self.image_dim_out).permute(0, 3, 1, 2)
        return self.image_token_compression(raster).flatten(2).transpose(1, 2)

    def _rows(self, raster):
        separator = self.sub_img_feature_extensor.expand(1, raster.size(1), 1, -1)
        return torch.cat((raster, separator), dim=2).flatten(1, 2)

    def forward(self, input_ids, inputs_embeds, image_pixel_values, image_sizes=None, image_attention_mask=None):
        batch, tiles = image_pixel_values.shape[:2]
        mask = image_attention_mask.flatten(0, 1).bool() if image_attention_mask is not None else None
        tokens = self.get_img_features(image_pixel_values.flatten(0, 1), mask).reshape(
            batch, tiles, -1, self.image_dim_out
        )
        side = math.isqrt(tokens.size(2))
        streams = []
        for i, (height, width) in enumerate(image_sizes.reshape(-1, 2).tolist()):
            rows, cols = height // self.crop_size, width // self.crop_size
            global_tokens = self._rows(tokens[i, :1].reshape(1, side, side, -1))
            local = (
                tokens[i, 1 : 1 + rows * cols]
                .reshape(rows, cols, side, side, -1)
                .transpose(1, 2)
                .reshape(1, rows * side, cols * side, -1)
            )
            if image_attention_mask is not None:
                valid = (
                    image_attention_mask[i, 1 : 1 + rows * cols, ::2, ::2]
                    .reshape(rows, cols, side, side)
                    .transpose(1, 2)
                    .reshape(rows * side, cols * side)
                )
                local = local[:, : int(valid[:, 0].sum()), : int(valid[0].sum())]
            features = torch.cat((self._rows(local), self.global_img_feature_extensor, global_tokens), dim=1)
            streams.append(self.img_projection_down(F.gelu(self.img_projection_up(features))))
        values = torch.cat(streams, dim=1).squeeze(0).to(inputs_embeds)
        return inputs_embeds.index_put(
            (input_ids == self.config.vision_config.image_token_id).nonzero(as_tuple=True), values
        )


class Phi4MultimodalFeatureEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.image_token_id = config.vision_config.image_token_id
        self.audio_token_id = config.audio_config.audio_token_id
        self.image_embed = Phi4MultimodalImageEmbedding(config)
        self.audio_embed = Phi4MultimodalAudioEmbedding(config)

    def forward(
        self,
        input_ids,
        inputs_embeds,
        image_pixel_values=None,
        audio_input_features=None,
        image_sizes=None,
        image_attention_mask=None,
        audio_embed_sizes=None,
        audio_attention_mask=None,
    ):
        image = image_pixel_values is not None and (input_ids == self.image_token_id).any()
        if image:
            inputs_embeds = self.image_embed(
                input_ids, inputs_embeds, image_pixel_values, image_sizes, image_attention_mask
            )
        if audio_input_features is not None and (input_ids == self.audio_token_id).any():
            inputs_embeds = self.audio_embed(
                input_ids,
                inputs_embeds,
                audio_input_features,
                audio_embed_sizes,
                audio_attention_mask,
                "vision" if image_pixel_values is not None else "speech",
            )
        return inputs_embeds


class Phi4MultimodalPreTrainedModel(Phi3PreTrainedModel):
    config_class = Phi4MultimodalConfig


class Phi4MultimodalModel(Phi3Model, Phi4MultimodalPreTrainedModel):
    config_class = Phi4MultimodalConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_dropout = nn.Dropout(config.embd_pdrop)
        self.embed_tokens_extend = Phi4MultimodalFeatureEmbedding(config)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        image_pixel_values=None,
        image_sizes=None,
        image_attention_mask=None,
        audio_input_features=None,
        audio_embed_sizes=None,
        audio_attention_mask=None,
        use_cache=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            embeddings = self.token_embedding(input_ids)
            inputs_embeds = self.embed_tokens_extend(
                input_ids,
                embeddings,
                image_pixel_values,
                audio_input_features,
                image_sizes,
                image_attention_mask,
                audio_embed_sizes,
                audio_attention_mask,
            )
        return super().forward(
            inputs_embeds=self.embed_dropout(inputs_embeds),
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )


class Phi4MultimodalForCausalLM(Phi3ForCausalLM, Phi4MultimodalPreTrainedModel):
    config_class = Phi4MultimodalConfig

    def __init__(self, config):
        Phi4MultimodalPreTrainedModel.__init__(self, config)
        self.model = Phi4MultimodalModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        image_pixel_values=None,
        image_sizes=None,
        image_attention_mask=None,
        audio_input_features=None,
        audio_embed_sizes=None,
        audio_attention_mask=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            image_pixel_values=image_pixel_values,
            image_sizes=image_sizes,
            image_attention_mask=image_attention_mask,
            audio_input_features=audio_input_features,
            audio_embed_sizes=audio_embed_sizes,
            audio_attention_mask=audio_attention_mask,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    @deprecate_kwarg("past_key_values", "5.40", new_name="cache")
    def prepare_inputs_for_generation(
        self,
        input_ids,
        cache=None,
        attention_mask=None,
        inputs_embeds=None,
        image_pixel_values=None,
        image_sizes=None,
        image_attention_mask=None,
        audio_input_features=None,
        audio_embed_sizes=None,
        audio_attention_mask=None,
        position_ids=None,
        use_cache=True,
        logits_to_keep=0,
        **kwargs,
    ):
        inputs = GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids,
            cache=cache,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )
        if cache is None or cache.get_seq_length() == 0:
            inputs.update(
                image_pixel_values=image_pixel_values,
                image_sizes=image_sizes,
                image_attention_mask=image_attention_mask,
                audio_input_features=audio_input_features,
                audio_embed_sizes=audio_embed_sizes,
                audio_attention_mask=audio_attention_mask,
            )
        return inputs


__all__ = [
    "Phi4MultimodalAudioPreTrainedModel",
    "Phi4MultimodalAudioModel",
    "Phi4MultimodalVisionPreTrainedModel",
    "Phi4MultimodalVisionModel",
    "Phi4MultimodalPreTrainedModel",
    "Phi4MultimodalModel",
    "Phi4MultimodalForCausalLM",
]
