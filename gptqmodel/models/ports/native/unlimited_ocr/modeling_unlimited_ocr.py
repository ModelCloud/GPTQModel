# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unlimited OCR visual fusion, patch-grid formatting and expert decoder."""

from copy import copy
from math import isqrt
import torch
from torch import nn
from transformers import initialization as init
from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer
from ..llama.modeling_llama import LlamaAttention
from ..deepseek_ocr2.modeling_deepseek_ocr2 import DeepseekOcr2TextDecoderLayer
from transformers.modeling_outputs import BaseModelOutput
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from ..clip.modeling_clip import CLIPEncoder, CLIPEncoderLayer, CLIPAttention
from ..deepseek_ocr2.modeling_deepseek_ocr2 import (
    DeepseekOcr2SamVisionEncoder,
    DeepseekOcr2TextPreTrainedModel,
    DeepseekOcr2TextModel,
    DeepseekOcr2Model,
    DeepseekOcr2ForConditionalGeneration,
    DeepseekOcr2PreTrainedModel,
    DeepseekOcr2ModelOutputWithPooling,
    DeepseekOcr2ModelOutputWithPast,
    DeepseekOcr2CausalLMOutputWithPast,
)
from .configuration_unlimited_ocr import (
    UnlimitedOcrConfig,
    UnlimitedOcrVisionConfig,
    UnlimitedOcrTextConfig,
    UnlimitedOcrVisionEncoderConfig,
    UnlimitedOcrSamVisionConfig,
)
from .generation_unlimited_ocr import UnlimitedOcrGenerationMixin


class UnlimitedOcrModelOutputWithPooling(DeepseekOcr2ModelOutputWithPooling):
    pass


class UnlimitedOcrModelOutputWithPast(DeepseekOcr2ModelOutputWithPast):
    @property
    def image_hidden_states(self):
        return None if self.image_outputs is None else self.image_outputs.pooler_output


class UnlimitedOcrCausalLMOutputWithPast(DeepseekOcr2CausalLMOutputWithPast):
    @property
    def image_hidden_states(self):
        return None if self.image_outputs is None else self.image_outputs.pooler_output


class UnlimitedOcrSamVisionEncoder(DeepseekOcr2SamVisionEncoder):
    config_class = UnlimitedOcrSamVisionConfig


class UnlimitedOcrVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.side = config.image_size // config.patch_size
        self.num_positions = 1 + self.side**2
        self.class_embedding = nn.Parameter(torch.zeros(d))
        self.position_embedding = nn.Embedding(1 + self.side**2, d)
        self.register_buffer("position_ids", torch.arange(1 + self.side**2)[None], persistent=False)

    def forward(self, patch_embeds):
        b, d, h, w = patch_embeds.shape
        tokens = torch.cat((self.class_embedding.expand(b, 1, -1), patch_embeds.flatten(2).transpose(1, 2)), dim=1)
        pos = self.position_embedding(self.position_ids)
        if (h, w) != (self.side, self.side):
            grid = pos[:, 1:].reshape(1, self.side, self.side, d).permute(0, 3, 1, 2)
            grid = nn.functional.interpolate(
                grid.float(), size=(h, w), mode="bicubic", align_corners=False, antialias=True
            ).to(pos.dtype)
            pos = torch.cat((pos[:, :1], grid.flatten(2).transpose(1, 2)), dim=1)
        return tokens + pos


class UnlimitedOcrVisionEncoder(NativePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = UnlimitedOcrVisionEncoderConfig
    _supports_sdpa = True
    _can_record_outputs = {"hidden_states": CLIPEncoderLayer, "attentions": CLIPAttention}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = UnlimitedOcrVisionEmbeddings(config)
        self.pre_layrnorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.encoder = CLIPEncoder(config)
        for layer in self.encoder.layers:
            layer.self_attn.is_causal = False
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, UnlimitedOcrVisionEmbeddings):
            init.normal_(module.class_embedding, std=self.config.hidden_size**-0.5)
            init.copy_(
                module.position_ids, torch.arange(module.position_ids.size(1), device=module.position_ids.device)[None]
            )

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, patch_embeds, **kwargs):
        return self.encoder(self.pre_layrnorm(self.embeddings(patch_embeds)), **kwargs)


class UnlimitedOcrVisionModel(NativePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = UnlimitedOcrVisionConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.sam_encoder = UnlimitedOcrSamVisionEncoder(config.sam_config)
        self.vision_encoder = UnlimitedOcrVisionEncoder(config.encoder_config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        patches = self.sam_encoder(pixel_values).last_hidden_state
        encoded = self.vision_encoder(patches, **kwargs)
        return BaseModelOutput(
            last_hidden_state=torch.cat(
                (encoded.last_hidden_state[:, 1:], patches.flatten(2).transpose(1, 2)), dim=-1
            ),
            hidden_states=encoded.hidden_states,
            attentions=encoded.attentions,
        )


class UnlimitedOcrDynamicReferenceSlidingWindowLayer(DynamicSlidingWindowLayer):
    def __init__(self, sliding_window):
        super().__init__(sliding_window)
        self.prefill_length = None
        self.prefill_cumulative_length = 0
        self.prefill_keys = None
        self.prefill_values = None

    def set_prefill_length(self, length):
        self.prefill_length = length

    def get_max_length(self):
        return -1 if self.prefill_length is None else self.prefill_length + self.sliding_window

    def get_seq_length(self):
        return self.prefill_cumulative_length + self.cumulative_length

    def get_mask_sizes(self, query_length):
        length, offset = super().get_mask_sizes(query_length)
        return self.prefill_cumulative_length + length, offset

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if self.prefill_length is None:
            self.set_prefill_length(key_states.size(-2))
        n = min(self.prefill_length - self.prefill_cumulative_length, key_states.size(-2))
        if n:
            keys = key_states[..., :n, :]
            vals = value_states[..., :n, :]
            self.prefill_keys = keys if self.prefill_keys is None else torch.cat((self.prefill_keys, keys), -2)
            self.prefill_values = vals if self.prefill_values is None else torch.cat((self.prefill_values, vals), -2)
            self.prefill_cumulative_length += n
        if n == key_states.size(-2):
            return self.prefill_keys, self.prefill_values
        k, v = super().update(key_states[..., n:, :], value_states[..., n:, :])
        if self.prefill_keys is None:
            return k, v
        return torch.cat((self.prefill_keys, k), -2), torch.cat((self.prefill_values, v), -2)

    def reorder_cache(self, beam_idx):
        if self.prefill_keys is not None:
            self.prefill_keys = self.prefill_keys.index_select(0, beam_idx.to(self.prefill_keys.device))
            self.prefill_values = self.prefill_values.index_select(0, beam_idx.to(self.prefill_values.device))
        if self.keys is not None and self.keys.numel():
            super().reorder_cache(beam_idx)

    def reset(self):
        super().reset()
        self.prefill_length = None
        self.prefill_cumulative_length = 0
        self.prefill_keys = self.prefill_values = None


# Identify local layers to the generation mixin without registering a library-wide cache implementation.
UnlimitedOcrDynamicReferenceSlidingWindowLayer._layer_type = "reference_sliding_attention"


def _dynamic_cache(config, offloading=False):
    layout = config.layer_types
    framework_config = copy(config)
    framework_config.layer_types = [
        "sliding_attention" if kind == "reference_sliding_attention" else kind for kind in layout
    ]
    cache = DynamicCache(config=framework_config, offloading=offloading)
    for i, kind in enumerate(layout):
        if kind == "reference_sliding_attention":
            cache.layers[i] = UnlimitedOcrDynamicReferenceSlidingWindowLayer(config.sliding_window)
    return cache


class UnlimitedOcrTextAttention(LlamaAttention):
    def forward(self, *args, **kwargs):
        # This family's eager kernel broadcasts the KV head axis directly.
        if self.config._attn_implementation == "eager" and self.config.num_key_value_heads not in (
            1,
            self.config.num_attention_heads,
        ):
            raise RuntimeError("The size of tensor query and key head axes must agree for eager attention")
        return super().forward(*args, **kwargs)


class UnlimitedOcrTextDecoderLayer(DeepseekOcr2TextDecoderLayer):
    attention_class = UnlimitedOcrTextAttention


class UnlimitedOcrTextPreTrainedModel(DeepseekOcr2TextPreTrainedModel):
    config_class = UnlimitedOcrTextConfig


class UnlimitedOcrTextModel(DeepseekOcr2TextModel, UnlimitedOcrTextPreTrainedModel):
    config_class = UnlimitedOcrTextConfig
    layer_class = UnlimitedOcrTextDecoderLayer

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if cache is None and (self.config.use_cache if use_cache is None else use_cache):
            cache = _dynamic_cache(self.config)
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )


class UnlimitedOcrPreTrainedModel(DeepseekOcr2PreTrainedModel):
    config_class = UnlimitedOcrConfig


class UnlimitedOcrModel(DeepseekOcr2Model, UnlimitedOcrPreTrainedModel):
    config_class = UnlimitedOcrConfig
    output_type = UnlimitedOcrModelOutputWithPast
    image_type = UnlimitedOcrModelOutputWithPooling
    vision_type = UnlimitedOcrVisionModel
    text_type = UnlimitedOcrTextModel

    def __init__(self, config):
        super().__init__(config)
        d = config.text_config.hidden_size
        self.image_newline = nn.Parameter(torch.randn(d) * d**-0.5)
        self.post_init()

    def projection_width(self, config):
        return (
            config.vision_config.sam_config.downsample_channels[-1] + config.vision_config.encoder_config.hidden_size
        )

    def combine_views(self, global_view, local_views, grid):
        side = isqrt(global_view.size(0))

        def add_newlines(rows):
            return torch.cat((rows, self.image_newline.expand(rows.size(0), 1, -1)), 1).flatten(0, 1)

        blocks = []
        if len(local_views):
            cols, rows = grid
            size = isqrt(local_views.size(1))
            planes = (
                local_views.reshape(rows, cols, size, size, -1).transpose(1, 2).reshape(rows * size, cols * size, -1)
            )
            blocks.append(add_newlines(planes))
        blocks.extend((add_newlines(global_view.reshape(side, side, -1)), self.view_separator[None]))
        return torch.cat(blocks)

    def get_image_features(
        self, pixel_values, pixel_values_local=None, num_local_patches=None, patches_grid=None, **kwargs
    ):
        return self.encode_views(pixel_values, pixel_values_local, num_local_patches, patches_grid, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_local=None,
        num_local_patches=None,
        patches_grid=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values, pixel_values_local, num_local_patches, patches_grid)
        return self.decode_images(
            input_ids,
            inputs_embeds,
            image,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )


class UnlimitedOcrForConditionalGeneration(
    UnlimitedOcrGenerationMixin, DeepseekOcr2ForConditionalGeneration, UnlimitedOcrPreTrainedModel
):
    config_class = UnlimitedOcrConfig
    decoder_type = UnlimitedOcrModel
    output_type = UnlimitedOcrCausalLMOutputWithPast

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        if (
            model_kwargs.get("cache") is None
            and generation_config.use_cache
            and generation_config.cache_implementation in (None, "dynamic", "offloaded")
        ):
            model_kwargs["cache"] = _dynamic_cache(
                self.config.text_config, generation_config.cache_implementation == "offloaded"
            )
            return
        return super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
        )

    def get_image_features(
        self, pixel_values, pixel_values_local=None, num_local_patches=None, patches_grid=None, **kwargs
    ):
        return self.model.get_image_features(
            pixel_values, pixel_values_local, num_local_patches, patches_grid, **kwargs
        )

    @deprecate_kwarg("past_key_values", "5.40", new_name="cache")
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_local=None,
        num_local_patches=None,
        patches_grid=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_local=pixel_values_local,
            num_local_patches=num_local_patches,
            patches_grid=patches_grid,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )


__all__ = [
    "UnlimitedOcrModel",
    "UnlimitedOcrForConditionalGeneration",
    "UnlimitedOcrPreTrainedModel",
    "UnlimitedOcrTextModel",
    "UnlimitedOcrTextPreTrainedModel",
    "UnlimitedOcrVisionModel",
]
