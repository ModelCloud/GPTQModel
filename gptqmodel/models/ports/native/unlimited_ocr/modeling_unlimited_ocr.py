# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unlimited OCR visual fusion, patch-grid formatting and expert decoder."""

from copy import copy
from math import isqrt

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import TextTraits

from ...runtime import (
    BaseModelOutput,
    DynamicCache,
    DynamicSlidingWindowLayer,
    StaticCache,
    StaticSlidingWindowLayer,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
)
from ...runtime import initialization as init
from ..auto import NativeModelBase
from ..clip.modeling_clip import CLIPAttn, CLIPEncoder, CLIPEncoderLayer
from ..deepseek_ocr2.modeling_deepseek_ocr2 import (
    DeepseekOcr2CausalLMOutputWithPast,
    DeepseekOcr2ForConditionalGeneration,
    DeepseekOcr2Model,
    DeepseekOcr2ModelBase,
    DeepseekOcr2ModelOutputWithPast,
    DeepseekOcr2ModelOutputWithPooling,
    DeepseekOcr2SamVisionEncoder,
    DeepseekOcr2TextDecoderLayer,
    DeepseekOcr2TextModel,
    DeepseekOcr2TextModelBase,
)
from ..llama.modeling_llama import LlamaAttn, apply_rotary_pos_emb
from .configuration_unlimited_ocr import (
    UnlimitedOcrConfig,
    UnlimitedOcrSamVisionConfig,
    UnlimitedOcrTextConfig,
    UnlimitedOcrVisionConfig,
    UnlimitedOcrVisionEncoderConfig,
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
    position_antialias = True


class UnlimitedOcrVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.side = config.image_size // config.patch_size
        self.num_positions = 1 + self.side**2
        self.class_embedding = nn.Parameter(torch.zeros(d))
        self.position_embedding = nn.Embedding(1 + self.side**2, d)
        self.register_buffer("position_ids", torch.arange(1 + self.side**2)[None], persistent=False)

    def rebuild_non_persistent_buffers(self):
        return {"position_ids": torch.arange(self.num_positions)[None]}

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


class UnlimitedOcrVisionEncoder(NativeModelBase):
    supports_experts = True

    config_class = UnlimitedOcrVisionEncoderConfig
    attn_features = SDPA
    _can_record_outputs = {"hidden_states": CLIPEncoderLayer, "attentions": CLIPAttn}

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


class UnlimitedOcrVisionModel(NativeModelBase):
    supports_experts = True

    config_class = UnlimitedOcrVisionConfig
    attn_features = SDPA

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


class UnlimitedOcrStaticReferenceSlidingWindowLayer(StaticSlidingWindowLayer):
    def __init__(self, max_cache_len, sliding_window):
        super().__init__(max_cache_len, sliding_window)
        self.sliding_window = self.max_cache_len
        self.prefill_max_cache_len = max_cache_len - self.max_cache_len
        self.prefill_length = None
        self.prefill_cumulative_length = 0
        self.prefill_keys = self.prefill_values = None
        self.all_keys = self.all_values = None

    def set_prefill_length(self, length):
        self.prefill_length = min(length, self.prefill_max_cache_len)

    def get_max_length(self):
        return self.max_cache_len + (
            self.prefill_max_cache_len if self.prefill_length is None else self.prefill_length
        )

    def get_mask_sizes(self, query_length):
        prefix = min(query_length, self.prefill_max_cache_len) if self.prefill_length is None else self.prefill_length
        n = min(prefix - self.prefill_cumulative_length, query_length)
        width, offset = super().get_mask_sizes(query_length - n)
        return prefix + width, offset

    def get_seq_length(self):
        return self.prefill_cumulative_length + self.cumulative_length_int

    def lazy_initialization(self, key_states, value_states):
        if self.prefill_length is None:
            self.set_prefill_length(key_states.size(-2))
        super().lazy_initialization(key_states, value_states)

        def allocate(tensor):
            shape = (*tensor.shape[:-2], self.get_max_length(), tensor.size(-1))
            storage = tensor.new_zeros(shape)
            return storage, storage[..., : self.prefill_length, :], storage[..., self.prefill_length :, :]

        self.all_keys, self.prefill_keys, self.keys = allocate(key_states)
        self.all_values, self.prefill_values, self.values = allocate(value_states)

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        start = self.prefill_cumulative_length
        n = min(self.prefill_length - start, key_states.size(-2))
        if n:
            self.prefill_keys[..., start : start + n, :].copy_(key_states[..., :n, :])
            self.prefill_values[..., start : start + n, :].copy_(value_states[..., :n, :])
            self.prefill_cumulative_length += n
        if n < key_states.size(-2):
            keys, values = super().update(key_states[..., n:, :], value_states[..., n:, :])
            if keys is not self.keys:
                return torch.cat((self.prefill_keys, keys), dim=-2), torch.cat((self.prefill_values, values), dim=-2)
        return self.all_keys, self.all_values

    def reset(self):
        super().reset()
        self.prefill_cumulative_length = 0
        if self.is_initialized:
            self.prefill_keys.zero_()
            self.prefill_values.zero_()


UnlimitedOcrStaticReferenceSlidingWindowLayer._layer_type = "reference_sliding_attention"


def _reference_cache(config, offloading=False, max_cache_len=None):
    layout = config.layer_types
    framework_config = copy(config)
    framework_config.layer_types = [
        "sliding_attention" if kind == "reference_sliding_attention" else kind for kind in layout
    ]
    cache = (
        DynamicCache(config=framework_config, offloading=offloading)
        if max_cache_len is None
        else StaticCache(config=framework_config, max_cache_len=max_cache_len, offloading=offloading)
    )
    for i, kind in enumerate(layout):
        if kind == "reference_sliding_attention":
            cache.layers[i] = (
                UnlimitedOcrDynamicReferenceSlidingWindowLayer(config.sliding_window)
                if max_cache_len is None
                else UnlimitedOcrStaticReferenceSlidingWindowLayer(max_cache_len, config.sliding_window)
            )
    return cache


class UnlimitedOcrTextAttn(LlamaAttn):
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        if isinstance(attention_mask, dict):
            attention_mask = attention_mask[self.config.layer_types[self.layer_idx]]
        if self.config.resolved_attn != "eager":
            return super().forward(hidden_states, position_embeddings, attention_mask, cache, **kwargs)
        shape = (*hidden_states.shape[:2], -1, self.head_dim)
        query, key, value = [
            proj(hidden_states).reshape(shape).transpose(1, 2) for proj in (self.q, self.k, self.v)
        ]
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        scores = (query @ key.transpose(-1, -2)) * self.scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        weights = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
        weights = nn.functional.dropout(weights, p=self.attention_dropout, training=self.training)
        result = (weights @ value).transpose(1, 2).reshape(*hidden_states.shape[:2], -1)
        return self.out(result), weights


class UnlimitedOcrTextDecoderLayer(DeepseekOcr2TextDecoderLayer):
    attn_class = UnlimitedOcrTextAttn


class UnlimitedOcrTextModelBase(DeepseekOcr2TextModelBase):
    config_class = UnlimitedOcrTextConfig


class UnlimitedOcrTextModel(DeepseekOcr2TextModel, UnlimitedOcrTextModelBase):
    config_class = UnlimitedOcrTextConfig
    layer_class = UnlimitedOcrTextDecoderLayer

    @staticmethod
    def prepare_attn_mask(config, inputs_embeds, attention_mask, cache, position_ids, *, cu_seq_lens_q=None):
        if isinstance(attention_mask, dict):
            return attention_mask
        masks = {}
        for kind in dict.fromkeys(config.layer_types):
            idx = config.layer_types.index(kind)
            extra = {}
            if kind == "reference_sliding_attention":
                length = inputs_embeds.shape[1]
                prefix = None if cache is None else cache.layers[idx].prefill_length
                if prefix is None:
                    prefix = length
                offset = 0 if cache is None else cache.get_mask_sizes(length, idx)[1]

                def reference_window(batch, head, query, key, prefix=prefix, offset=offset):
                    return (key < prefix + offset) | (key > query - config.sliding_window)

                extra["and_mask_function"] = reference_window
            masks[kind] = create_causal_mask(
                config, inputs_embeds, attention_mask, cache, position_ids, layer_idx=idx, **extra
            )
        return next(iter(masks.values())) if len(masks) == 1 else masks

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
            cache = _reference_cache(self.config)
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )


class UnlimitedOcrModelBase(DeepseekOcr2ModelBase):
    config_class = UnlimitedOcrConfig
    _keys_to_ignore_on_load_unexpected = [
        r"model\.vision_model\.embeddings\.patch_embedding\.",
        r"model\.vision_tower\.vision_encoder\.embeddings\.patch_embedding\.",
    ]


class UnlimitedOcrModel(DeepseekOcr2Model, UnlimitedOcrModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("pixel_values_local", "num_local_patches", "patches_grid"))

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
    UnlimitedOcrGenerationMixin, DeepseekOcr2ForConditionalGeneration, UnlimitedOcrModelBase
):
    image_inputs = EncoderInputTraits("pixel_values", ("pixel_values_local", "num_local_patches", "patches_grid"))

    forward_traits = MEDIA_FORWARD
    text_traits = TextTraits(full_prefill=True)
    config_class = UnlimitedOcrConfig
    decoder_type = UnlimitedOcrModel
    output_type = UnlimitedOcrCausalLMOutputWithPast

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        if (
            model_kwargs.get("cache") is None
            and generation_config.use_cache
            and generation_config.cache_implementation in (None, "dynamic", "offloaded", "static", "offloaded_static")
        ):
            implementation = generation_config.cache_implementation or "dynamic"
            model_kwargs["cache"] = _reference_cache(
                self.config.text_config,
                "offloaded" in implementation,
                max(max_cache_length, generation_config.max_cache_len or 0) if "static" in implementation else None,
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
    "UnlimitedOcrModelBase",
    "UnlimitedOcrTextModel",
    "UnlimitedOcrTextModelBase",
    "UnlimitedOcrVisionModel",
]
