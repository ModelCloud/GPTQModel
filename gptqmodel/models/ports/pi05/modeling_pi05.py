# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..native.auto import NativeModelBase
from ..native.gemma.modeling_gemma import GemmaAttention, GemmaMLP, GemmaModel, GemmaRotaryEmbedding
from ..native.siglip.modeling_siglip import SiglipVisionModel
from ..runtime import BaseModelOutputWithPast, CausalLMOutputWithPast, GradientCheckpointingLayer, can_return_tuple
from ..runtime import initialization as init
from .configuration_pi05 import PI05Config


class PI05AdaptiveNorm(nn.Module):
    _init_target_attrs = ("dense",)

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.eps = config.rms_norm_eps

    def forward(self, x, condition):
        input_dtype = x.dtype
        normalized = x.float()
        normalized = normalized * torch.rsqrt(normalized.square().mean(-1, keepdim=True) + self.eps)
        scale, shift, gate = self.dense(condition)[:, None, :].chunk(3, dim=-1)
        normalized = normalized * (1.0 + scale.float()) + shift.float()
        return normalized.to(input_dtype), gate.to(input_dtype)


class PI05ActionBlock(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.input_layernorm = PI05AdaptiveNorm(config)
        self.post_attn_layernorm = PI05AdaptiveNorm(config)
        self.self_attn = GemmaAttention(config, index)
        self.mlp = GemmaMLP(config)

    def forward(self, hidden, condition, mask, positions, cache):
        query, gate = self.input_layernorm(hidden, condition)
        attended, _ = self.self_attn(query, position_embeddings=positions, attention_mask=mask, cache=cache)
        hidden = hidden + gate * attended
        mlp_input, gate = self.post_attn_layernorm(hidden, condition)
        return hidden + gate * self.mlp(mlp_input)


class PI05ActionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rotary_emb = GemmaRotaryEmbedding(config)
        self.layers = nn.ModuleList(PI05ActionBlock(config, i) for i in range(config.layers_hidden))
        self.norm = PI05AdaptiveNorm(config)

    def forward(self, hidden, condition, attention_mask, position_ids, cache):
        positions = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, condition, attention_mask, positions, cache)
        return self.norm(hidden, condition)[0]


class PI05VisionLanguage(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.vision_tower = SiglipVisionModel(config.vision_config)
        self.language_model = GemmaModel(config.text_config)
        self.multi_modal_projector = nn.Module()
        self.multi_modal_projector.linear = nn.Linear(config.vision_config.hidden_size, config.projection_dim)


class PI05ModelBase(NativeModelBase):
    config_class = PI05Config
    base_model_prefix = "model"
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["PI05ActionBlock", "GemmaDecoderLayer", "SiglipEncoderLayer"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, PI05AdaptiveNorm):
            init.zeros_(module.dense.weight)
            init.zeros_(module.dense.bias)


class PI05Model(PI05ModelBase):
    def __init__(self, config):
        super().__init__(config)
        config.dit_config._attn_implementation = config.dit_config._attn_implementation or config._attn_implementation
        self.dit = PI05ActionTransformer(config.dit_config)
        self.vlm = PI05VisionLanguage(config.vlm_config)
        self.post_init()

    def embed_prefix(self, input_ids, pixel_values, pixel_attention_mask=None, attention_mask=None):
        is_image = input_ids == self.config.vlm_config.image_token_index
        words = self.vlm.language_model.token_embedding(input_ids.masked_fill(is_image, 0))
        if pixel_values is None:
            return words
        if pixel_values.ndim == 4:
            pixel_values = pixel_values.unsqueeze(1)
        batch, views = pixel_values.shape[:2]
        patches = self.vlm.vision_tower(pixel_values.flatten(0, 1)).last_hidden_state
        images = self.vlm.multi_modal_projector.linear(patches).reshape(batch, views, patches.shape[1], -1)
        if pixel_attention_mask is not None:
            # Pack available views in camera order, independently for each example.
            order = (~pixel_attention_mask.bool()).long().argsort(dim=1, stable=True)
            order = order.masked_fill(~pixel_attention_mask.bool().gather(1, order), 0)
            images = images.gather(1, order[:, :, None, None].expand_as(images))
        images = images.flatten(1, 2)
        patch_ids = (is_image.long().cumsum(-1) - 1).clamp(0, images.shape[1] - 1)
        return torch.where(is_image[:, :, None], images.gather(1, patch_ids[:, :, None].expand_as(words)), words)

    @staticmethod
    def _attention_mask(visible, embeds, config):
        if config._attn_implementation == "eager":
            return torch.zeros_like(visible, dtype=embeds.dtype).masked_fill(~visible, torch.finfo(embeds.dtype).min)
        return visible

    def _encode_prefix(self, embeds, valid, position_ids=None):
        positions = valid.long().cumsum(-1) - 1 if position_ids is None else position_ids
        visible = valid[:, None, None, :].expand(-1, 1, valid.shape[1], -1)
        visible = self._attention_mask(visible, embeds, self.vlm.language_model.config)
        return self.vlm.language_model(
            inputs_embeds=embeds, position_ids=positions, attention_mask=visible, use_cache=True
        ).cache

    @can_return_tuple
    def forward(
        self,
        action_embeds,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        pixel_attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        cache=None,
        timestep_embeds=None,
        **kwargs,
    ):
        if cache is None:
            if inputs_embeds is None:
                inputs_embeds = self.embed_prefix(input_ids, pixel_values, pixel_attention_mask, attention_mask)
            if attention_mask is None:
                attention_mask = torch.ones(inputs_embeds.shape[:2], device=inputs_embeds.device, dtype=torch.bool)
                if position_ids is None:
                    position_ids = 1 + torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)[None]
            cache = self._encode_prefix(inputs_embeds, attention_mask.bool(), position_ids)
        batch, steps = action_embeds.shape[:2]
        if attention_mask is None:
            attention_mask = torch.ones(batch, cache.get_seq_length(), device=action_embeds.device, dtype=torch.bool)
        prefix = attention_mask.bool()
        pos = prefix.long().sum(1, keepdim=True) + torch.arange(steps, device=action_embeds.device)
        visible = F.pad(prefix, (0, steps), value=True)[:, None, None, :].expand(-1, 1, steps, -1)
        visible = self._attention_mask(visible, action_embeds, self.config.dit_config)
        hidden = self.dit(action_embeds, timestep_embeds, visible, pos, cache)
        return BaseModelOutputWithPast(last_hidden_state=hidden, cache=cache)


class PI05ActionTimeEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.dit_config.hidden_size
        self.action_in_proj = nn.Linear(config.max_action_dim, width)
        self.time_mlp_in = nn.Linear(width, width)
        self.time_mlp_out = nn.Linear(width, width)
        self.min_period = config.min_period
        self.max_period = config.max_period
        fraction = torch.linspace(0.0, 1.0, width // 2, dtype=torch.float32)
        period = self.min_period * (self.max_period / self.min_period) ** fraction
        self.register_buffer("sinusoid_freq", 1.0 / period * 2 * math.pi, persistent=False)

    def forward(self, noise, timestep):
        action_embeds = self.action_in_proj(noise.to(self.action_in_proj.weight.dtype))
        device_type = timestep.device.type if isinstance(timestep.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            sinusoid_freq = self.sinusoid_freq[None, :]
            emb = sinusoid_freq * timestep[:, None]
            time_embeds = torch.cat([emb.sin(), emb.cos()], dim=1)
        time_embeds = time_embeds.to(dtype=action_embeds.dtype)
        time = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time_embeds))))
        return action_embeds, time


class PI05ForConditionalGeneration(PI05ModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.model = PI05Model(config)
        self.embed_action_time = PI05ActionTimeEmbedding(config)
        self.action_out_proj = nn.Linear(config.dit_config.hidden_size, config.max_action_dim)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        noise=None,
        timestep=None,
        pixel_attention_mask=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        cache=None,
        actions=None,
        **kwargs,
    ):
        anchor = next(x for x in (actions, noise, input_ids, inputs_embeds) if x is not None)
        batch = anchor.shape[0]
        if noise is None:
            noise = torch.randn(
                batch, self.config.chunk_size, self.config.max_action_dim,
                device=anchor.device, dtype=self.action_out_proj.weight.dtype,
            )
        if timestep is None:
            distribution = torch.distributions.Beta(
                self.config.time_sampling_beta_alpha, self.config.time_sampling_beta_beta
            )
            timestep = (
                distribution.sample((batch,)).to(anchor.device) * self.config.time_sampling_scale
                + self.config.time_sampling_offset
            )
        noisy = (
            noise
            if actions is None
            else (timestep[:, None, None] * noise + (1 - timestep[:, None, None]) * actions).to(actions.dtype)
        )
        tokens, time = self.embed_action_time(noisy, timestep)
        output = self.model(
            tokens,
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            pixel_attention_mask=pixel_attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            timestep_embeds=time,
        )
        velocity = self.action_out_proj(output.last_hidden_state)
        loss = None if actions is None else F.mse_loss(noise - actions, velocity, reduction=self.config.loss_reduction)
        return CausalLMOutputWithPast(loss=loss, logits=velocity, cache=output.cache)

    @torch.no_grad()
    def sample_actions(
        self,
        input_ids,
        pixel_values,
        noise=None,
        attention_mask=None,
        pixel_attention_mask=None,
        num_steps=None,
        **kwargs,
    ):
        steps = self.config.inference_steps if num_steps is None else num_steps
        if steps < 1:
            raise ValueError("num_steps must be positive")
        if noise is None:
            noise = torch.randn(
                input_ids.shape[0], self.config.chunk_size, self.config.max_action_dim,
                device=input_ids.device, dtype=pixel_values.dtype,
            )
        position_ids = None
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
            position_ids = 1 + torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        embeds = self.model.embed_prefix(input_ids, pixel_values, pixel_attention_mask, attention_mask)
        cache = self.model._encode_prefix(embeds, attention_mask.bool(), position_ids)
        for step in range(steps):
            time = torch.full((input_ids.shape[0],), 1 - step / steps, device=noise.device)
            prediction = self(noise=noise, timestep=time, cache=cache, attention_mask=attention_mask)
            noise = noise - prediction.logits / steps
            cache.crop(-noise.shape[1])
        return noise
