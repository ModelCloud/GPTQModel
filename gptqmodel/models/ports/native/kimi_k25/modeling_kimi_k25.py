# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed image and video patches for Kimi K2.5."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    GradientCheckpointingLayer,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    can_return_tuple,
    capture_outputs,
    slice_logits_to_keep,
)
from ...runtime import initialization as init
from ..auto import NativeModel, NativeModelBase
from ..llama.modeling_llama import apply_rotary_pos_emb, eager_attn_forward
from .configuration_kimi_k25 import Kimi_K25Config, Kimi_K25VisionConfig


class Kimi_K25VisionPositionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.position_embeddings = nn.Parameter(
            torch.empty(config.pos_emb_height, config.pos_emb_width, config.hidden_size)
        )
        self.register_buffer("time_position_embeddings", self.time_table(), persistent=False)

    def time_table(self, device=None):
        config = self.config
        width = config.hidden_size
        inv = 10000 ** (-torch.arange(width // 2, device=device).float() / (width // 2))
        angles = torch.arange(config.pos_emb_time, device=device)[:, None] * inv
        return F.pad(torch.cat((angles.sin(), angles.cos()), -1), (0, 0, 1, 0))

    def forward(self, hidden_states, grid_thw, **kwargs):
        positions = []
        for t, h, w in grid_thw.tolist():
            grid = self.position_embeddings
            if grid.shape[:2] != (h, w):
                grid = (
                    F.interpolate(
                        grid.permute(2, 0, 1)[None].float(), size=(h, w), mode="bicubic", align_corners=False
                    )[0]
                    .permute(1, 2, 0)
                    .to(grid.dtype)
                )
            temporal = self.time_position_embeddings[1 : t + 1] if t > 1 else self.time_position_embeddings[:1]
            positions.append((grid[None] + temporal[:, None, None]).reshape(-1, grid.size(-1)))
        return hidden_states + torch.cat(positions).to(hidden_states)


class Kimi_K25VisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Conv2d(3, config.hidden_size, config.patch_size, stride=config.patch_size)
        self.pos_emb = Kimi_K25VisionPositionEmbeddings(config)

    def forward(self, pixel_values, grid_thw, **kwargs):
        return self.pos_emb(self.proj(pixel_values.to(self.proj.weight.dtype)).flatten(1), grid_thw)


class Kimi_K25VisionRotaryEmbedding(nn.Module):
    initialize_rotary_pair = True

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rope_type = "axial"
        freq = self.frequencies()
        self.register_buffer("inv_freq", freq, persistent=False)
        self.register_buffer("original_inv_freq", freq.clone(), persistent=False)

    def compute_axial_rope_parameters(self, config, **kwargs):
        return self.frequencies(kwargs.get("device")), 1.0

    def frequencies(self, device=None):
        dim = self.config.hidden_size // self.config.attn_heads // 2
        return 1 / (
            self.config.rope_parameters["rope_theta"] ** (torch.arange(0, dim, 2, device=device).float() / dim)
        )

    def forward(self, x, position_ids):
        angles = (self.inv_freq[:, None] * position_ids.flip(-1)[:, None, :]).flatten(1)
        angles = torch.cat((angles, angles), -1)
        return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


class Kimi_K25VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.act = ACT2FN[config.hidden_act]
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x):
        return self.down(self.act(self.up(x)))


class Kimi_K25VisionAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.hidden_size // config.attn_heads
        self.is_causal = False
        self.kv_groups = 1
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.q = nn.Linear(config.hidden_size, config.hidden_size)
        self.k = nn.Linear(config.hidden_size, config.hidden_size)
        self.v = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, segment_lengths=None, **kwargs):
        def project(linear):
            return linear(hidden_states).reshape(1, hidden_states.size(0), -1, self.head_dim).transpose(1, 2)

        q, k, v = [project(p) for p in (self.q, self.k, self.v)]
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos[None], sin[None])
        backend = self.config.attention_plan.kernel or eager_attn_forward
        if segment_lengths is None:
            segment_lengths = cu_seqlens.diff().tolist()
        if self.config.resolved_attn == "sdpa" and len(segment_lengths) > 1 and len(set(segment_lengths)) == 1:
            count, length = len(segment_lengths), segment_lengths[0]
            q, k, v = (
                tensor.squeeze(0).unflatten(1, (count, length)).transpose(0, 1)
                for tensor in (q, k, v)
            )
            context, _ = backend(self, q, k, v, None, scaling=self.head_dim**-0.5, **kwargs)
            return self.proj(context.reshape_as(hidden_states))

        chunks = []
        for query, key, value in zip(*(tensor.split(segment_lengths, dim=2) for tensor in (q, k, v))):
            context, _ = backend(self, query, key, value, None, scaling=self.head_dim**-0.5, **kwargs)
            chunks.append(context.reshape(query.size(2), -1))
        return self.proj(torch.cat(chunks))


class Kimi_K25VisionEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size)
        self.self_attn = Kimi_K25VisionAttn(config)
        self.mlp = Kimi_K25VisionMLP(config)

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        state = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), cu_seqlens, position_embeddings, **kwargs
        )
        return state + self.mlp(self.post_attn_layernorm(state))


class Kimi_K25ModelBase(NativeModelBase):
    config_class = Kimi_K25Config
    base_model_prefix = "model"
    attn_features = SDPA
    supports_gradient_checkpointing = True

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Kimi_K25VisionPositionEmbeddings):
            init.normal_(module.position_embeddings)
            init.copy_(module.time_position_embeddings, module.time_table(module.time_position_embeddings.device))
        if isinstance(module, Kimi_K25VisionRotaryEmbedding):
            init.copy_(module.inv_freq, module.frequencies(module.inv_freq.device))
            init.copy_(module.original_inv_freq, module.inv_freq)


class Kimi_K25VisionModel(Kimi_K25ModelBase):
    config_class = Kimi_K25VisionConfig
    _can_record_outputs = {"hidden_states": Kimi_K25VisionEncoderLayer, "attentions": Kimi_K25VisionAttn}

    def __init__(self, config):
        super().__init__(config)
        self.merge_kernel_size = config.merge_kernel_size
        self.patch_embed = Kimi_K25VisionPatchEmbed(config)
        self.rotary_emb = Kimi_K25VisionRotaryEmbedding(config)
        self.layers = nn.ModuleList(Kimi_K25VisionEncoderLayer(config) for _ in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size)
        self.gradient_checkpointing = False
        self.post_init()

    def temporal_merge(self, hidden_states, grid_thw, kernel_height, kernel_width, kwargs=None):
        merged = []
        for state, (t, h, w) in zip(hidden_states.split(grid_thw.prod(-1).tolist()), grid_thw.tolist()):
            mean = state.reshape(t, h, w, -1).mean(0)
            tiles = mean.reshape(h // kernel_height, kernel_height, w // kernel_width, kernel_width, -1).permute(
                0, 2, 1, 3, 4
            )
            merged.append(tiles.reshape(-1, kernel_height * kernel_width, hidden_states.size(-1)))
        return torch.cat(merged)

    @capture_outputs
    def forward(self, pixel_values, grid_thw, **kwargs):
        state = self.patch_embed(pixel_values, grid_thw)
        coords = []
        segment_lengths = []
        for t, h, w in grid_thw.tolist():
            segment_lengths.append(t * h * w)
            y, x = torch.meshgrid(
                torch.arange(h, device=state.device), torch.arange(w, device=state.device), indexing="ij"
            )
            coords.append(torch.stack((y, x), -1).reshape(-1, 2).repeat(t, 1))
        angles = self.rotary_emb(state, torch.cat(coords))
        bounds = F.pad(grid_thw.prod(-1).cumsum(0, dtype=torch.int32), (1, 0))
        for layer in self.layers:
            state = layer(
                state, cu_seqlens=bounds, position_embeddings=angles, segment_lengths=segment_lengths, **kwargs,
            )
        state = self.final_layernorm(state)
        return BaseModelOutputWithPooling(
            last_hidden_state=state, pooler_output=self.temporal_merge(state, grid_thw, *self.config.merge_kernel_size)
        )


class Kimi_K25MultimodalProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.vision_config.hidden_size
        self.pre_norm = nn.LayerNorm(width, eps=config.projection_layer_norm_eps)
        tile = math.prod(config.vision_config.merge_kernel_size)
        self.in_proj = nn.Linear(width * tile, config.projection_hidden_size * tile)
        self.act = nn.GELU()
        self.out_proj = nn.Linear(config.projection_hidden_size * tile, config.text_config.hidden_size)

    def forward(self, hidden_states):
        state = self.pre_norm(hidden_states).reshape(-1, 1, self.in_proj.in_features)
        return self.out_proj(self.act(self.in_proj(state)))


@dataclass
class Kimi_K25ModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    pass


@dataclass
class Kimi_K25CausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    pass


class Kimi_K25Model(Kimi_K25ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = Kimi_K25VisionModel(config.vision_config)
        self.language_model = NativeModel.build(config.text_config)
        self.mm_projector = Kimi_K25MultimodalProjection(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        output = self.vision_tower(pixel_values, grid_thw=image_grid_thw, **kwargs)
        features = self.mm_projector(output.pooler_output).reshape(-1, self.config.text_config.hidden_size)
        lengths = image_grid_thw[:, 1:].prod(-1) // math.prod(self.config.vision_config.merge_kernel_size)
        output.pooler_output = features.split(lengths.tolist())
        return output

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, video_features=None):
        masks = []
        for token, features in [
            (self.config.image_token_id, image_features),
            (self.config.video_token_id, video_features),
        ]:
            match = (
                input_ids.eq(token)
                if input_ids is not None
                else inputs_embeds.eq(self.get_input_embeddings().weight[token]).all(-1)
            )
            if features is not None and match.sum() * inputs_embeds.size(-1) != features.numel():
                kind = "Image" if token == self.config.image_token_id else "Video"
                raise ValueError(f"{kind} features and {kind.lower()} tokens do not match")
            masks.append(match.unsqueeze(-1))
        return tuple(masks)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply tokens or embeddings")
        if inputs_embeds is None:
            visual_tokens = input_ids.eq(self.config.image_token_id) | input_ids.eq(self.config.video_token_id)
            inputs_embeds = self.get_input_embeddings()(input_ids.masked_fill(visual_tokens, 0))
        outputs = dict(mm_encoder_outputs or {})
        for kind, pixels, grid, method in [
            ("image", pixel_values, image_grid_thw, self.get_image_features),
            ("video", pixel_values_videos, video_grid_thw, self.get_video_features),
        ]:
            if kind not in outputs and pixels is not None:
                outputs[kind] = method(pixels, grid, **kwargs)
            if kind in outputs:
                features = torch.cat(outputs[kind].pooler_output).to(inputs_embeds)
                mask = self.get_placeholder_mask(input_ids, inputs_embeds, **{kind + "_features": features})[
                    int(kind == "video")
                ]
                inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        text = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )
        return Kimi_K25ModelOutputWithPast(
            **text, image_outputs=outputs.get("image"), video_outputs=outputs.get("video")
        )


class Kimi_K25ForConditionalGeneration(Kimi_K25ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Kimi_K25Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        output = self.model(
            input_ids,
            attention_mask,
            position_ids,
            cache,
            inputs_embeds,
            use_cache,
            pixel_values,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
            mm_encoder_outputs,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs
            )
        )
        return Kimi_K25CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            router_logits=output.router_logits,
            image_outputs=output.image_outputs,
            video_outputs=output.video_outputs,
        )


__all__ = ["Kimi_K25ForConditionalGeneration", "Kimi_K25Model", "Kimi_K25ModelBase", "Kimi_K25VisionModel"]
