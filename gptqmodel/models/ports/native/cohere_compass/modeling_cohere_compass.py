# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compass multimodal decoder with spatially merged and deepstack image features."""

from dataclasses import dataclass
from itertools import groupby
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from transformers import initialization as init
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    SequenceClassifierOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_position_ids,
    get_vision_interpolation_indices_and_weights,
)

from ..cohere.modeling_cohere import (
    CohereAttention,
    CohereLayerNorm,
    CohereMLP,
    CohereModel,
    CohereForCausalLM,
    CoherePreTrainedModel,
    eager_attention_forward,
    repeat_kv,
)
from ..cohere2.modeling_cohere2 import Cohere2DecoderLayer
from .configuration_cohere_compass import CohereCompassConfig, CohereCompassTextConfig, CohereCompassVisionConfig


class CohereCompassMLP(CohereMLP):
    pass


class CohereCompassLayerNorm(CohereLayerNorm):
    pass


def rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class CohereCompassRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        self.rope_type = {}
        self.mrope_section = {}
        self.layer_types = list(dict.fromkeys(config.layer_types))
        for kind in self.layer_types:
            params = config.rope_parameters.get(kind)
            if params is None:
                continue
            mode = params["rope_type"]
            self.rope_type[kind] = mode
            self.mrope_section[kind] = params.get("mrope_section")
            freq, scale = self.frequencies(kind)
            setattr(self, kind + "_attention_scaling", scale)
            self.register_buffer(kind + "_inv_freq", freq, persistent=False)
            self.register_buffer(kind + "_original_inv_freq", freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(config, layer_type=None, **kwargs):
        width = config.head_dim
        power = torch.arange(0, width, 2, dtype=torch.float32, device=kwargs.get("device")) / width
        return (config.rope_parameters[layer_type]["rope_theta"] ** power).reciprocal(), 1.0

    def frequencies(self, kind):
        return ROPE_INIT_FUNCTIONS.get(self.rope_type[kind], self.compute_default_rope_parameters)(
            self.config, layer_type=kind
        )

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, layer_type):
        freq = getattr(self, layer_type + "_inv_freq").float()
        phase = position_ids.float().unsqueeze(-1) * freq
        sections = self.mrope_section[layer_type]
        if sections:
            angle = phase[0].clone()
            for axis in (1, 2):
                cols = slice(axis, sections[axis] * 3, 3)
                angle[..., cols] = phase[axis, ..., cols]
        else:
            angle = phase[0]
        angle = torch.cat([angle, angle], -1)
        scale = getattr(self, layer_type + "_attention_scaling")
        return (angle.cos() * scale).to(x.dtype), (angle.sin() * scale).to(x.dtype)


class CohereCompassAttention(CohereAttention):
    apply_rotary = staticmethod(apply_rotary_pos_emb)

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        return super().forward(
            hidden_states, position_embeddings, attention_mask, cache, sliding_window=self.sliding_window, **kwargs
        )


class CohereCompassDecoderLayer(Cohere2DecoderLayer):
    def __init__(self, config, layer_idx):
        GradientCheckpointingLayer.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = CohereCompassAttention(config, layer_idx)
        self.mlp = CohereCompassMLP(config)
        self.input_layernorm = CohereCompassLayerNorm(config.hidden_size, config.layer_norm_eps)


class CohereCompassPreTrainedModel(CoherePreTrainedModel):
    config_class = CohereCompassConfig
    input_modalities = ("image", "video", "text")
    _no_split_modules = ["CohereCompassDecoderLayer", "CohereCompassVisionBlock"]
    _can_record_outputs = {"hidden_states": CohereCompassDecoderLayer, "attentions": CohereCompassAttention}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, CohereCompassRotaryEmbedding):
            for kind in module.rope_type:
                freq, _ = module.frequencies(kind)
                init.copy_(getattr(module, kind + "_inv_freq"), freq)
                init.copy_(getattr(module, kind + "_original_inv_freq"), freq)


class CohereCompassTextModel(CohereModel, CohereCompassPreTrainedModel):
    config_class = CohereCompassTextConfig
    input_modalities = ("text",)
    decoder_class = CohereCompassDecoderLayer
    rotary_class = CohereCompassRotaryEmbedding
    norm_class = CohereCompassLayerNorm

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", version="5.28", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one text representation.")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + start)[None, :].expand(x.size(0), -1)
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        text_positions = None
        if position_ids.size(0) == 4:
            text_positions, position_ids = position_ids[0], position_ids[1:]
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {
                k: builders[k](self.config, x, attention_mask, cache, text_positions)
                for k in set(self.config.layer_types)
            }
        rotary = {kind: self.rotary_emb(x, position_ids, kind) for kind in self.rotary_emb.rope_type}
        for i, (kind, layer) in enumerate(zip(self.config.layer_types, self.layers)):
            x = layer(
                x,
                position_embeddings=rotary.get(kind),
                attention_mask=masks[kind],
                cache=cache,
                use_cache=use_cache,
                position_ids=text_positions,
                **kwargs,
            )
            if deepstack_visual_embeds is not None and i < len(deepstack_visual_embeds):
                x = x.clone()
                x[visual_pos_masks] = x[visual_pos_masks] + deepstack_visual_embeds[i].to(x)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class CohereCompassForCausalLM(CohereForCausalLM, CohereCompassPreTrainedModel):
    config_class = CohereCompassTextConfig
    decoder_model_class = CohereCompassTextModel

    def __init__(self, config):
        super().__init__(config)
        self.logit_scale = 1 if config.logit_scale is None else config.logit_scale


@dataclass
class BaseModelOutputWithDeepstackFeatures(BaseModelOutputWithPooling):
    deepstack_features: list[torch.Tensor] | None = None


class CohereCompassVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class CohereCompassVisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.in_channels = config.in_channels
        size = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, size, stride=size)

    def forward(self, hidden_states):
        patches = hidden_states.reshape(-1, self.in_channels, *self.proj.kernel_size)
        return self.proj(patches.to(self.proj.weight.dtype)).flatten(1)


class CohereCompassVisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rope_type = "axial"
        freq, self.attention_scaling = self.compute_axial_rope_parameters(config)
        self.register_buffer("inv_freq", freq, persistent=False)
        self.register_buffer("original_inv_freq", freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(config, **kwargs):
        width = config.hidden_size // config.num_heads // 2
        return (
            config.rope_parameters["rope_theta"] ** (torch.arange(0, width, 2, dtype=torch.float32) / width)
        ).reciprocal(), 1.0

    def forward(self, x, position_ids):
        phase = (position_ids.float().unsqueeze(-1) * self.inv_freq.float()).flatten(-2)
        phase = torch.cat((phase, phase), -1)
        return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


class CohereCompassVisionPatchMerger(nn.Module):
    def __init__(self, config, use_postshuffle_norm=False):
        super().__init__()
        self.hidden_size = config.hidden_size * config.spatial_merge_size**2
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x):
        if self.use_postshuffle_norm:
            x = x.reshape(-1, self.hidden_size)
        x = self.norm(x).reshape(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


def apply_rotary_pos_emb_vision(q, k, cos, sin):
    qr, kr = apply_rotary_pos_emb(q.float(), k.float(), cos.float(), sin.float())
    return qr.to(q.dtype), kr.to(k.dtype)


class CohereCompassVisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.num_key_value_groups = 1
        self.is_causal = False
        self.attention_dropout = 0.0
        self.qkv = nn.Linear(self.dim, 3 * self.dim)
        self.proj = nn.Linear(self.dim, self.dim)

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
        q, k, v = self.qkv(hidden_states).reshape(-1, 3, self.num_heads, self.head_dim).unbind(1)
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        q, k, v = [t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)]
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        if self.config._attn_implementation.startswith("flash_attention"):
            result, _ = attend(
                self,
                q,
                k,
                v,
                None,
                scaling=self.scaling,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            lengths = cu_seqlens.diff().tolist()
            chunks = zip(q.split(lengths, 2), k.split(lengths, 2), v.split(lengths, 2))
            result = torch.cat(
                [
                    attend(self, qi, ki, vi, None, scaling=self.scaling, is_causal=False, **kwargs)[0]
                    for qi, ki, vi in chunks
                ],
                1,
            )
        return self.proj(result.reshape(-1, self.dim))


class CohereCompassVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation="sdpa"):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = CohereCompassVisionAttention(config)
        self.mlp = CohereCompassVisionMLP(config)

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        x = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings, **kwargs)
        return x + self.mlp(self.norm2(x))


class CohereCompassVisionModel(CohereCompassPreTrainedModel):
    config_class = CohereCompassVisionConfig
    input_modalities = ("image",)
    _can_record_outputs = {"hidden_states": CohereCompassVisionBlock, "attentions": CohereCompassVisionAttention}

    def __init__(self, config, *inputs, **kwargs):
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.patch_size = config.patch_size
        self.num_grid_per_side = isqrt(config.num_position_embeddings)
        self.interpolation_mode = "bilinear"
        self.interpolation_align_corners = True
        self.patch_embed = CohereCompassVisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.rotary_emb = CohereCompassVisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList(CohereCompassVisionBlock(config) for _ in range(config.depth))
        self.merger = CohereCompassVisionPatchMerger(config)
        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = nn.ModuleList(
            CohereCompassVisionPatchMerger(config, True) for _ in self.deepstack_visual_indexes
        )
        self.gradient_checkpointing = False
        self.post_init()

    @capture_outputs
    def forward(self, hidden_states, grid_thw, **kwargs):
        x = self.patch_embed(hidden_states)
        inds, weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            self.num_grid_per_side,
            self.interpolation_mode,
            self.interpolation_align_corners,
            self.spatial_merge_size,
            kwargs=kwargs,
        )
        x = x + (self.pos_embed(inds) * weights.unsqueeze(-1).to(x.dtype)).sum(1)
        coords = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        rotary = self.rotary_emb(x, coords)
        boundaries, maximum = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        features = []
        for i, block in enumerate(self.blocks):
            x = block(x, cu_seqlens=boundaries, position_embeddings=rotary, max_seqlen=maximum, **kwargs)
            if i in self.deepstack_visual_indexes:
                features.append(self.deepstack_merger_list[self.deepstack_visual_indexes.index(i)](x))
        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=x, pooler_output=self.merger(x), deepstack_features=features
        )


class CohereCompassModel(CohereCompassPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.visual = CohereCompassVisionModel(config.vision_config)
        self.language_model = CohereCompassTextModel(config.text_config)
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def get_vision_position_ids(
        self, start_position, grid_thw, temp_merge_size=1, spatial_merge_size=1, time_interval=1.0, device=None
    ):
        t, h, w = map(int, grid_thw)
        axes = [
            torch.arange(n, device=device)
            for n in (t // temp_merge_size, h // spatial_merge_size, w // spatial_merge_size)
        ]
        axes[0] = (axes[0] * time_interval).long()
        return torch.stack(torch.meshgrid(*axes, indexing="ij")).reshape(3, -1) + start_position

    def get_rope_index(
        self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None, **kwargs
    ):
        positions = torch.zeros_like(input_ids).unsqueeze(0).repeat(3, 1, 1)
        deltas = []
        grids = {
            1: iter(image_grid_thw) if image_grid_thw is not None else iter(()),
            2: iter(video_grid_thw) if video_grid_thw is not None else iter(()),
        }
        for i, types in enumerate(mm_token_type_ids):
            active = (
                attention_mask[i].bool() if attention_mask is not None else torch.ones_like(types, dtype=torch.bool)
            )
            start = 0
            parts = []
            for kind, run in groupby(types[active].tolist()):
                count = len(list(run))
                if kind:
                    chunk = self.get_vision_position_ids(
                        start,
                        next(grids[kind]),
                        spatial_merge_size=self.visual.spatial_merge_size,
                        device=types.device,
                    )
                else:
                    chunk = torch.arange(start, start + count, device=types.device).expand(3, -1)
                parts.append(chunk)
                start = int(chunk.max()) + 1
            positions[:, i, active] = torch.cat(parts, -1)
            deltas.append(start - int(active.sum()))
        return positions, input_ids.new_tensor(deltas).unsqueeze(1)

    def compute_3d_position_ids(
        self,
        input_ids,
        inputs_embeds,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        cache=None,
        mm_token_type_ids=None,
    ):
        length = cache.get_seq_length() if cache is not None else 0
        if mm_token_type_ids is not None and not length:
            positions, self.rope_deltas = self.get_rope_index(
                input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw, attention_mask
            )
            return positions
        if length and self.rope_deltas is not None:
            positions = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + length + self.rope_deltas
            return positions.unsqueeze(0).expand(3, -1, -1)
        return None

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        features = self.visual(pixel_values, image_grid_thw, return_dict=True, **kwargs)
        counts = image_grid_thw.prod(-1) // self.visual.spatial_merge_unit
        features.pooler_output = features.pooler_output.split(counts.tolist())
        features.deepstack_features = [layer.split(counts.tolist()) for layer in features.deepstack_features]
        return features

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, video_features=None):
        masks = []
        for token, features in (
            (self.config.image_token_id, image_features),
            (self.config.video_token_id, video_features),
        ):
            if input_ids is None:
                token_embedding = self.get_input_embeddings().weight[token]
                mask = (inputs_embeds == token_embedding).all(-1)
            else:
                mask = input_ids == token
            if features is not None and mask.sum() != features.size(0):
                raise ValueError("Visual token and feature counts differ")
            masks.append(mask.unsqueeze(-1))
        return tuple(masks)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", version="5.28", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        encoders = {
            key.removesuffix("_outputs") + "_outputs": value for key, value in (mm_encoder_outputs or {}).items()
        }
        if pixel_values is not None and "image_outputs" not in encoders:
            encoders["image_outputs"] = self.get_image_features(pixel_values, image_grid_thw, **kwargs)
        if pixel_values_videos is not None and "video_outputs" not in encoders:
            encoders["video_outputs"] = self.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)
        masks = self.get_placeholder_mask(input_ids, x)
        active = None
        stacks = []
        for mask, name in zip(masks, ("image_outputs", "video_outputs")):
            if name in encoders:
                features = encoders[name]
                x = x.masked_scatter(mask, torch.cat(features.pooler_output).to(x))
                bitmap = mask.squeeze(-1)
                active = bitmap if active is None else active | bitmap
                stacks.append((bitmap, [torch.cat(layer) for layer in features.deepstack_features]))
        deep = None
        if stacks:
            deep = list(stacks[0][1])
            if len(stacks) > 1:
                for layer in range(len(deep)):
                    merged = x.new_empty((int(active.sum()), x.size(-1)))
                    for bitmap, features in stacks:
                        merged[bitmap[active]] = features[layer].to(x)
                    deep[layer] = merged
        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids, x, image_grid_thw, video_grid_thw, attention_mask, cache, mm_token_type_ids
            )
        out = self.language_model(
            inputs_embeds=x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            visual_pos_masks=active,
            deepstack_visual_embeds=deep,
            return_dict=True,
            **kwargs,
        )
        return MultimodalBaseModelOutputWithPast(**out, **encoders)


class CohereCompassForConditionalGeneration(CohereCompassPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = CohereCompassModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        text = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)
        types = model_kwargs.get("mm_token_type_ids")
        if types is None:
            spatial = text.unsqueeze(0).expand(3, -1, -1)
        else:
            spatial, self.model.rope_deltas = self.model.get_rope_index(
                inputs_tensor,
                types,
                model_kwargs.get("image_grid_thw"),
                model_kwargs.get("video_grid_thw"),
                model_kwargs.get("attention_mask"),
            )
        return torch.cat((text.expand_as(spatial[0]).unsqueeze(0), spatial))

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", version="5.28", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, indices])
        scale = self.config.text_config.logit_scale
        if scale is not None:
            logits = logits * scale
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=logits.size(-1), **kwargs)
            if labels is not None
            else None
        )
        return MultimodalCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=out.cache,
            attentions=out.attentions,
            hidden_states=out.hidden_states,
            image_outputs=out.image_outputs,
            video_outputs=out.video_outputs,
        )


class CohereCompassTextForSequenceClassification(CohereCompassPreTrainedModel):
    config_class = CohereCompassTextConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = CohereCompassTextModel(config)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)
        self.post_init()

    @can_return_tuple
    @deprecate_kwarg("past_key_values", version="5.28", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        scores = self.score(out.last_hidden_state)
        if attention_mask is None:
            attention_mask = (
                input_ids.ne(self.config.pad_token_id) if input_ids is not None else torch.ones_like(scores[..., 0])
            )
        if self.config.pooling == "mean":
            logits = (scores * attention_mask[..., None]).sum(1) / attention_mask.sum(-1, keepdim=True).clamp(min=1)
        elif self.config.pooling == "bos":
            logits = scores[:, 0]
        elif self.config.pooling in (None, "eos"):
            last = (attention_mask * torch.arange(scores.size(1), device=scores.device)).argmax(-1)
            logits = scores[torch.arange(scores.size(0), device=scores.device), last]
        else:
            raise ValueError(f"Unsupported pooling {self.config.pooling!r}; expected bos, eos or mean")
        loss = (
            self.loss_function(labels=labels, pooled_logits=logits, config=self.config) if labels is not None else None
        )
        return SequenceClassifierOutputWithPast(
            logits=logits, loss=loss, cache=out.cache, attentions=out.attentions, hidden_states=out.hidden_states
        )


__all__ = [
    "CohereCompassPreTrainedModel",
    "CohereCompassTextModel",
    "CohereCompassForCausalLM",
    "CohereCompassVisionModel",
    "CohereCompassModel",
    "CohereCompassForConditionalGeneration",
    "CohereCompassTextForSequenceClassification",
]
