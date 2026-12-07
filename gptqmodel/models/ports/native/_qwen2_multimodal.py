# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2 vision-language decoder, multimodal positions and generation head."""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from .qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2DecoderLayer,
    Qwen2MLP,
    Qwen2PreTrainedModel,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)


class MultimodalRotaryEmbedding(Qwen2RotaryEmbedding):
    def forward(self, x, position_ids):
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        cos, sin = super().forward(x, position_ids)
        sections = self.config.rope_parameters["mrope_section"] * 2

        def select(tensor):
            return torch.cat([chunk[index % 3] for index, chunk in enumerate(tensor.split(sections, dim=-1))], dim=-1)

        return select(cos), select(sin)


class MultimodalAttention(Qwen2Attention):
    def forward(
        self, hidden_states, attention_mask=None, position_ids=None, cache=None, position_embeddings=None, **kwargs
    ):
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        q, k, v = [
            proj(hidden_states).reshape(shape).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj)
        ]
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        result, weights = attention(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(result.reshape(batch, length, -1)), weights


class MultimodalDecoderLayer(Qwen2DecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = MultimodalAttention(config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(self.hidden_size, config.rms_norm_eps)


class MultimodalTextModel(Qwen2PreTrainedModel):
    rotary_axes = 3
    norm_class = Qwen2RMSNorm
    output_class = BaseModelOutputWithPast
    layer_class = MultimodalDecoderLayer
    rotary_class = MultimodalRotaryEmbedding
    _can_record_outputs = {"hidden_states": MultimodalDecoderLayer, "attentions": MultimodalAttention}

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, layer) for layer in range(config.num_hidden_layers))
        self.norm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = self.rotary_class(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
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
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = 0 if cache is None else cache.get_seq_length()
            position_ids = torch.arange(x.size(1), device=x.device)[None, :] + offset
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(self.rotary_axes, -1, -1)
        text_positions = position_ids[0] if position_ids.size(0) == 4 else None
        rotary = self.rotary_emb(x, position_ids[-self.rotary_axes:])
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            args = (self.config, x, attention_mask, cache, text_positions)
            masks = {"full_attention": create_causal_mask(*args)}
            if "sliding_attention" in getattr(self.config, "layer_types", ()):
                masks["sliding_attention"] = create_sliding_window_causal_mask(*args)
        deepstack = kwargs.pop("deepstack_visual_embeds", None)
        visual_positions = kwargs.pop("visual_pos_masks", None)
        for index, layer in enumerate(self.layers):
            x = layer(
                x,
                attention_mask=masks[layer.self_attn.layer_type],
                position_ids=text_positions,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=rotary,
                **kwargs,
            )
            if deepstack is not None and index < len(deepstack):
                x = x.clone()
                x[visual_positions] = x[visual_positions] + deepstack[index].to(x)
        return self.output_class(last_hidden_state=self.norm(x), cache=cache)


class CompositeModel(Qwen2PreTrainedModel):
    output_class = MultimodalBaseModelOutputWithPast
    input_modalities = ("image", "video", "text")
    _can_record_outputs = None

    def __init__(self, config):
        super().__init__(config)
        self.visual = self.vision_class._from_config(config.vision_config)
        self.language_model = self.text_class._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.language_model.embed_tokens = value

    @staticmethod
    def get_vision_position_ids(
        start_position, grid_thw, temp_merge_size=1, spatial_merge_size=1, time_interval=1.0, device=None
    ):
        t, h, w = (int(value) for value in grid_thw)
        axes = torch.meshgrid(
            torch.arange(t // temp_merge_size, device=device),
            torch.arange(h // spatial_merge_size, device=device),
            torch.arange(w // spatial_merge_size, device=device),
            indexing="ij",
        )
        return torch.stack([(axes[0] * time_interval).long(), axes[1], axes[2]]).flatten(1) + start_position

    def get_rope_index(
        self,
        input_ids,
        mm_token_type_ids,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        positions = input_ids.new_zeros((3, *input_ids.shape))
        deltas = []
        grids = {
            1: iter([] if image_grid_thw is None else image_grid_thw),
            2: iter([] if video_grid_thw is None else video_grid_thw),
        }
        intervals = iter([] if second_per_grid_ts is None else second_per_grid_ts)
        for batch, types in enumerate(mm_token_type_ids):
            valid = torch.arange(types.numel(), device=types.device)
            if attention_mask is not None:
                valid = valid[attention_mask[batch].bool()]
            kinds = types[valid].tolist()
            cursor = base = 0
            while cursor < valid.numel():
                kind = kinds[cursor]
                if kind == 0:
                    end = cursor + 1
                    while end < valid.numel() and kinds[end] == 0:
                        end += 1
                    coords = torch.arange(base, base + end - cursor, device=types.device).expand(3, -1)
                else:
                    interval = 1
                    if kind == 2 and hasattr(self.config.vision_config, "tokens_per_second"):
                        interval = next(intervals, 1.0) * self.config.vision_config.tokens_per_second
                    coords = self.get_vision_position_ids(
                        base,
                        next(grids[kind]),
                        spatial_merge_size=self.visual.spatial_merge_size,
                        time_interval=interval,
                        device=types.device,
                    )
                    end = cursor + coords.size(1)
                positions[:, batch, valid[cursor:end]] = coords
                base = int(coords.max()) + 1
                cursor = end
            deltas.append(base - valid.numel())
        return positions, input_ids.new_tensor(deltas)[:, None]

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    def compute_3d_position_ids(
        self,
        input_ids=None,
        inputs_embeds=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        cache=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
    ):
        has_media = image_grid_thw is not None or video_grid_thw is not None
        if has_media and mm_token_type_ids is None and input_ids is not None:
            raise ValueError("Multimodal RoPE requires mm_token_type_ids when image or video grids are supplied.")
        if has_media and input_ids is not None and mm_token_type_ids is not None:
            positions, self.rope_deltas = self.get_rope_index(
                input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw, attention_mask, second_per_grid_ts
            )
            return positions
        if cache is not None and self.rope_deltas is not None and cache.get_seq_length():
            tokens = torch.arange(inputs_embeds.size(1), device=inputs_embeds.device)
            return (tokens + cache.get_seq_length() + self.rope_deltas).unsqueeze(0).expand(3, -1, -1)
        return None

    def _features(self, pixels, grid, **kwargs):
        output = self.visual(pixels, grid_thw=grid, return_dict=True, **kwargs)
        sizes = (grid.prod(dim=-1) // self.visual.spatial_merge_size**2).tolist()
        output.pooler_output = output.pooler_output.split(sizes)
        if getattr(output, "deepstack_features", None):
            output.deepstack_features = [features.split(sizes) for features in output.deepstack_features]
        return output

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        return self._features(pixel_values, image_grid_thw, **kwargs)

    @can_return_tuple
    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        return self._features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, video_features=None):
        def mask(token, features):
            match = (
                input_ids == token
                if input_ids is not None
                else (inputs_embeds == self.get_input_embeddings().weight[token]).all(-1)
            )
            if features is not None and match.sum() * inputs_embeds.size(-1) != features.numel():
                raise ValueError("The media features and placeholder counts differ")
            return match.unsqueeze(-1)

        return mask(self.config.image_token_id, image_features), mask(self.config.video_token_id, video_features)

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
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
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        media = dict(mm_encoder_outputs or {})
        if pixel_values is not None:
            media["image"] = self.get_image_features(pixel_values, image_grid_thw, return_dict=True, **kwargs)
        if pixel_values_videos is not None:
            media["video"] = self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True, **kwargs)
        deepstack = {}
        for name, output in media.items():
            features = torch.cat(output.pooler_output).to(x)
            masks = self.get_placeholder_mask(input_ids, x, **{f"{name}_features": features})
            mask = masks[int(name == "video")]
            x = x.masked_scatter(mask, features)
            if getattr(output, "deepstack_features", None):
                deepstack[name] = (mask.squeeze(-1), [torch.cat(parts) for parts in output.deepstack_features])
        if deepstack:
            active = torch.stack([mask for mask, _ in deepstack.values()]).any(0)
            levels = []
            for representations in zip(*(levels for _, levels in deepstack.values()), strict=True):
                combined = x.new_empty((int(active.sum()), x.size(-1)))
                for (mask, _), values in zip(deepstack.values(), representations):
                    combined[mask[active]] = values.to(x)
                levels.append(combined)
            kwargs.update(deepstack_visual_embeds=levels, visual_pos_masks=active)
        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids,
                x,
                image_grid_thw,
                video_grid_thw,
                attention_mask,
                cache,
                mm_token_type_ids,
                second_per_grid_ts,
            )
        output = self.language_model(
            inputs_embeds=x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return self.output_class(
            **output, image_outputs=media.get("image"), video_outputs=media.get("video")
        )


class ConditionalGeneration(Qwen2PreTrainedModel, GenerationMixin):
    expert_count_key = "num_experts"
    experts_per_token_key = "num_experts_per_tok"
    output_class = MultimodalCausalLMOutputWithPast
    input_modalities = ("image", "video", "text")
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _can_record_outputs = None

    @staticmethod
    def router_auxiliary_loss(router_logits, expert_count, top_k, attention_mask):
        from .qwen3_moe.modeling_qwen3_moe import load_balancing_loss_func

        return load_balancing_loss_func(router_logits, expert_count, top_k, attention_mask)

    def __init__(self, config):
        super().__init__(config)
        self.model = self.composite_class(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        text = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)
        types = model_kwargs.get("mm_token_type_ids")
        if types is None or not any(model_kwargs.get(key) is not None for key in ("image_grid_thw", "video_grid_thw")):
            return text
        pos, self.model.rope_deltas = self.model.get_rope_index(
            inputs_tensor,
            types,
            model_kwargs.get("image_grid_thw"),
            model_kwargs.get("video_grid_thw"),
            model_kwargs.get("attention_mask"),
            model_kwargs.get("second_per_grid_ts"),
        )
        return torch.cat([text[None], pos], dim=0)

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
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
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            second_per_grid_ts=second_per_grid_ts,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=logits.size(-1), **kwargs)
            if labels is not None
            else None
        )
        extra = {}
        if getattr(output, "router_logits", None) is not None:
            text_config = self.config.text_config
            auxiliary_loss = self.router_auxiliary_loss(
                output.router_logits,
                getattr(text_config, self.expert_count_key),
                getattr(text_config, self.experts_per_token_key),
                attention_mask,
            )
            if loss is not None:
                loss = loss + text_config.router_aux_loss_coef * auxiliary_loss.to(loss.device)
            extra.update(aux_loss=auxiliary_loss, router_logits=output.router_logits)
        return self.output_class(
            **extra,
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            image_outputs=output.image_outputs,
            video_outputs=output.video_outputs,
        )
