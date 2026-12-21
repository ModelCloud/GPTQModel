# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared decoder and multimodal composition for released Qwen4 models."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.qwen4_ops import Qwen4Indexer
from gptqmodel_torch.qwen4_ple import recover_embedding_ids

from ..native._qwen4_components import (
    Qwen4ExpPreTrainedModel,
    Qwen4ExpTextGatedDeltaNet,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextMLP,
    Qwen4ExpTextPLELayer,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRotaryEmbedding,
    Qwen4ExpTextSparseMoeBlock,
    Qwen4ExpTextTopKRouter,
    Qwen4ExpVisionModel,
    apply_rotary_pos_emb,
    eager_attention_forward,
    load_balancing_loss_func,
)
from ..native.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration, Qwen3_5Model
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    DynamicCache,
    DynamicCompressedLayer,
    GenerationMixin,
    GenerationMode,
    GradientCheckpointingLayer,
    LinearAttentionLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_recurrent_attention_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from .configuration_qwen4 import Qwen4Config, Qwen4TextConfig, Qwen4VisionConfig


class Qwen4Cache(DynamicCache):
    """Batch operations and rollback policy for Qwen4's mixed cache layers."""

    @property
    def is_croppable(self):
        # The recurrent mixer publishes only the final state of each forward.
        return super().is_croppable and not any(isinstance(layer, LinearAttentionLayer) for layer in self.layers)

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        # The framework reorders the live streams. Rollback also reads the
        # raw projected groups and valid-token counts recorded for each row.
        for layer in self.layers:
            if isinstance(layer, DynamicCompressedLayer):
                for records in layer.compression_history.values():
                    for index, (group_size, counts, groups) in enumerate(records):
                        rows = beam_idx.to(counts.device)
                        records[index] = (group_size, counts.index_select(0, rows), groups.index_select(0, rows))

    def _batch_indices(self):
        for layer in self.layers:
            if isinstance(layer, LinearAttentionLayer):
                states = (*layer.conv_states.values(), *layer.recurrent_states.values())
                sample = next((state for state in states if state is not None), None)
            else:
                sample = layer.keys
            if sample is not None:
                return torch.arange(sample.size(0), device=sample.device)
        return None

    def batch_repeat_interleave(self, repeats):
        indices = self._batch_indices()
        if indices is not None:
            self.reorder_cache(indices.repeat_interleave(repeats))

    def batch_select_indices(self, indices):
        rows = self._batch_indices()
        if rows is not None:
            self.reorder_cache(rows[indices.to(rows.device)])

    def crop(self, tokens_to_remove):
        if not self.is_croppable:
            if tokens_to_remove:
                raise ValueError("Qwen4 cache cannot roll back recurrent layers; reset and replay the retained prefix")
            return
        if tokens_to_remove < 0:
            for layer in self.layers:
                if isinstance(layer, DynamicCompressedLayer):
                    for name in layer.compression_tails:
                        history = layer.compression_history.get(name, ())
                        if -tokens_to_remove > sum(counts.size(1) - 1 for _, counts, _ in history):
                            raise ValueError("Qwen4 cache cannot roll back beyond the recorded compression history")
            if -tokens_to_remove == self.get_seq_length():
                # An empty cache must be able to prefill a new batch size.
                self.reset()
                return
        super().crop(tokens_to_remove)

    def activate_past_recording(self, **kwargs):
        if not self.is_croppable:
            raise ValueError("Qwen4 cache cannot roll back recurrent layers; reset and replay the retained prefix")
        super().activate_past_recording(**kwargs)


class Qwen4IndexedAttention(nn.Module):
    indexer_class = Qwen4Indexer

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config, self.layer_idx = config, layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.is_causal = True
        q_width = config.attention_heads * self.head_dim
        kv_width = config.key_value_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, 2 * q_width, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.out = nn.Linear(q_width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = self.indexer_class(config, layer_idx)

    def forward(self, hidden_states, position_embeddings, compression_mask, cache=None, packed_bounds=None, **kwargs):
        query, gate = self.q(hidden_states).unflatten(-1, (-1, 2 * self.head_dim)).chunk(2, dim=-1)
        key = self.k(hidden_states).unflatten(-1, (-1, self.head_dim))
        value = self.v(hidden_states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        query, key = apply_rotary_pos_emb(
            self.q_norm(query).transpose(1, 2), self.k_norm(key).transpose(1, 2), *position_embeddings,
        )
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        allowed = self.indexer(hidden_states, position_embeddings, compression_mask, cache, packed_bounds)
        backend = self.config._attn_implementation
        mask = allowed if backend == "sdpa" else torch.zeros_like(allowed, dtype=query.dtype).masked_fill(
            ~allowed, torch.finfo(query.dtype).min,
        )
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(backend, eager_attention_forward)
        result, weights = attention(
            self, query, key, value, mask, scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out((result * gate.sigmoid()).flatten(-2)), weights


class Qwen4DecoderLayer(GradientCheckpointingLayer):
    attention_class = Qwen4IndexedAttention

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.attn_hyper_connection = Qwen4ExpTextGatedResidual(config)
        self.mlp_hyper_connection = Qwen4ExpTextGatedResidual(config)
        if self.layer_type == "indexed_attention":
            self.self_attn = self.attention_class(config, layer_idx)
        else:
            self.linear_attn = Qwen4ExpTextGatedDeltaNet(config, layer_idx)
        if config.experts > 0:
            self.mlp = Qwen4ExpTextSparseMoeBlock(config)
        else:
            self.mlp = Qwen4ExpTextMLP(config, intermediate_size=config.intermediate_size)
        ple_layers = config.ple.layer_ids
        self.ple = (
            Qwen4ExpTextPLELayer(config, layer_idx, ple_layers.index(layer_idx + 1))
            if layer_idx + 1 in ple_layers else None
        )

    @staticmethod
    def inject(update, streams, gains):
        return streams + (gains.unsqueeze(-1) * update.unsqueeze(-2)).flatten(-2)

    def forward(
        self, hidden_states, position_embeddings=None, compression_mask=None, conv_mask=None,
        cache=None, ple_input_ids=None, packed_bounds=None, attention_mask=None, **kwargs,
    ):
        segments = []
        if packed_bounds is not None and len(packed_bounds) > 2:
            for start, end in zip(packed_bounds, packed_bounds[1:]):
                part = slice(start, end)
                segments.append((part, None if conv_mask is None else conv_mask[:, part]))
        if self.ple is not None:
            if segments:
                ple_update = torch.cat([
                    self.ple(hidden_states[:, part], ple_input_ids[:, part], conv_mask=mask, **kwargs)
                    for part, mask in segments
                ], dim=1)
            else:
                ple_update = self.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)
            hidden_states = hidden_states + ple_update
        activations, streams, gains = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            if segments:
                update = torch.cat([
                    self.linear_attn(activations[:, part], attention_mask=mask, **kwargs)
                    for part, mask in segments
                ], dim=1)
            else:
                update = self.linear_attn(activations, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            update, _ = self.self_attn(
                activations, position_embeddings, compression_mask, cache=cache, packed_bounds=packed_bounds, **kwargs,
            )
        activations, streams, gains = self.mlp_hyper_connection(self.inject(update, streams, gains))
        return self.inject(self.mlp(activations), streams, gains)


class Qwen4TextModel(Qwen4ExpPreTrainedModel):
    config_class = Qwen4TextConfig
    layer_class = Qwen4DecoderLayer
    _no_split_modules = ["Qwen4DecoderLayer"]
    _can_compile_fullgraph = False

    @classmethod
    def _can_set_experts_implementation(cls):
        # Dense Qwen4 has no experts interface; Qwen4-MoE subclasses opt back in.
        return False

    _can_record_outputs = {
        "attentions": Qwen4IndexedAttention,
        "hidden_states": Qwen4DecoderLayer,
        "router_logits": OutputRecorder(Qwen4ExpTextTopKRouter, index=0),
    }

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, i) for i in range(config.layers_hidden))
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config)
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        self.gradient_checkpointing = False
        self.post_init()

    def embedding_ids(self, embeddings):
        return recover_embedding_ids(self.token_embedding, embeddings)

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        use_cache=None, ple_input_ids=None, cu_seq_lens_q=None, **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        embeddings = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = Qwen4Cache(config=self.config)
        batch, length = embeddings.shape[:2]
        seen = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(seen, seen + length, device=embeddings.device).expand(3, batch, length)
        elif position_ids.ndim == 2 or position_ids.shape[0] == 1:
            position_ids = position_ids.reshape(1, batch, length).expand(3, -1, -1)
        elif position_ids.shape[0] == 4:
            position_ids = position_ids[-3:]
        phases = self.rotary_emb(embeddings, position_ids)
        full_length = seen + length
        valid = (
            torch.ones((batch, full_length), device=embeddings.device, dtype=torch.bool)
            if attention_mask is None else attention_mask[:, -full_length:].to(device=embeddings.device, dtype=torch.bool)
        )
        conv_mask = create_recurrent_attention_mask(self.config, embeddings, attention_mask, cache)
        if self.config.ple.layer_ids:
            if ple_input_ids is None:
                ple_input_ids = input_ids if input_ids is not None else self.embedding_ids(embeddings)
            if conv_mask is not None:
                eos = self.config.eos_token_id
                ple_input_ids = ple_input_ids.masked_fill(~conv_mask.bool(), eos[0] if isinstance(eos, list) else (eos or 0))
        packed_bounds = cu_seq_lens_q.tolist() if cu_seq_lens_q is not None and cache is None else None
        hidden = embeddings.repeat(1, 1, self.config.hc_count)
        for block in self.layers:
            hidden = block(
                hidden, position_embeddings=phases, compression_mask=valid, conv_mask=conv_mask,
                cache=cache, ple_input_ids=ple_input_ids, packed_bounds=packed_bounds, **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.hyper_connection_mixer(hidden), cache=cache)


class Qwen4VisionModel(Qwen4ExpVisionModel):
    config_class = Qwen4VisionConfig

    @classmethod
    def _can_set_experts_implementation(cls):
        return False


@dataclass
class Qwen4MultimodalOutput(MoeModelOutputWithPast):
    image_outputs: object = None
    video_outputs: object = None


class Qwen4Model(Qwen3_5Model):
    config_class = Qwen4Config
    multimodal_output_class = Qwen4MultimodalOutput
    text_model_class = Qwen4TextModel
    vision_model_class = Qwen4VisionModel
    _no_split_modules = ["Qwen4DecoderLayer", "Qwen4ExpVisionBlock"]

    def __init__(self, config):
        Qwen4ExpPreTrainedModel.__init__(self, config)
        self.visual = self.vision_model_class._from_config(config.vision_config)
        self.language_model = self.text_model_class._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()

    def forward(
        self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, cache=None,
        pixel_values=None, pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None,
        mm_token_type_ids=None, mm_encoder_outputs=None, ple_input_ids=None, **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        embeddings = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        if ple_input_ids is None and self.config.text_config.ple.layer_ids:
            ple_input_ids = input_ids if input_ids is not None else self.language_model.embedding_ids(embeddings)
        media = dict(mm_encoder_outputs or {})
        for modality, pixels, grid, extract in (
            ("image", pixel_values, image_grid_thw, self.get_image_features),
            ("video", pixel_values_videos, video_grid_thw, self.get_video_features),
        ):
            if pixels is not None:
                if modality in media:
                    raise ValueError(f"Supply either raw or encoded {modality} input")
                media[modality] = extract(pixels, grid, return_dict=True, **kwargs)
            if modality in media:
                features = torch.cat(media[modality].pooler_output).to(embeddings)
                masks = self.get_placeholder_mask(input_ids, embeddings, **{f"{modality}_features": features})
                embeddings = embeddings.masked_scatter(masks[modality == "video"], features)
        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids, inputs_embeds=embeddings, attention_mask=attention_mask, cache=cache,
                image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, mm_token_type_ids=mm_token_type_ids,
            )
        decoder = self.language_model(
            inputs_embeds=embeddings, position_ids=position_ids, attention_mask=attention_mask,
            cache=cache, ple_input_ids=ple_input_ids, **kwargs,
        )
        return self.multimodal_output_class(**decoder, image_outputs=media.get("image"), video_outputs=media.get("video"))


@dataclass
class Qwen4GenerationOutput(MoeCausalLMOutputWithPast):
    image_outputs: object = None
    video_outputs: object = None


class Qwen4Head(Qwen4ExpPreTrainedModel):
    generation_output_class = Qwen4GenerationOutput
    _can_compile_fullgraph = False
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    _no_split_modules = ["Qwen4DecoderLayer", "Qwen4ExpVisionBlock"]
    accepts_loss_kwargs = False

    def __init__(self, config):
        Qwen4ExpPreTrainedModel.__init__(self, config)
        self.model = self.model_class._from_config(config)
        text = config.get_text_config()
        self.lm_head = nn.Linear(text.hidden_size, text.vocab, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, labels=None, logits_to_keep=0,
        output_router_logits=None, **kwargs,
    ):
        text = self.config.get_text_config()
        if output_router_logits is None:
            output_router_logits = getattr(text, "output_router_logits", False)
        result = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            output_router_logits=output_router_logits, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits, labels, text.vocab)
        aux_loss = None
        if output_router_logits and result.router_logits:
            aux_loss = load_balancing_loss_func(result.router_logits, text.experts, text.experts_per_token, attention_mask)
            if loss is not None:
                loss = loss + text.router_aux_loss_coef * aux_loss.to(loss.device)
        return self.generation_output_class(
            loss=loss, aux_loss=aux_loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
            attentions=result.attentions, router_logits=result.router_logits,
            image_outputs=getattr(result, "image_outputs", None), video_outputs=getattr(result, "video_outputs", None),
        )

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length):
        if generation_config.use_cache and generation_config.cache_implementation not in (None, "dynamic"):
            raise ValueError("Qwen4 requires the dynamic cache")
        text_config = self.config.get_text_config(decoder=True)
        assisted = generation_mode == GenerationMode.ASSISTED_GENERATION or generation_config.is_assistant
        if assisted and "linear_attention" in text_config.layer_types:
            raise ValueError("Qwen4 does not support assisted generation with recurrent layers")
        if generation_config.use_cache and model_kwargs.get("cache") is None:
            cache = Qwen4Cache(config=text_config)
            if generation_config.is_assistant:
                cache.activate_past_recording(recurrent_states_to_keep=generation_config.num_assistant_tokens)
            model_kwargs["cache"] = cache
            return
        super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length,
        )


class Qwen4ForCausalLM(Qwen4Head, GenerationMixin):
    config_class = Qwen4TextConfig
    model_class = Qwen4TextModel

    @classmethod
    def _can_set_experts_implementation(cls):
        return False


class Qwen4ForConditionalGeneration(Qwen4Head, Qwen3_5ForConditionalGeneration):
    config_class = Qwen4Config
    model_class = Qwen4Model
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, labels=None, logits_to_keep=0,
        output_router_logits=None, pixel_values=None, pixel_values_videos=None, image_grid_thw=None,
        video_grid_thw=None, mm_token_type_ids=None, mm_encoder_outputs=None, **kwargs,
    ):
        # Generation validates kwargs against this signature; the multimodal
        # names must stay visible here without advertising them on the text-only
        # head (``_supports_mm_encoder_outputs`` keys off ``mm_encoder_outputs``).
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            labels=labels, logits_to_keep=logits_to_keep, output_router_logits=output_router_logits,
            pixel_values=pixel_values, pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids, mm_encoder_outputs=mm_encoder_outputs, **kwargs,
        )
