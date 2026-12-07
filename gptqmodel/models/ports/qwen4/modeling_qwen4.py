# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared decoder and multimodal composition for released Qwen4 models."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_recurrent_attention_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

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
from .configuration_qwen4 import Qwen4Config, Qwen4TextConfig, Qwen4VisionConfig


class Qwen4Indexer(nn.Module):
    """Score complete groups of valid tokens and admit each query's partial group."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.indexer_head_dim
        self.group_size = config.indexer_compress_ratio
        self.group_budget = config.indexer_budget // self.group_size
        self.index_qk_proj = nn.Linear(config.hidden_size, (config.indexer_n_heads + 1) * self.head_dim, bias=False)
        self.q_layernorm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _row_mask(self, queries, history, valid, packed_bounds, centers=None):
        query_length = queries.shape[0]
        mask = torch.zeros((query_length, valid.numel()), dtype=torch.bool, device=valid.device)
        if packed_bounds is not None:
            for start, end in zip(packed_bounds, packed_bounds[1:]):
                mask[start:end, start:end] = self._row_mask(
                    queries[start:end], history[start:end], valid[start:end], None,
                )
            return mask
        physical_positions = valid.nonzero(as_tuple=True)[0]
        query_has_token = valid[-query_length:]
        query_ranks = valid.long().cumsum(0)[-query_length:]
        completed = query_ranks // self.group_size
        group_count = physical_positions.numel() // self.group_size
        offsets = torch.arange(self.group_size, device=valid.device)
        if group_count and self.group_budget:
            # Pool before normalization and apply the rotary phase of each group's first token.
            members = physical_positions[:group_count * self.group_size].view(group_count, self.group_size)
            if centers is None:
                keys = history[members, :self.head_dim].float().mean(dim=1).to(history.dtype)
                phase = history[members[:, 0], self.head_dim:]
                cos, sin = phase.chunk(2, dim=-1)
                centers = apply_rotary_pos_emb(self.k_layernorm(keys).unsqueeze(1), cos=cos, sin=sin).squeeze(1)
            else:
                centers = centers[:group_count]
            scores = (queries.float() @ centers.float().T).relu().sum(dim=1) / math.sqrt(self.head_dim)
            # The reference ranks a uniform number of candidate slots. Retain
            # those masked slots so tied scores use the same top-k ordering.
            capacity = (valid.numel() + self.group_size - 1) // self.group_size
            scores = nn.functional.pad(scores, (0, capacity - group_count), value=-torch.inf)
            group_ids = torch.arange(capacity, device=valid.device)
            scores = scores.masked_fill(group_ids >= completed[:, None], -torch.inf)
            chosen = scores.topk(min(capacity, self.group_budget), dim=-1).indices
            selected_positions = members[chosen.clamp_max(group_count - 1)].flatten(1)
            present = (chosen < completed[:, None]).repeat_interleave(self.group_size, dim=1)
            rows, columns = (present & query_has_token[:, None]).nonzero(as_tuple=True)
            mask[rows, selected_positions[rows, columns]] = True
        tail_ranks = completed[:, None] * self.group_size + offsets[:-1]
        rows, columns = ((tail_ranks < query_ranks[:, None]) & query_has_token[:, None]).nonzero(as_tuple=True)
        mask[rows, physical_positions[tail_ranks[rows, columns]]] = True
        return mask

    def forward(self, hidden_states, phases, compression_mask, cache=None, packed_bounds=None):
        projected = self.index_qk_proj(hidden_states).unflatten(-1, (-1, self.head_dim))
        query, key = projected[..., :-1, :], projected[..., -1, :]
        cos, sin = (phase.expand(hidden_states.shape[0], -1, -1) for phase in phases)
        queries = apply_rotary_pos_emb(self.q_layernorm(query), cos=cos, sin=sin, unsqueeze_dim=2)
        history = torch.cat((key, cos, sin), dim=-1)
        if cache is not None:
            length = history.size(1)
            size = self.group_size
            counts = nn.functional.pad(compression_mask.long().cumsum(1), (1, 0))
            tail = cache.get_compression_tail(self.layer_idx)
            capacity = (length + size - 1) // size
            groups = history.new_zeros(history.size(0), capacity, size, history.size(-1))
            next_tail = history.new_zeros(history.size(0), size, history.size(-1))
            for row in range(history.size(0)):
                tokens = history[row, compression_mask[row, -length:]]
                if tail is not None:
                    prefix = counts[row, -length-1].item() % size
                    tokens = torch.cat((tail[row, :prefix], tokens))
                complete, leftover = divmod(tokens.size(0), size)
                if complete:
                    groups[row, :complete] = tokens[:complete*size].reshape(complete, size, -1)
                if leftover:
                    next_tail[row, :leftover] = tokens[-leftover:]
                    if complete < capacity:
                        groups[row, complete] = next_tail[row]
            means = groups[..., :self.head_dim].float().mean(2).to(history.dtype)
            pooled_cos, pooled_sin = groups[:, :, 0, self.head_dim:].chunk(2, -1)
            centers = apply_rotary_pos_emb(self.k_layernorm(means)[:, None], cos=pooled_cos, sin=pooled_sin).squeeze(1)
            centers = cache.update_compressed_states(centers, self.layer_idx, counts, length, group_size=size,
                                                     tail=next_tail, groups=groups)
            return torch.stack([self._row_mask(q, None, valid, None, k)
                                for q, k, valid in zip(queries, centers, compression_mask)])[:, None]
        return torch.stack([
            self._row_mask(query_row, key_row, valid, packed_bounds)
            for query_row, key_row, valid in zip(queries, history, compression_mask)
        ])[:, None]


class Qwen4IndexedAttention(nn.Module):
    indexer_class = Qwen4Indexer

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config, self.layer_idx = config, layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.is_causal = True
        q_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, 2 * q_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(q_width, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = self.indexer_class(config, layer_idx)

    def forward(self, hidden_states, position_embeddings, compression_mask, cache=None, packed_bounds=None, **kwargs):
        query, gate = self.q_proj(hidden_states).unflatten(-1, (-1, 2 * self.head_dim)).chunk(2, dim=-1)
        key = self.k_proj(hidden_states).unflatten(-1, (-1, self.head_dim))
        value = self.v_proj(hidden_states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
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
        return self.o_proj((result * gate.sigmoid()).flatten(-2)), weights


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
        if hasattr(config, "num_experts"):
            self.mlp = Qwen4ExpTextSparseMoeBlock(config)
        else:
            self.mlp = Qwen4ExpTextMLP(config, intermediate_size=config.intermediate_size)
        ple_layers = getattr(config, "ple_layer_ids", ())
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
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)
        activations, streams, gains = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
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
    _can_record_outputs = {
        "attentions": Qwen4IndexedAttention,
        "hidden_states": Qwen4DecoderLayer,
        "router_logits": OutputRecorder(Qwen4ExpTextTopKRouter, index=0),
    }

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, i) for i in range(config.num_hidden_layers))
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config)
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        self.gradient_checkpointing = False
        self.post_init()

    def embedding_ids(self, embeddings):
        # Bound the temporary comparison for checkpoints with a large vocabulary.
        ids = torch.full(embeddings.shape[:-1], -1, device=embeddings.device, dtype=torch.long)
        with torch.no_grad():
            for start in range(0, self.config.vocab_size, 1024):
                matches = (embeddings.unsqueeze(-2) == self.embed_tokens.weight[start:start + 1024]).all(dim=-1)
                batch, token, candidate = matches.nonzero(as_tuple=True)
                ids[batch, token] = candidate + start
        if (ids < 0).any():
            raise ValueError("Qwen4 MoE needs ple_input_ids for modified input embeddings")
        return ids

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        use_cache=None, ple_input_ids=None, cu_seq_lens_q=None, **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        embeddings = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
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
        if getattr(self.config, "ple_layer_ids", ()):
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
        if ple_input_ids is None and getattr(self.config.text_config, "ple_layer_ids", ()):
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
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _no_split_modules = ["Qwen4DecoderLayer", "Qwen4ExpVisionBlock"]
    accepts_loss_kwargs = False

    def __init__(self, config):
        Qwen4ExpPreTrainedModel.__init__(self, config)
        self.model = self.model_class._from_config(config)
        text = config.get_text_config()
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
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
        loss = None if labels is None else self.loss_function(logits, labels, text.vocab_size)
        aux_loss = None
        if output_router_logits and result.router_logits:
            aux_loss = load_balancing_loss_func(result.router_logits, text.num_experts, text.num_experts_per_tok, attention_mask)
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
        super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length,
        )


class Qwen4ForCausalLM(Qwen4Head, GenerationMixin):
    config_class = Qwen4TextConfig
    model_class = Qwen4TextModel


class Qwen4ForConditionalGeneration(Qwen4Head, Qwen3_5ForConditionalGeneration):
    config_class = Qwen4Config
    model_class = Qwen4Model
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, pixel_values=None, pixel_values_videos=None,
        image_grid_thw=None, video_grid_thw=None, mm_token_type_ids=None, mm_encoder_outputs=None,
        logits_to_keep=0, **kwargs,
    ):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos, image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw, mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs, logits_to_keep=logits_to_keep, **kwargs,
        )
