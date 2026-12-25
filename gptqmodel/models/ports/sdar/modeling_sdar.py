# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/sdar/SPEC.md; see NOTICE.
"""SDAR decoder-only block-diffusion language model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..model_entry import TypedPreTrainedModel
from ..rotary import RotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPast,
    Cache,
    CausalLMOutputWithPast,
    DynamicCache,
    DynamicLayer,
    GenerationMixin,
    GradientCheckpointingLayer,
    StaticCache,
    StaticLayer,
    can_return_tuple,
    capture_outputs,
    is_exact_cache_class,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from .configuration_sdar import SDARConfig


class SDARRMSNorm(nn.Module):
    """RMS normalization with a learned per-channel gain."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), self.weight, self.variance_epsilon)


class SDARRotaryEmbedding(RotaryEmbedding):
    """SDAR bfloat16 inverse frequencies on the shared split-half rotary layout."""

    def compute_frequencies(self, device=None):
        config = self.config
        width = config.head_dim
        theta = config.rope_parameters["rope_theta"]
        powers = torch.arange(0, width, 2, dtype=torch.float32, device=device) / width
        inv_freq = (theta ** powers).reciprocal().to(torch.bfloat16)
        return inv_freq, 1.0


def _all_visible_attention(query, key, value):
    if query.device.type == "cuda" and query.dtype in (torch.float16, torch.bfloat16) and torch.version.hip is None:
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                return F.scaled_dot_product_attention(query, key, value, is_causal=False)
        except RuntimeError:
            pass
    return F.scaled_dot_product_attention(query, key, value, is_causal=False)


def _grouped_attention(query, key, value, mask):
    """Run noncausal attention with one flash group for all-visible rows and SDPA for masked rows."""
    batch, heads, query_length, _ = query.shape
    output = torch.empty_like(query)
    if query_length == 0:
        return output
    key_heads = key.shape[1]
    if key_heads != heads:
        repeats = heads // key_heads
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)

    for batch_index in range(batch):
        query_batch = query[batch_index:batch_index + 1]
        key_batch = key[batch_index:batch_index + 1]
        value_batch = value[batch_index:batch_index + 1]
        mask_batch = None if mask is None else mask[batch_index:batch_index + 1]

        groups = {}
        if mask_batch is None:
            groups[None] = range(query_length)
        else:
            if mask_batch.stride(2) == 0:
                mask_batch = mask_batch[:, :, :1, :]
            # Read the mask once per batch and keep row keys as bytes. The
            # singleton head axis stays compact for head-shared visibility.
            rows = mask_batch[0].transpose(0, 1).cpu().numpy()
            if mask_batch.shape[2] == 1:
                groups[rows[0].tobytes()] = range(query_length)
            else:
                for query_index, row in enumerate(rows):
                    groups.setdefault(row.tobytes(), []).append(query_index)

        for pattern, query_indices in groups.items():
            indices = torch.tensor(query_indices, device=query.device, dtype=torch.long)
            query_group = query_batch[:, :, indices, :]
            if pattern is None or all(pattern):
                group_output = _all_visible_attention(query_group, key_batch, value_batch)
            else:
                source_index = 0 if mask_batch.shape[2] == 1 else query_indices[0]
                row_mask = mask_batch[:, :, source_index, :]
                if row_mask.shape[1] == 1:
                    row_mask = row_mask.expand(-1, heads, -1)
                attn_mask = row_mask.unsqueeze(2).expand(-1, -1, len(query_indices), -1)
                group_output = F.scaled_dot_product_attention(
                    query_group, key_batch, value_batch, attn_mask=attn_mask
                )
            output[batch_index:batch_index + 1, :, indices, :] = group_output
    return output


class SDARSelfAttention(nn.Module):
    def __init__(self, config: SDARConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.attention_heads
        self.num_key_value_heads = config.key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        query_width = self.num_heads * self.head_dim
        kv_width = self.num_key_value_heads * self.head_dim
        bias = config.attention_bias
        self.q = nn.Linear(config.hidden_size, query_width, bias=bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=bias)
        self.q_norm = SDARRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = SDARRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        prefix_length: int = 0,
        use_cache: bool = False,
        store_kv: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        batch, sequence_length, _ = hidden_states.shape
        query = self.q(hidden_states).view(batch, sequence_length, self.num_heads, self.head_dim)
        key = self.k(hidden_states).view(batch, sequence_length, self.num_key_value_heads, self.head_dim)
        value = self.v(hidden_states).view(batch, sequence_length, self.num_key_value_heads, self.head_dim)
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(key).transpose(1, 2)
        value = value.transpose(1, 2)

        cos, sin = position_embeddings
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        key_for_attention = key
        value_for_attention = value
        if use_cache and cache is not None and prefix_length:
            layer = cache.layers[self.layer_idx]
            key_for_attention = torch.cat((layer.keys[..., :prefix_length, :], key), dim=2)
            value_for_attention = torch.cat((layer.values[..., :prefix_length, :], value), dim=2)

        attention_output = _grouped_attention(
            query, key_for_attention, value_for_attention, attention_mask
        )
        if use_cache and store_kv and cache is not None:
            cache.update(key, value, self.layer_idx)

        attention_output = attention_output.transpose(1, 2).reshape(
            batch, sequence_length, self.num_heads * self.head_dim
        )
        return self.out(attention_output)


class SDARMLP(nn.Module):
    def __init__(self, config: SDARConfig):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate(hidden_states))
        return self.down(gate * self.up(hidden_states))


class SDARDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: SDARConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.input_layernorm = SDARRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = SDARSelfAttention(config, layer_idx)
        self.post_attention_layernorm = SDARRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SDARMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: Cache | None = None,
        prefix_length: int = 0,
        use_cache: bool | None = None,
        store_kv: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            cache=cache,
            prefix_length=prefix_length,
            use_cache=use_cache,
            store_kv=store_kv,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)
        return hidden_states


def _normalize_visibility_mask(mask, *, batch, heads, queries, keys, device):
    """Normalize explicit boolean visibility while preserving broadcast axes."""
    if mask is None:
        raise ValueError("SDAR requires an explicit attention_mask with block visibility")
    if not torch.is_tensor(mask):
        raise TypeError("SDAR attention_mask must be a tensor")
    if mask.device != device:
        mask = mask.to(device)
    if mask.dtype != torch.bool:
        if not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("SDAR attention_mask must contain boolean or 0/1 visibility values")
        mask = mask != 0
    if mask.ndim == 4:
        shaped = mask
    elif mask.ndim == 3:
        if mask.shape[0] in (1, batch):
            shaped = mask.unsqueeze(1)
        else:
            shaped = mask.unsqueeze(0)
    elif mask.ndim == 2:
        if mask.shape[0] in (1, batch):
            shaped = mask.unsqueeze(1).unsqueeze(1)
        else:
            shaped = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 1:
        if mask.shape[0] != keys:
            raise ValueError("SDAR attention_mask key length must equal the committed plus current length")
        shaped = mask.view(1, 1, 1, keys)
    else:
        raise ValueError("SDAR attention_mask must be at least 1-D")
    if shaped.shape[-1] != keys:
        raise ValueError(
            f"SDAR attention_mask key length {shaped.shape[-1]} does not match committed plus current length {keys}"
        )
    if shaped.shape[-2] not in (1, queries):
        raise ValueError("SDAR attention_mask query length does not match the current input")
    if shaped.shape[0] not in (1, batch) or shaped.shape[1] not in (1, heads):
        raise ValueError("SDAR attention_mask batch or head dimension is incompatible")
    if shaped.stride(1) == 0:
        shaped = shaped[:, :1, :, :]
    return shaped.expand(batch, -1, -1, -1)


class SDARPreTrainedModel(TypedPreTrainedModel):
    config: SDARConfig
    config_class = SDARConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["SDARDecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_sdpa = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": SDARDecoderLayer}

    def _init_weights(self, module):
        if isinstance(module, SDARRotaryEmbedding):
            module.reset_frequencies()
            return
        super()._init_weights(module)


class SDARModel(SDARPreTrainedModel):
    def __init__(self, config: SDARConfig):
        super().__init__(config)
        pad_token_id = config.pad_token_id
        if isinstance(pad_token_id, int) and 0 <= pad_token_id < config.vocab:
            self.padding_idx = pad_token_id
        else:
            self.padding_idx = None
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [SDARDecoderLayer(config, layer_idx) for layer_idx in range(config.layers_hidden)]
        )
        self.final_layernorm = SDARRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = SDARRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        store_kv: bool = False,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if cache is not None and not isinstance(cache, (DynamicCache, StaticCache)):
            raise TypeError("SDAR cache must be a dense DynamicCache or StaticCache")
        if use_cache is None:
            use_cache = bool(self.config.use_cache)

        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        batch, sequence_length, _ = inputs_embeds.shape

        working_cache = cache if use_cache else None
        if use_cache and working_cache is None:
            working_cache = DynamicCache()

        prefix_length = 0
        if working_cache is not None:
            if working_cache.offloading:
                raise ValueError("SDAR requires a resident KV cache")
            if (
                store_kv
                and working_cache.layer_class_to_replicate is None
                and len(working_cache.layers) < len(self.layers)
            ):
                raise ValueError("SDAR cache must have storage for every decoder layer")
            lengths = []
            for layer_idx in range(len(self.layers)):
                if layer_idx >= len(working_cache.layers):
                    lengths.append(0)
                    continue
                cache_layer = working_cache.layers[layer_idx]
                is_static = is_exact_cache_class(cache_layer, StaticLayer)
                if not is_static and not is_exact_cache_class(cache_layer, DynamicLayer):
                    raise ValueError("SDAR requires full-length dense KV cache layers")
                length = int(cache_layer.get_seq_length())
                if is_static and store_kv and length + sequence_length > cache_layer.max_cache_len:
                    raise ValueError("SDAR committed tokens exceed the static KV cache capacity")
                lengths.append(length)
            if len(set(lengths)) > 1:
                raise ValueError("SDAR cache must hold one uniform committed prefix across all layers")
            prefix_length = lengths[0] if lengths else 0

        keys = prefix_length + sequence_length
        attention_mask = _normalize_visibility_mask(
            attention_mask,
            batch=batch,
            heads=self.config.attention_heads,
            queries=sequence_length,
            keys=keys,
            device=inputs_embeds.device,
        )

        if position_ids is None:
            position_ids = torch.arange(
                prefix_length, prefix_length + sequence_length,
                device=inputs_embeds.device, dtype=torch.long,
            ).unsqueeze(0)
        else:
            if position_ids.device != inputs_embeds.device:
                position_ids = position_ids.to(inputs_embeds.device)
            if position_ids.shape[-1] != sequence_length:
                raise ValueError("SDAR position_ids length must match the input sequence")

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                cache=working_cache,
                prefix_length=prefix_length,
                use_cache=use_cache,
                store_kv=store_kv,
                **kwargs,
            )
        hidden_states = self.final_layernorm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=working_cache if use_cache else None,
        )


def _first_exceeding_index(cumulative: torch.Tensor, threshold: float) -> torch.Tensor:
    """Return the first index whose cumulative mass exceeds ``threshold``."""
    exceeds = cumulative > threshold
    found = exceeds.any(dim=-1)
    last = torch.full_like(cumulative[..., 0], cumulative.shape[-1] - 1, dtype=torch.long)
    first = exceeds.to(torch.int64).argmax(dim=-1)
    return torch.where(found, first, last)


def filter_scores(
    scores: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Apply SDAR temperature, tie-preserving top-k and descending top-p masking."""
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature <= 0:
        raise ValueError("SDAR temperature must be positive")
    if top_p is None:
        top_p = 1.0
    if not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or top_p <= 0 or top_p > 1:
        raise ValueError("SDAR top_p must be in (0, 1]")
    if top_k is not None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise ValueError("SDAR top_k must be a non-negative integer or None")
    if not torch.is_tensor(scores) or scores.ndim < 1:
        raise ValueError("SDAR scores must be a tensor with a vocabulary dimension")

    filtered = scores.to(torch.float32) / float(temperature)
    if top_k is not None and top_k > 0:
        k = min(top_k, filtered.shape[-1])
        kth = torch.topk(filtered, k=k, dim=-1, largest=True, sorted=True).values[..., -1:]
        filtered = filtered.masked_fill(filtered < kth, float("-inf"))
    if float(top_p) < 1.0:
        probabilities = filtered.softmax(dim=-1)
        sorted_probabilities, sorted_indices = torch.sort(
            probabilities, dim=-1, descending=True, stable=True
        )
        cumulative = sorted_probabilities.cumsum(dim=-1)
        first = _first_exceeding_index(cumulative, float(top_p))
        positions = torch.arange(probabilities.shape[-1], device=probabilities.device)
        keep_sorted = positions <= first.unsqueeze(-1)
        keep = torch.zeros_like(keep_sorted).scatter(-1, sorted_indices, keep_sorted)
        filtered = filtered.masked_fill(~keep, float("-inf"))
    return filtered


def _sample_block(logits: torch.Tensor, temperature: float, top_k: int | None, top_p: float):
    """Draw one token per position from the filtered block distribution."""
    scores = logits.to(torch.float32) / float(temperature)
    if top_k is not None and top_k > 0:
        k = min(top_k, scores.shape[-1])
        kth = torch.topk(scores, k=k, dim=-1, largest=True, sorted=True).values[..., -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    probabilities = scores.softmax(dim=-1)
    if top_p is not None and float(top_p) < 1.0:
        sorted_probabilities, sorted_indices = torch.sort(
            probabilities, dim=-1, descending=True, stable=True
        )
        cumulative = sorted_probabilities.cumsum(dim=-1)
        first = _first_exceeding_index(cumulative, float(top_p))
        positions = torch.arange(probabilities.shape[-1], device=probabilities.device)
        keep_sorted = positions <= first.unsqueeze(-1)
        kept = torch.where(keep_sorted, sorted_probabilities, torch.zeros_like(sorted_probabilities))
        probabilities = torch.zeros_like(probabilities).scatter(-1, sorted_indices, kept)
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    samples = torch.multinomial(
        probabilities.reshape(-1, probabilities.shape[-1]), 1
    ).reshape(probabilities.shape[:-1])
    confidence = probabilities.gather(-1, samples.unsqueeze(-1)).squeeze(-1)
    return samples, confidence


def _block_visibility(length: int, block_size: int, device) -> torch.Tensor:
    positions = torch.arange(length, device=device)
    blocks = positions // block_size
    return (blocks[:, None] >= blocks[None, :]).unsqueeze(0).unsqueeze(0)


class SDARForCausalLM(SDARPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config: SDARConfig):
        super().__init__(config)
        self.model = SDARModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = inherit_module_node(self.lm_head, value)

    def get_decoder(self):
        return self.model

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        return super().save_pretrained(
            *args, save_original_format=save_original_format, **kwargs
        )

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        store_kv: bool = False,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        if isinstance(logits_to_keep, int) and logits_to_keep < 0:
            raise ValueError("SDAR logits_to_keep cannot be negative")
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            store_kv=store_kv,
            return_dict=True,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            if labels.shape == outputs.last_hidden_state.shape[:2]:
                labels = slice_logits_to_keep(labels.unsqueeze(-1), logits_to_keep).squeeze(-1)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
        )

    @torch.no_grad()
    def generate(
        self,
        inputs: torch.LongTensor | None = None,
        *,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 128,
        block_size: int = 8,
        rounds: int = 8,
        mask_token_id: int = 151669,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        strategy: str = "sequential",
        confidence_threshold: float = 0.85,
        stop_token_ids: int | list[int] | tuple[int, ...] | None = None,
        use_cache: bool = True,
        pad_token_id: int | None = None,
        disable_compile: bool | None = None,
    ) -> torch.Tensor:
        """Run the eager SDAR sampler on a single unpadded prompt.

        The wrapper can provide padding and compile options for the common
        generation interface. SDAR samples complete diffusion blocks eagerly.
        """
        if inputs is not None:
            if input_ids is not None:
                raise ValueError("Specify exactly one of inputs and input_ids")
            input_ids = inputs
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("SDAR generation requires rank-two integer input_ids")
        if input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("SDAR generation supports batch one with a non-empty prompt")
        if input_ids.dtype == torch.bool or input_ids.is_floating_point():
            raise ValueError("SDAR generation requires integer input_ids")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
            raise ValueError("SDAR max_new_tokens must be a positive integer")
        if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
            raise ValueError("SDAR block_size must be a positive integer")
        if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1:
            raise ValueError("SDAR rounds must be a positive integer")
        if strategy not in ("sequential", "static", "dynamic"):
            raise ValueError(f"Unsupported SDAR generation strategy: {strategy!r}")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature <= 0:
            raise ValueError("SDAR temperature must be positive")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0
        ):
            raise ValueError("SDAR top_k must be a non-negative integer or None")
        if not isinstance(top_p, (int, float)) or isinstance(top_p, bool) or top_p <= 0 or top_p > 1:
            raise ValueError("SDAR top_p must be in (0, 1]")
        if not isinstance(confidence_threshold, (int, float)) or isinstance(confidence_threshold, bool):
            raise ValueError("SDAR confidence_threshold must be numeric")
        if not isinstance(mask_token_id, int) or isinstance(mask_token_id, bool):
            raise ValueError("SDAR mask_token_id must be an integer")
        if mask_token_id < 0 or mask_token_id >= self.config.vocab:
            raise ValueError("SDAR mask_token_id must be inside the vocabulary")
        if attention_mask is not None:
            if not torch.is_tensor(attention_mask) or tuple(attention_mask.shape) != tuple(input_ids.shape):
                raise ValueError("SDAR generation attention_mask must match the prompt shape")
            if not bool((attention_mask != 0).all()):
                raise ValueError("SDAR generation requires an unpadded prompt")

        if stop_token_ids is None:
            stops = set()
        elif isinstance(stop_token_ids, int) and not isinstance(stop_token_ids, bool):
            stops = {stop_token_ids}
        else:
            stops = {int(token) for token in stop_token_ids}

        prompt_length = int(input_ids.shape[1])
        prompt = input_ids
        total_requested = prompt_length + int(max_new_tokens)
        total_length = ((total_requested + block_size - 1) // block_size) * block_size
        output = torch.full(
            (1, total_length), int(mask_token_id), dtype=prompt.dtype, device=prompt.device
        )
        output[:, :prompt_length] = prompt

        prefix_length = (prompt_length // block_size) * block_size
        cache = DynamicCache() if use_cache else None
        if use_cache and prefix_length:
            self.model(
                input_ids=output[:, :prefix_length],
                attention_mask=_block_visibility(prefix_length, block_size, output.device),
                position_ids=torch.arange(prefix_length, device=output.device).unsqueeze(0),
                cache=cache,
                use_cache=True,
                store_kv=True,
            )

        block_start = prefix_length
        while block_start < total_length:
            block_end = block_start + block_size
            resolved = torch.zeros(block_size, dtype=torch.bool, device=output.device)
            if block_start < prompt_length:
                fixed = min(prompt_length, block_end) - block_start
                resolved[:fixed] = True

            for round_index in range(rounds):
                if bool(resolved.all()):
                    break
                block_tokens = output[:, block_start:block_end]
                if use_cache:
                    prefix_now = cache.get_seq_length()
                    visibility = torch.ones(
                        (1, 1, 1, prefix_now + block_size),
                        dtype=torch.bool,
                        device=output.device,
                    )
                    logits = self(
                        input_ids=block_tokens,
                        attention_mask=visibility,
                        position_ids=torch.arange(
                            block_start, block_end, device=output.device
                        ).unsqueeze(0),
                        cache=cache,
                        use_cache=True,
                        store_kv=False,
                        return_dict=True,
                    ).logits
                else:
                    full_visibility = _block_visibility(total_length, block_size, output.device)
                    logits = self(
                        input_ids=output,
                        attention_mask=full_visibility,
                        position_ids=torch.arange(total_length, device=output.device).unsqueeze(0),
                        use_cache=False,
                        return_dict=True,
                    ).logits[:, block_start:block_end, :]
                samples, confidence = _sample_block(logits, temperature, top_k, top_p)
                quota = block_size // rounds + (1 if round_index < block_size % rounds else 0)
                unresolved = ~resolved
                if strategy == "sequential":
                    candidates = unresolved.nonzero().flatten()
                    selected = candidates[:quota]
                else:
                    candidates = unresolved.nonzero().flatten()
                    if strategy == "dynamic":
                        above = unresolved & (confidence[0] > float(confidence_threshold))
                        if int(above.sum()) >= quota:
                            selected = above.nonzero().flatten()
                        else:
                            order = torch.argsort(
                                confidence[0, candidates], descending=True, stable=True
                            )
                            selected = candidates[order[:quota]]
                    else:
                        order = torch.argsort(
                            confidence[0, candidates], descending=True, stable=True
                        )
                        selected = candidates[order[:quota]]
                if selected.numel():
                    output[0, block_start + selected] = samples[0, selected].to(output.dtype)
                    resolved[selected] = True
            if not bool(resolved.all()):
                raise ValueError(
                    f"SDAR generation exhausted {rounds} rounds with unresolved mask positions"
                )

            if use_cache:
                prefix_now = cache.get_seq_length()
                self.model(
                    input_ids=output[:, block_start:block_end],
                    attention_mask=torch.ones(
                        (1, 1, 1, prefix_now + block_size),
                        dtype=torch.bool,
                        device=output.device,
                    ),
                    position_ids=torch.arange(
                        block_start, block_end, device=output.device
                    ).unsqueeze(0),
                    cache=cache,
                    use_cache=True,
                    store_kv=True,
                )
            if stops:
                generated = output[0, prompt_length:block_end]
                if any(int(token) in stops for token in generated.tolist()):
                    break
            block_start = block_end
        return output


__all__ = [
    "SDARConfig",
    "SDARForCausalLM",
    "SDARModel",
    "SDARRMSNorm",
    "SDARRotaryEmbedding",
    "filter_scores",
]
