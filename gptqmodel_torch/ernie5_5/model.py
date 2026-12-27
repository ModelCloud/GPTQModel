# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone ERNIE 5.5 text model and draft execution."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..dimensions import StandaloneConfigBoundary
from ..model_nodes import describe_text_model
from ..outputs import DecoderOutput
from .cache import ErnieCache, ErnieDraftCache
from .layers import (
    ErnieDenseMLP,
    ErnieDraftAttention,
    ErnieFinalContract,
    ErnieHCAAttention,
    ErnieHyperConnection,
    ErnieMLAAttention,
    ErnieMoE,
    ErnieRMSNorm,
    PackedFP8Linear,
)
from .ops import collapse_streams, expand_streams, multimax, rms_norm


def _module_device(module):
    parameter = next(module.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(module.buffers(), None)
    return None if buffer is None else buffer.device


def _on_device(value, device):
    return value if device is None or value.device == device else value.to(device)


@dataclass
class ErnieDecoderOutput(DecoderOutput):
    mtp_features: torch.Tensor | None = None

    def __iter__(self):
        yield from super().__iter__()
        if self.mtp_features is not None:
            yield "mtp_features"

    def __len__(self):
        return super().__len__() + int(self.mtp_features is not None)

    def __getitem__(self, key):
        if key == "mtp_features" and self.mtp_features is not None:
            return self.mtp_features
        return super().__getitem__(key)

    def to_tuple(self):
        return super().to_tuple() + (() if self.mtp_features is None else (self.mtp_features,))


class ErnieLMHead(nn.Module):
    def __init__(self, vocab, hidden, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, hidden, dtype=dtype))
        self.multimax_ranges = nn.Parameter(torch.empty(4, dtype=torch.float32))
        self.multimax_ts = nn.Parameter(torch.empty(4, dtype=torch.float32))

    def raw_logits(self, hidden):
        values = hidden.float()
        return torch.cat([F.linear(values, weight.float()) for weight in self.weight.split(8192)], dim=-1)

    def forward(self, hidden):
        return multimax(self.raw_logits(hidden), self.multimax_ranges, self.multimax_ts)


class ErnieDecoderLayer(nn.Module):
    def __init__(self, config, dtype, layer_id, *, ratio):
        super().__init__()
        hidden = config.hidden_size
        self.input_layernorm = ErnieRMSNorm(hidden, config.rms_norm_eps, dtype)
        self.post_attention_layernorm = ErnieRMSNorm(hidden, config.rms_norm_eps, dtype)
        self.attn_hc = ErnieHyperConnection(
            hidden, config.hc_mult, config.hc_eps, config.rms_norm_eps, config.hc_sinkhorn_iters
        )
        self.ffn_hc = ErnieHyperConnection(
            hidden, config.hc_mult, config.hc_eps, config.rms_norm_eps, config.hc_sinkhorn_iters
        )
        if ratio == -2:
            self.self_attn = ErnieMLAAttention(config, dtype)
        else:
            self.self_attn = ErnieHCAAttention(config, dtype, compressor=True)
        if layer_id < config.first_k_dense_replace:
            self.mlp = ErnieDenseMLP(config, dtype)
        else:
            self.mlp = ErnieMoE(config, dtype)

    def forward(self, hidden, positions, state):
        pre, post, residual_mix = self.attn_hc(hidden)
        collapsed = collapse_streams(hidden, pre)
        normalized = self.input_layernorm(collapsed)
        branch = self.self_attn(normalized, positions, state)
        hidden = expand_streams(branch, hidden, post, residual_mix)
        pre, post, residual_mix = self.ffn_hc(hidden)
        normalized = self.post_attention_layernorm(collapse_streams(hidden, pre))
        branch = self.mlp(normalized)
        return expand_streams(branch, hidden, post, residual_mix)


class ErnieDraftLayer(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        hidden = config.hidden_size
        self.input_layernorm = ErnieRMSNorm(hidden, config.rms_norm_eps, dtype)
        self.post_attention_layernorm = ErnieRMSNorm(hidden, config.rms_norm_eps, dtype)
        self.attn_hc = ErnieHyperConnection(
            hidden, config.hc_mult, config.hc_eps, config.rms_norm_eps, config.hc_sinkhorn_iters
        )
        self.ffn_hc = ErnieHyperConnection(
            hidden, config.hc_mult, config.hc_eps, config.rms_norm_eps,
            config.hc_sinkhorn_iters,
        )
        self.self_attn = ErnieDraftAttention(config, dtype)
        routed = config.dspark_n_routed_experts or config.n_routed_experts
        selected = config.dspark_num_experts_per_tok or config.num_experts_per_tok
        self.mlp = ErnieMoE(config, dtype, experts=routed, selected=selected)

    def forward(self, hidden, positions, state=None, *, accepted=None):
        pre, post, residual_mix = self.attn_hc(hidden)
        collapsed = collapse_streams(hidden, pre)
        normalized = self.input_layernorm(collapsed)
        branch = self.self_attn(normalized, positions, state, accepted=accepted)
        hidden = expand_streams(branch, hidden, post, residual_mix)
        pre, post, residual_mix = self.ffn_hc(hidden)
        normalized = self.post_attention_layernorm(collapse_streams(hidden, pre))
        branch = self.mlp(normalized)
        return expand_streams(branch, hidden, post, residual_mix)


class ErnieMarkovHead(nn.Module):
    def __init__(self, vocab, rank, dtype):
        super().__init__()
        self.markov_w1 = nn.Module()
        self.markov_w1.weight = nn.Parameter(torch.empty(vocab, rank, dtype=dtype))
        self.markov_w2 = nn.Module()
        self.markov_w2.weight = nn.Parameter(torch.empty(vocab, rank, dtype=dtype))

    def embed(self, previous_ids, device):
        return F.embedding(previous_ids.to(device), self.markov_w1.weight.to(device))

    def bias(self, previous_ids, device):
        embedding = self.embed(previous_ids, device)
        return F.linear(embedding, self.markov_w2.weight.to(device)).float()


class ErnieConfidenceHead(nn.Module):
    def __init__(self, width, dtype):
        super().__init__()
        self.projection = nn.Module()
        self.projection.weight = nn.Parameter(torch.empty(1, width, dtype=torch.float32))

    def forward(self, values):
        return F.linear(values.float(), self.projection.weight).squeeze(-1)


class ErnieDraftHead(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        hidden = config.hidden_size
        targets = tuple(config.dspark_target_layer_ids)
        self.targets = targets
        self.layers = nn.ModuleList(ErnieDraftLayer(config, dtype) for _ in targets)
        self.feature_norm = ErnieRMSNorm(hidden, config.rms_norm_eps, dtype)
        self.feature_projection = PackedFP8Linear(hidden * len(targets), hidden)
        self.markov_head = ErnieMarkovHead(config.vocab_size, config.dspark_markov_rank, dtype)
        self.confidence_head = ErnieConfidenceHead(hidden + config.dspark_markov_rank, dtype)
        self.mhc_contract = ErnieFinalContract(
            hidden, config.hc_mult, config.hc_eps, config.rms_norm_eps
        )
        self.final_layernorm = ErnieRMSNorm(hidden, config.rms_norm_eps, dtype)


class ErnieBackbone:
    def init_backbone(self, config, *, dtype=None):
        dtype = dtype or config.dtype or torch.bfloat16
        if isinstance(dtype, str):
            if dtype.lower() in ("bfloat16", "bf16"):
                dtype = torch.bfloat16
            else:
                raise ValueError("ERNIE 5.5 streams use bfloat16")
        if dtype != torch.bfloat16:
            raise ValueError("ERNIE 5.5 streams use bfloat16")
        self.config = config
        hidden = config.hidden_size
        self.token_embedding = nn.Embedding(config.vocab_size, hidden, dtype=dtype)
        self.layers = nn.ModuleList(
            ErnieDecoderLayer(config, dtype, index, ratio=ratio)
            for index, ratio in enumerate(config.compress_ratios)
        )
        self.final_layernorm = ErnieRMSNorm(hidden, config.rms_norm_eps, dtype)
        self.mhc_contract = ErnieFinalContract(
            hidden, config.hc_mult, config.hc_eps, config.rms_norm_eps
        )
        self.lm_head = ErnieLMHead(config.vocab_size, hidden, dtype)
        self.mtp = None
        if config.dspark_target_layer_ids:
            self.mtp = ErnieDraftHead(config, dtype)
        self.vocab_size = config.vocab_size
        describe_text_model(self, backbone="")

    @property
    def device(self):
        return self.token_embedding.weight.device

    @property
    def dtype(self):
        return self.token_embedding.weight.dtype

    def get_input_embeddings(self):
        return self.token_embedding

    def get_output_embeddings(self):
        return self.lm_head

    def is_calibrating(self):
        return False

    output_type = ErnieDecoderOutput

    def backbone_output(self, logits, past_key_values, mtp_features):
        return self.output_type(
            logits=logits, cache=past_key_values, mtp_features=mtp_features
        )

    def _validate_inputs(self, input_ids, inputs_embeds, attention_mask, cache, use_cache, logits_to_keep):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of input_ids and inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2 or input_ids.shape[1] <= 0 or input_ids.shape[0] <= 0:
                raise ValueError("ERNIE input_ids must have shape [batch, length] with positive sizes")
            if input_ids.dtype not in (torch.int64, torch.int32):
                raise ValueError("ERNIE input_ids must be an integer token tensor")
            batch, length = input_ids.shape
            if int(input_ids.min()) < 0 or int(input_ids.max()) >= self.config.vocab_size:
                raise ValueError("ERNIE input token id is outside the vocabulary")
        else:
            if inputs_embeds.ndim != 3 or inputs_embeds.shape[1] <= 0 or inputs_embeds.shape[0] <= 0:
                raise ValueError("ERNIE inputs_embeds must have shape [batch, length, hidden]")
            if inputs_embeds.shape[2] != self.config.hidden_size:
                raise ValueError("ERNIE inputs_embeds hidden width differs from the config")
            if not inputs_embeds.is_floating_point():
                raise ValueError("ERNIE inputs_embeds must be floating point")
            batch, length = inputs_embeds.shape[:2]
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape[0] != batch or attention_mask.shape[1] < length:
                raise ValueError("ERNIE attention_mask must have [batch, at-least-length] shape")
            active = attention_mask[:, -length:].to(torch.bool)
        else:
            active = torch.ones((batch, length), dtype=torch.bool, device=input_ids.device if input_ids is not None else inputs_embeds.device)
        if (
            not isinstance(logits_to_keep, int)
            or isinstance(logits_to_keep, bool)
            or logits_to_keep < 0
        ):
            raise ValueError("ERNIE logits_to_keep must be a nonnegative integer")
        if use_cache is not None and not isinstance(use_cache, bool):
            raise ValueError("ERNIE use_cache must be a boolean or None")
        if use_cache is None:
            use_cache = bool(self.config.use_cache)
        if cache is not None:
            if not use_cache:
                raise ValueError("ERNIE cannot accept a cache when caching is disabled")
            if not isinstance(cache, ErnieCache):
                raise ValueError("ERNIE requires ErnieCache for cached execution")
            if tuple(cache.schedule) != tuple(self.config.compress_ratios):
                raise ValueError("ERNIE cache schedule differs from the model")
            if any(
                layer.window != int(self.config.sliding_window)
                for layer in cache.layers
            ):
                raise ValueError("ERNIE cache window differs from the model")
            if cache.batch_size is not None and cache.batch_size != batch:
                raise ValueError("ERNIE cache batch size differs from the input")
        return batch, length, active, use_cache

    def forward_backbone(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        logits_to_keep=0,
        output_mtp_features=False,
    ):
        batch, length, active, use_cache = self._validate_inputs(
            input_ids, inputs_embeds, attention_mask, cache, use_cache, logits_to_keep
        )
        keep = length if logits_to_keep == 0 else min(logits_to_keep, length)
        start_column = length - keep
        device = self.token_embedding.weight.device
        dtype = self.token_embedding.weight.dtype
        if input_ids is not None:
            input_ids = input_ids.to(device)
            active = active.to(device)
        else:
            inputs_embeds = inputs_embeds.to(device=device, dtype=dtype)
            active = active.to(device)
        if cache is not None:
            snapshot = cache.snapshot()
            active_cache = cache
            active_cache.ensure_batch(batch)
        elif use_cache:
            active_cache = ErnieCache(self.config)
            active_cache.ensure_batch(batch)
            snapshot = None
        else:
            active_cache = None
            snapshot = None
        targets = tuple(self.config.dspark_target_layer_ids) if output_mtp_features else ()
        features_count = self.config.hidden_size * len(targets)
        logits = torch.zeros((batch, keep, self.config.vocab_size), dtype=torch.float32, device=device)
        features = (
            torch.zeros((batch, keep, features_count), dtype=dtype, device=device)
            if targets else None
        )
        try:
            for row in range(batch):
                indices = torch.nonzero(active[row], as_tuple=False).flatten()
                count = int(indices.numel())
                if count == 0:
                    continue
                row_cache = active_cache
                if row_cache is not None:
                    start_length = row_cache.row_lengths[row]
                else:
                    row_cache = ErnieCache(self.config)
                    row_cache.ensure_batch(1)
                    start_length = 0
                positions = torch.arange(
                    start_length, start_length + count, device=device, dtype=torch.long
                )
                if input_ids is not None:
                    tokens = self.token_embedding(input_ids[row, indices])
                else:
                    tokens = inputs_embeds[row, indices]
                streams = self.config.hc_mult
                hidden = tokens.unsqueeze(-2).expand(-1, streams, -1).unsqueeze(0)
                tap_values = {}
                for layer_index, layer in enumerate(self.layers):
                    if row_cache is active_cache:
                        state = row_cache.row_state(layer_index, row)
                    else:
                        state = row_cache.row_state(layer_index, 0)
                    layer_device = _module_device(layer)
                    hidden = layer(
                        _on_device(hidden, layer_device),
                        _on_device(positions, layer_device),
                        state,
                    )
                    if layer_index in targets:
                        tap = hidden.float().mean(-2).to(dtype)
                        tap_values[layer_index] = tap[0].to(device)
                keep_local = indices >= start_column
                if keep_local.any():
                    retained = torch.nonzero(keep_local, as_tuple=False).flatten()
                    subset = hidden[:, retained.to(hidden.device)]
                    collapsed = self.mhc_contract(
                        _on_device(subset, _module_device(self.mhc_contract))
                    )
                    normalized = self.final_layernorm(
                        _on_device(collapsed, _module_device(self.final_layernorm))
                    )
                    row_logits = self.lm_head(
                        _on_device(normalized[0], _module_device(self.lm_head))
                    ).to(device)
                    destination = indices[retained] - start_column
                    logits[row, destination] = row_logits
                    if targets:
                        joined = torch.cat([tap_values[target][retained] for target in targets], dim=-1)
                        features[row, destination] = joined
                if row_cache is active_cache:
                    active_cache.row_lengths[row] = start_length + count
        except Exception:
            if snapshot is not None:
                cache.restore(snapshot)
            raise
        return self.backbone_output(
            logits=logits,
            past_key_values=active_cache if use_cache else None,
            mtp_features=features,
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        logits_to_keep=0,
        output_mtp_features=False,
    ):
        return self.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            output_mtp_features=output_mtp_features,
        )

    @torch.no_grad()
    def forward_spec(
        self,
        anchor_ids=None,
        main_hidden=None,
        start_pos=0,
        *,
        queries=None,
        cache=None,
        temperature=0.0,
    ):
        return self.forward_spec_backbone(
            anchor_ids=anchor_ids,
            main_hidden=main_hidden,
            start_pos=start_pos,
            queries=queries,
            cache=cache,
            temperature=temperature,
        )

    @torch.no_grad()
    def forward_spec_backbone(
        self,
        anchor_ids=None,
        main_hidden=None,
        start_pos=0,
        *,
        queries=None,
        cache=None,
        temperature=0.0,
    ):
        """Seed verified draft context and propose a speculative block."""
        draft = self.mtp
        if draft is None:
            raise ValueError("ERNIE checkpoint has no draft blocks")
        if not isinstance(cache, ErnieDraftCache):
            raise ValueError("ERNIE draft execution requires ErnieDraftCache")
        if (
            cache.block_size != int(self.config.dspark_block_size)
            or cache.window != int(self.config.sliding_window)
            or cache.num_layers != len(tuple(self.config.dspark_target_layer_ids))
        ):
            raise ValueError("ERNIE draft cache geometry differs from the model")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
            raise ValueError("ERNIE draft temperature must be a finite nonnegative number")
        temperature = float(temperature)
        if not torch.isfinite(torch.tensor(temperature)) or temperature < 0:
            raise ValueError("ERNIE draft temperature must be a finite nonnegative number")
        if (anchor_ids is None) == (queries is None):
            raise ValueError("Pass exactly one of anchor_ids and queries")
        block = int(self.config.dspark_block_size)
        if block <= 0:
            raise ValueError("ERNIE draft block size must be positive")
        targets = tuple(self.config.dspark_target_layer_ids)
        width = self.config.hidden_size * len(targets)
        device = self.token_embedding.weight.device

        if anchor_ids is not None:
            if not isinstance(anchor_ids, torch.Tensor) or anchor_ids.ndim != 1:
                raise ValueError("ERNIE draft anchor_ids must have shape [batch]")
            if anchor_ids.dtype not in (torch.int64, torch.int32):
                raise ValueError("ERNIE draft anchor_ids must be integer token IDs")
            batch = int(anchor_ids.shape[0])
            if batch <= 0:
                raise ValueError("ERNIE draft batch must be positive")
            anchor_ids = anchor_ids.to(device)
            if int(anchor_ids.min()) < 0 or int(anchor_ids.max()) >= self.config.vocab_size:
                raise ValueError("ERNIE draft anchor token is outside the vocabulary")
            query_ids = torch.full(
                (batch, block),
                int(self.config.dspark_noise_token_id),
                dtype=torch.long,
                device=device,
            )
            query_ids[:, 0] = anchor_ids
        else:
            if not isinstance(queries, torch.Tensor) or queries.ndim != 2:
                raise ValueError("ERNIE draft queries must have shape [batch, block]")
            if queries.shape[1] != block:
                raise ValueError("ERNIE draft query width differs from the block size")
            if queries.dtype not in (torch.int64, torch.int32):
                raise ValueError("ERNIE draft queries must be integer token IDs")
            batch = int(queries.shape[0])
            if batch <= 0:
                raise ValueError("ERNIE batch must be positive")
            queries = queries.to(device)
            if int(queries.min()) < 0 or int(queries.max()) >= self.config.vocab_size:
                raise ValueError("ERNIE query token is outside the vocabulary")
            query_ids = queries.long()

        if isinstance(start_pos, torch.Tensor):
            if start_pos.ndim > 1 or start_pos.dtype not in (
                torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8
            ):
                raise ValueError("ERNIE draft start_pos tensor must be integer scalar or per-row")
            raw_starts = start_pos.tolist()
            starts = [raw_starts] * batch if start_pos.ndim == 0 else list(raw_starts)
        elif isinstance(start_pos, (list, tuple)):
            starts = list(start_pos)
        elif isinstance(start_pos, int) and not isinstance(start_pos, bool):
            starts = [start_pos] * batch
        else:
            raise ValueError("ERNIE draft start_pos must be a scalar or per-row sequence")
        if (
            len(starts) != batch
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in starts
            )
        ):
            raise ValueError("ERNIE draft start_pos must have one nonnegative value per row")

        if any(row.pending_ids is not None for row in cache.rows):
            raise ValueError("ERNIE draft cache has an uncommitted pending block")
        snapshot = cache.snapshot()
        try:
            cache.ensure_batch(batch)
            rows = []
            if main_hidden is not None:
                if isinstance(main_hidden, torch.Tensor):
                    if main_hidden.ndim != 3 or main_hidden.shape[0] != batch or main_hidden.shape[2] != width:
                        raise ValueError("ERNIE draft main_hidden must have shape [batch, length, tap_width]")
                    if not main_hidden.is_floating_point():
                        raise ValueError("ERNIE draft main_hidden must be floating point")
                    per_row = [main_hidden[index] for index in range(batch)]
                elif isinstance(main_hidden, (list, tuple)) and len(main_hidden) == batch:
                    per_row = list(main_hidden)
                else:
                    raise ValueError("ERNIE draft main_hidden must be a batched tensor or per-row sequence")
                for index, values in enumerate(per_row):
                    if values is None:
                        rows.append(None)
                        continue
                    if not isinstance(values, torch.Tensor) or values.ndim != 2 or values.shape[1] != width:
                        raise ValueError("ERNIE draft per-row main_hidden must have shape [length, tap_width]")
                    if not values.is_floating_point() or values.shape[0] <= 0:
                        raise ValueError("ERNIE draft main_hidden requires a nonempty floating sequence")
                    if not torch.isfinite(values).all():
                        raise ValueError("ERNIE draft main_hidden must contain finite values")
                    values = values.to(
                        device=_module_device(draft.feature_projection),
                        dtype=self.token_embedding.weight.dtype,
                    )
                    rows.append(values)
            else:
                rows = [None] * batch

            outputs = []
            for row in range(batch):
                state = cache.rows[row]
                context = state.context
                context_positions = list(state.context_positions)
                values = rows[row]
                if values is not None:
                    if context_positions:
                        if starts[row] != context_positions[-1] + 1:
                            raise ValueError("ERNIE draft main features must extend the verified context continuously")
                    projected = draft.feature_projection(values.unsqueeze(0))
                    projected = draft.feature_norm(
                        _on_device(projected, _module_device(draft.feature_norm))
                    )[0]
                    positions = torch.arange(
                        starts[row],
                        starts[row] + projected.shape[0],
                        device=device,
                        dtype=torch.long,
                    )
                    if context is not None:
                        context = _on_device(context, projected.device)
                    context = projected if context is None else torch.cat((context, projected), dim=0)
                    context_positions.extend(int(value) for value in positions.tolist())
                if context is not None and context_positions:
                    query_start = context_positions[-1] + 1
                else:
                    query_start = starts[row]
                query_positions = torch.arange(
                    query_start, query_start + block, device=device, dtype=torch.long
                )
                tokens = query_ids[row]
                embedding = self.token_embedding(tokens)
                streams = self.config.hc_mult
                hidden = embedding.unsqueeze(-2).expand(-1, streams, -1).unsqueeze(0)
                window = int(self.config.sliding_window)
                if context is not None and context.numel():
                    accepted_context = context[-window:]
                    accepted_positions = torch.tensor(
                        context_positions[-len(accepted_context):],
                        dtype=torch.long,
                        device=device,
                    )
                else:
                    accepted_context = None
                    accepted_positions = None
                for layer in draft.layers:
                    layer_device = _module_device(layer)
                    accepted = None
                    if accepted_context is not None:
                        accepted = layer.self_attn.accepted_kv(
                            _on_device(accepted_context.unsqueeze(0), layer_device),
                            _on_device(accepted_positions, layer_device),
                        )
                    hidden = layer(
                        _on_device(hidden, layer_device),
                        _on_device(query_positions, layer_device),
                        accepted=accepted,
                    )
                collapsed = draft.mhc_contract(
                    _on_device(hidden, _module_device(draft.mhc_contract))
                )
                normalized = draft.final_layernorm(
                    _on_device(collapsed, _module_device(draft.final_layernorm))
                )
                head_device = _module_device(self.lm_head)
                raw = self.lm_head.raw_logits(_on_device(normalized, head_device))
                markov_device = _module_device(draft.markov_head)
                previous = tokens[0:1]
                marks = []
                block_logits = []
                block_ids = []
                for position in range(block):
                    mark = draft.markov_head.embed(previous, markov_device)
                    marks.append(mark[0])
                    bias = draft.markov_head.bias(previous, markov_device)
                    scores = raw[0, position : position + 1].float().to(head_device) + bias.to(head_device)
                    scores = multimax(
                        scores, self.lm_head.multimax_ranges, self.lm_head.multimax_ts
                    )
                    if temperature > 0:
                        chosen = torch.multinomial(
                            (scores[0] / temperature).softmax(-1), 1
                        ).long()
                    else:
                        chosen = scores[0].argmax(dim=-1, keepdim=True).long()
                    block_ids.append(chosen[0])
                    block_logits.append(scores[0])
                    previous = chosen
                marks_tensor = torch.stack(marks, dim=0)
                confidence_device = _module_device(draft.confidence_head)
                confidence_input = torch.cat(
                    (
                        collapsed[0].to(confidence_device).float(),
                        marks_tensor.to(confidence_device).float(),
                    ),
                    dim=-1,
                )
                confidence = torch.sigmoid(
                    draft.confidence_head(confidence_input).float()
                )
                state.context = context
                state.context_positions = context_positions
                state.pending_ids = torch.stack(block_ids).to(device)
                state.pending_logits = torch.stack(block_logits).float().to(device)
                state.pending_confidence = confidence.to(device)
                state.pending_queries = block
                state.pending_accepted = [0]
                outputs.append(
                    (
                        torch.stack(block_ids).to(device),
                        torch.stack(block_logits).float().to(device),
                        confidence.to(device),
                    )
                )
            ids = torch.stack([output[0] for output in outputs], dim=0)
            logits = torch.stack([output[1] for output in outputs], dim=0)
            confidence = torch.stack([output[2] for output in outputs], dim=0)
            return ids, logits, confidence
        except Exception:
            cache.restore(snapshot)
            raise


class StandaloneErnie5_5(ErnieBackbone, nn.Module, metaclass=StandaloneConfigBoundary):
    def __init__(self, config):
        super().__init__()
        from types import SimpleNamespace

        values = dict(config)
        # The standalone boundary normalizes checkpoint geometry into its
        # runtime vocabulary.  Re-express the four renamed dimensions for the
        # checkpoint-facing runtime fields used by the decoder.
        aliases = (
            ("attention_heads", "num_attention_heads"),
            ("key_value_heads", "num_key_value_heads"),
            ("experts_per_token", "num_experts_per_tok"),
            ("layers_hidden", "num_hidden_layers"),
            ("vocab", "vocab_size"),
        )
        for normalized, legacy in aliases:
            if normalized in values and legacy not in values:
                values[legacy] = values[normalized]
        defaults = dict(
            dtype="bfloat16",
            rms_norm_eps=1e-6,
            activation_situ_beta=4.0,
            activation_situ_linear_beta=25.0,
            first_k_dense_replace=1,
            hc_mult=4,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
            sliding_window=128,
            dspark_target_layer_ids=(),
            dspark_block_size=0,
            dspark_noise_token_id=0,
            dspark_markov_rank=256,
            dspark_n_routed_experts=0,
            dspark_num_experts_per_tok=0,
            rope_theta=8000000.0,
            compress_rope_theta=160000.0,
            rope_yarn_factor=16.0,
            rope_yarn_beta_fast=32.0,
            rope_yarn_beta_slow=1.0,
            rope_yarn_original_max_position_embeddings=65536.0,
        )
        for key, value in defaults.items():
            values.setdefault(key, value)
        if isinstance(values.get("dtype"), str):
            values["dtype"] = torch.bfloat16
        values.setdefault("vocab_size", values.get("vocab", 0))
        self.config = SimpleNamespace(**values)
        self.init_backbone(self.config)
