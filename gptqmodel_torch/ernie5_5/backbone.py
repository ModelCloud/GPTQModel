# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 5.5 backbone, draft bundle, and cache transitions."""

import copy
import math
from dataclasses import dataclass, field

import torch
from torch import nn

from .attention import ErnieCache, ErnieDraftAttention, ErnieHcaAttention, ErnieMlaAttention
from .layers import (
    ErnieDenseMLP,
    ErnieHyperConnection,
    ErnieLatentMoE,
    ErnieMHCCollapse,
    ErnieOutputHead,
    ErniePackedLinear,
    ErnieRMSNorm,
    multimax,
)


class ErnieDecoderLayer(nn.Module):
    def __init__(self, config, dtype, layer_id, ratio):
        super().__init__()
        self.input_layernorm = ErnieRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.post_attention_layernorm = ErnieRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.attn_hc = ErnieHyperConnection(
            config.hc_mult,
            config.hidden_size,
            config.rms_norm_eps,
            config.hc_eps,
            config.hc_sinkhorn_iters,
        )
        self.ffn_hc = ErnieHyperConnection(
            config.hc_mult,
            config.hidden_size,
            config.rms_norm_eps,
            config.hc_eps,
            config.hc_sinkhorn_iters,
        )
        self.self_attn = (
            ErnieMlaAttention(config, dtype) if ratio == -2 else ErnieHcaAttention(config, dtype)
        )
        if layer_id < config.first_k_dense_replace:
            self.mlp = ErnieDenseMLP(
                config.hidden_size,
                config.intermediate_size,
                config.activation_situ_beta,
                config.activation_situ_linear_beta,
            )
        else:
            self.mlp = ErnieLatentMoE(config, dtype)

    def forward(self, hidden, positions, state):
        pre, post, comb = self.attn_hc.mix(hidden)
        attn_input = self.input_layernorm(self.attn_hc.combine(hidden, pre))
        branch = self.self_attn(attn_input, positions, state)
        hidden = self.attn_hc.expand(branch, hidden, post, comb)
        pre, post, comb = self.ffn_hc.mix(hidden)
        ffn_input = self.post_attention_layernorm(self.ffn_hc.combine(hidden, pre))
        branch = self.mlp(ffn_input)
        return self.ffn_hc.expand(branch, hidden, post, comb)


class ErnieDraftLayer(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.input_layernorm = ErnieRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.post_attention_layernorm = ErnieRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.attn_hc = ErnieHyperConnection(
            config.hc_mult,
            config.hidden_size,
            config.rms_norm_eps,
            config.hc_eps,
            config.hc_sinkhorn_iters,
        )
        self.ffn_hc = ErnieHyperConnection(
            config.hc_mult,
            config.hidden_size,
            config.rms_norm_eps,
            config.hc_eps,
            config.hc_sinkhorn_iters,
        )
        self.self_attn = ErnieDraftAttention(config, dtype)
        self.mlp = ErnieLatentMoE(config, dtype)

    def forward_block(self, hidden, positions, context):
        pre, post, comb = self.attn_hc.mix(hidden)
        attn_input = self.input_layernorm(self.attn_hc.combine(hidden, pre))
        branch, kv = self.self_attn.forward_block(attn_input, positions, context)
        hidden = self.attn_hc.expand(branch, hidden, post, comb)
        pre, post, comb = self.ffn_hc.mix(hidden)
        ffn_input = self.post_attention_layernorm(self.ffn_hc.combine(hidden, pre))
        branch = self.mlp(ffn_input)
        return self.ffn_hc.expand(branch, hidden, post, comb), kv


class ErnieDraftMarkovHead(nn.Module):
    def __init__(self, vocab, rank, dtype):
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab, rank, dtype=dtype)
        self.markov_w2 = nn.Linear(rank, vocab, bias=False, dtype=dtype)


class ErnieDraftConfidenceHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width, 1, bias=False, dtype=torch.float32)


class ErnieDraftModel(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        draft = copy.copy(config)
        draft.experts = config.dspark_n_routed_experts or config.experts
        draft.experts_per_token = config.dspark_num_experts_per_tok or config.experts_per_token
        self.draft = draft
        self.feature_projection = ErniePackedLinear(
            config.hidden_size * len(config.dspark_target_layer_ids),
            config.hidden_size,
        )
        self.feature_norm = ErnieRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.layers = nn.ModuleList(
            ErnieDraftLayer(draft, dtype) for _ in range(len(config.dspark_target_layer_ids))
        )
        self.mhc_contract = ErnieMHCCollapse(
            config.hc_mult,
            config.hidden_size,
            config.rms_norm_eps,
            config.hc_eps,
        )
        self.norm = ErnieRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.markov_head = ErnieDraftMarkovHead(config.vocab_size, config.dspark_markov_rank, dtype)
        self.confidence_head = ErnieDraftConfidenceHead(config.hidden_size + config.dspark_markov_rank)

    def project_features(self, features):
        return self.feature_norm(self.feature_projection(features))

    def forward_block(self, inputs_embeds, positions, contexts):
        streams = inputs_embeds.unsqueeze(-2).expand(-1, self.draft.hc_mult, -1).contiguous()
        kvs = []
        for layer, context in zip(self.layers, contexts, strict=True):
            streams, kv = layer.forward_block(streams, positions, context)
            kvs.append(kv)
        collapsed = self.mhc_contract(streams)
        return collapsed, self.norm(collapsed), kvs


@dataclass
class DraftRowState:
    context: list = field(default_factory=list)
    pending: list | None = None
    length: int = 0
    accepted: int = 0


class ErnieDraftCache:
    def __init__(self, layers=0, window=128):
        if window < 1:
            raise ValueError("ERNIE draft cache window must be positive")
        self.layers = layers
        self.window = window
        self.rows: list[DraftRowState] = []

    def resize(self, batch_size):
        if batch_size < 1:
            raise ValueError("ERNIE draft cache batch size must be positive")
        if self.rows and len(self.rows) != batch_size:
            raise ValueError("ERNIE draft cache batch size differs from the input")
        while len(self.rows) < batch_size:
            self.rows.append(DraftRowState(context=[torch.empty(0)] * self.layers))

    def snapshot(self):
        return copy.deepcopy(self.rows)

    def restore(self, snapshot):
        self.rows = copy.deepcopy(snapshot)

    def commit(self, accepted):
        if len(accepted) != len(self.rows):
            raise ValueError("ERNIE draft acceptance lengths must match the batch")
        for row, count in zip(self.rows, accepted, strict=True):
            if row.pending is None:
                raise ValueError("ERNIE draft cache has no pending draft block")
            width = row.pending[0].shape[0]
            if count < 0 or count > width:
                raise ValueError("ERNIE draft acceptance count is out of range")
        for row, count in zip(self.rows, accepted, strict=True):
            row.accepted = count
            row.pending = None

    def discard(self):
        for row in self.rows:
            row.pending = None
            row.accepted = 0

    def rollback(self, lengths):
        if len(lengths) != len(self.rows):
            raise ValueError("ERNIE draft rollback lengths must match the batch")
        snapshot = self.snapshot()
        try:
            for row, target in zip(self.rows, lengths, strict=True):
                if target < 0 or target > row.length:
                    raise ValueError("ERNIE draft rollback target is outside the cached prefix")
                stored = row.context[0].shape[0] if row.context else 0
                start = row.length - stored
                if target < start:
                    raise ValueError("ERNIE draft rollback leaves the retained window")
            for row, target in zip(self.rows, lengths, strict=True):
                stored = row.context[0].shape[0] if row.context else 0
                start = row.length - stored
                keep = target - start
                row.context = [
                    ctx[:keep].clone() if keep else ctx[:0].clone()
                    for ctx in row.context
                ]
                row.length = target
                row.pending = None
                row.accepted = 0
        except Exception:
            self.restore(snapshot)
            raise

    def reorder_cache(self, beam_idx):
        if beam_idx.ndim != 1 or beam_idx.numel() != len(self.rows):
            raise ValueError("ERNIE draft beam index must match the cache batch")
        if any(index < 0 or index >= len(self.rows) for index in beam_idx.tolist()):
            raise ValueError("ERNIE draft beam index is out of range")
        self.rows = [copy.deepcopy(self.rows[int(index)]) for index in beam_idx.tolist()]

    def crop(self, tokens_to_remove):
        if tokens_to_remove < 0:
            raise ValueError("ERNIE draft crop count cannot be negative")
        self.rollback([max(0, row.length - tokens_to_remove) for row in self.rows])


class ErnieBackbone:
    def init_backbone(self, config, *, dtype=None):
        dtype = dtype or config.dtype or torch.bfloat16
        ratios = tuple(config.compress_ratios)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList(
            ErnieDecoderLayer(config, dtype, index, ratio)
            for index, ratio in enumerate(ratios)
        )
        self.mhc_contract = ErnieMHCCollapse(
            config.hc_mult,
            config.hidden_size,
            config.rms_norm_eps,
            config.hc_eps,
        )
        self.norm = ErnieRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.head = ErnieOutputHead(config.hidden_size, config.vocab_size, dtype)
        self.mtp = None
        if config.dspark_target_layer_ids:
            self.mtp = ErnieDraftModel(config, dtype)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    @property
    def device(self):
        return self.embed.weight.device

    @property
    def dtype(self):
        return self.embed.weight.dtype

    def _row_positions(self, attention_mask, batch, length, cache):
        if attention_mask is None:
            positions = [
                torch.arange(cache.rows[index].length, cache.rows[index].length + length, device=self.device)
                for index in range(batch)
            ]
            return positions, None
        mask = attention_mask
        if mask.ndim != 2 or mask.shape[0] != batch or mask.shape[1] < length:
            raise ValueError("ERNIE attention_mask must cover every batch row and input token")
        mask = mask[:, -length:].bool().to(self.device)
        positions = []
        for index in range(batch):
            active = mask[index].nonzero(as_tuple=False).flatten()
            positions.append(
                torch.arange(cache.rows[index].length, cache.rows[index].length + active.numel(), device=self.device)
            )
        return positions, mask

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
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of input_ids and inputs_embeds")
        if input_ids is not None:
            hidden = self.embed(input_ids.to(self.device))
        else:
            hidden = inputs_embeds.to(self.embed.weight)
        batch, length, _ = hidden.shape
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if cache is None:
            active_cache = ErnieCache(self.config.compress_ratios, batch)
        else:
            if not isinstance(cache, ErnieCache):
                raise ValueError("ERNIE requires its own cache")
            cache.resize(batch)
            active_cache = cache
        if not use_cache and cache is not None:
            raise ValueError("ERNIE cache requires use_cache=True")
        if length == 0:
            raise ValueError("ERNIE input length must be positive")
        snapshot = active_cache.snapshot()
        try:
            positions, mask = self._row_positions(attention_mask, batch, length, active_cache)
            logits = hidden.new_zeros((batch, length, self.config.vocab_size), dtype=torch.float32)
            target_layers = tuple(self.config.dspark_target_layer_ids)
            features = (
                hidden.new_zeros((batch, length, self.config.hidden_size * len(target_layers)))
                if output_mtp_features and self.config.dspark_target_layer_ids
                else None
            )
            for row in range(batch):
                if mask is None:
                    active = torch.arange(length, device=self.device)
                else:
                    active = mask[row].nonzero(as_tuple=False).flatten()
                if active.numel() == 0:
                    continue
                row_positions = positions[row]
                streams = hidden[row, active].unsqueeze(-2).expand(-1, self.config.hc_mult, -1).contiguous()
                taps = {}
                for index, layer in enumerate(self.layers):
                    state = active_cache.rows[row].layers[index]
                    streams = layer(streams, row_positions, state)
                    if features is not None and index in target_layers:
                        taps[index] = streams.mean(dim=1).to(hidden.dtype)
                collapsed = self.mhc_contract(streams)
                if features is not None:
                    feature_row = torch.cat([taps[index] for index in target_layers], dim=-1)
                    features[row, active] = feature_row
                if logits_to_keep:
                    keep_start = max(0, length - logits_to_keep)
                    keep_mask = active >= keep_start
                    kept_active = active[keep_mask]
                    if kept_active.numel():
                        logits[row, kept_active] = self.head(self.norm(collapsed[keep_mask])).float()
                else:
                    logits[row, active] = self.head(self.norm(collapsed)).float()
                active_cache.rows[row].length = row_positions[-1].item() + 1
            if logits_to_keep:
                logits = logits[:, -logits_to_keep:]
                if features is not None:
                    features = features[:, -logits_to_keep:]
            return self.backbone_output(
                logits=logits,
                cache=active_cache if use_cache else None,
                mtp_features=features,
            )
        except Exception:
            active_cache.restore(snapshot)
            raise

    @torch.no_grad()
    def forward_spec(self, input_ids, main_hidden, start_pos=None, *, cache, temperature=0.0):
        if self.mtp is None:
            raise ValueError("ERNIE checkpoint has no bundled DSpark draft")
        if not isinstance(cache, ErnieDraftCache):
            raise ValueError("ERNIE draft execution requires ErnieDraftCache")
        if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("ERNIE draft temperature must be finite and nonnegative")
        if input_ids.ndim not in (1, 2):
            raise ValueError("ERNIE draft input_ids must be a token vector or query block")
        batch = input_ids.shape[0]
        block = self.config.dspark_block_size
        if input_ids.ndim == 1:
            anchors = input_ids
            noise = self.config.dspark_noise_token_id
            query_blocks = [
                torch.cat(
                    (
                        anchors[row].reshape(1),
                        torch.full((block - 1,), noise, dtype=anchors.dtype, device=anchors.device),
                    )
                )
                for row in range(batch)
            ]
        else:
            if input_ids.shape[1] != block:
                raise ValueError("ERNIE draft query block width must match dspark_block_size")
            query_blocks = [input_ids[row] for row in range(batch)]
        feature_width = self.config.hidden_size * len(self.config.dspark_target_layer_ids)
        if isinstance(main_hidden, torch.Tensor):
            if main_hidden.ndim != 3 or main_hidden.shape[0] != batch or main_hidden.shape[-1] != feature_width:
                raise ValueError("ERNIE draft features have the wrong batch or width")
            feature_rows = [main_hidden[row] for row in range(batch)]
        elif isinstance(main_hidden, (list, tuple)) and len(main_hidden) == batch:
            feature_rows = list(main_hidden)
            if any(row.ndim != 2 or row.shape[-1] != feature_width for row in feature_rows):
                raise ValueError("ERNIE draft feature rows must have shape (tokens, feature_width)")
        else:
            raise ValueError("ERNIE draft features must be a tensor or per-row sequence")
        cache.resize(batch)
        snapshot = cache.snapshot()
        try:
            tokens_out = []
            logits_out = []
            confidence_out = []
            for row_index in range(batch):
                state = cache.rows[row_index]
                if state.pending is not None:
                    raise ValueError("ERNIE draft cache has an uncommitted pending block")
                features = feature_rows[row_index].to(self.device)
                if start_pos is None:
                    row_start = state.length
                elif isinstance(start_pos, (list, tuple)):
                    if len(start_pos) != batch:
                        raise ValueError("ERNIE draft start positions must match the batch")
                    row_start = int(start_pos[row_index])
                else:
                    row_start = int(start_pos)
                if row_start != state.length:
                    raise ValueError("ERNIE draft context must extend the cached prefix")
                if len(state.context) != len(self.mtp.layers):
                    state.context = [torch.empty(0)] * len(self.mtp.layers)
                count = features.shape[0]
                if count:
                    projected = self.mtp.project_features(features)
                    context_positions = torch.arange(row_start, row_start + count, device=self.device)
                    for index, layer in enumerate(self.mtp.layers):
                        kv = layer.self_attn.context_kv(projected, context_positions)
                        merged = (
                            torch.cat((state.context[index], kv), dim=0)
                            if state.context[index].numel()
                            else kv
                        )
                        if merged.shape[0] > cache.window:
                            merged = merged[-cache.window :]
                        state.context[index] = merged.clone()
                    state.length += count
                query_tokens = query_blocks[row_index].to(self.device)
                query_positions = torch.arange(state.length, state.length + block, device=self.device)
                embeds = self.embed(query_tokens)
                collapsed, normed, kvs = self.mtp.forward_block(embeds, query_positions, state.context)
                base_logits = self.head.raw_logits(normed)
                previous = query_tokens[0]
                sampled = []
                step_logits = []
                confidences = []
                for step in range(block):
                    markov = self.mtp.markov_head.markov_w1(previous.reshape(1))
                    bias = self.mtp.markov_head.markov_w2(
                        markov.to(self.mtp.markov_head.markov_w2.weight.dtype),
                    ).float().to(base_logits.dtype)
                    scores = multimax(
                        base_logits[step : step + 1] + bias,
                        self.head.multimax_ranges,
                        self.head.multimax_ts,
                    )[0]
                    confidence = torch.sigmoid(
                        self.mtp.confidence_head.projection(
                            torch.cat((collapsed[step].float(), markov[0].float()), dim=-1)
                        )
                    )[0]
                    if temperature > 0:
                        next_token = torch.multinomial((scores.float() / temperature).softmax(-1), 1)[0]
                    else:
                        next_token = scores.argmax()
                    sampled.append(next_token)
                    step_logits.append(scores)
                    confidences.append(confidence)
                    previous = next_token
                state.pending = [kv.clone() for kv in kvs]
                state.accepted = 0
                tokens_out.append(torch.stack(sampled))
                logits_out.append(torch.stack(step_logits))
                confidence_out.append(torch.stack(confidences))
            return torch.stack(tokens_out), torch.stack(logits_out), torch.stack(confidence_out)
        except Exception:
            cache.restore(snapshot)
            raise

