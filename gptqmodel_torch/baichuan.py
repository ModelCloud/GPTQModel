# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Baichuan 1/2 full-head causal decoders."""

from functools import partial
from types import SimpleNamespace

import torch

from .baichuan_layers import Attention, RMSNorm, attention_bias, document_mask, normalized_logits
from .dense_decoder_config import baichuan_config
from .llama import _Layer, _StandaloneDecoder, packed_linear


class _BaichuanAttention(Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(SimpleNamespace(**config), index, linear=partial(packed_linear, config, group_size=group))

    def forward(self, x, positions, mask, cache):
        # Layer-wise calibration replays unpadded full sequences directly.
        if mask is None:
            keep = document_mask(x, x.size(1), 0, None, False)
            heads = self.num_heads if self.config.position_embedding_type == "alibi" else None
            mask = attention_bias(x, keep, heads)
        output, _ = super().forward(
            x, attention_mask=mask, position_ids=positions, past_key_values=cache, rotary_seq_len=mask.size(-1)
        )
        return output


class _BaichuanLayer(_Layer):
    attention_class = _BaichuanAttention
    norm_class = RMSNorm


class StandaloneBaichuan(_StandaloneDecoder):
    family = "baichuan"
    layer_class = _BaichuanLayer
    norm_class = RMSNorm

    def __init__(self, config):
        super().__init__(baichuan_config(config))

    def project_logits(self, x):
        if self.config["normalize_lm_head"]:
            return normalized_logits(x, self.lm_head.weight)
        return super().project_logits(x)

    def rotary_embeddings(self, position_ids, dtype):
        return position_ids

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        # Preserve packed document IDs and query padding before the common decoder converts 2-D masks to booleans.
        if attention_mask is not None and attention_mask.ndim in (2, 3):
            x = input_ids if input_ids is not None else inputs_embeds
            if x is None:
                raise ValueError("Supply input_ids or inputs_embeds")
            offset = cache.get_seq_length() if cache is not None else 0
            attention_mask = document_mask(
                x, x.size(1), offset, attention_mask, self.config["position_embedding_type"] == "alibi"
            )
        return super().forward(input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds)

    def run_layers(self, x, input_ids, positions, masks, cache):
        mask = masks[None]
        if mask is None:
            offset = cache.get_seq_length() if cache is not None else 0
            keep = document_mask(x, x.size(1), offset, None, False)
        else:
            keep = mask if mask.dtype == torch.bool else mask == 0
        heads = self.config["num_attention_heads"] if self.config["position_embedding_type"] == "alibi" else None
        bias = attention_bias(x, keep, heads)
        return super().run_layers(x, input_ids, positions, {None: bias}, cache)

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        if self.config["position_embedding_type"] == "rope" and not self.config["normalize_lm_head"]:
            # The 7B v1 rotary extension depends on the physical cached request length.
            dispatch.model_masks = True
            dispatch.full_prefill = True
        return dispatch
