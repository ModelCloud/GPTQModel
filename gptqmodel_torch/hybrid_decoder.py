# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared direct cache and padding conventions for hybrid attention/SSM decoders."""

import torch

from .llama import _AppendCache, _StandaloneDecoder
from .mamba import _StateCache


class _HybridCache(_AppendCache, _StateCache):
    def __init__(self, windows):
        _AppendCache.__init__(self, windows)
        _StateCache.__init__(self)

    def get_seq_length(self, layer_idx=None):
        return _AppendCache.get_seq_length(self, layer_idx)

    def has_previous_state(self, layer_idx, state_idx=0):
        return state_idx == 0 and layer_idx in self.recurrent

class SequentialHybridLayer(torch.nn.Module):
    is_attention: bool

    def forward(self, x, rotations, mask, recurrent_mask, cache):
        h = self.input_layernorm(x)
        if self.is_attention:
            x = x + self.self_attn(h, rotations, mask, cache)
        else:
            x = x + self.mamba(h, recurrent_mask, cache)
        return x + self.mlp(self.pre_ff_layernorm(x))


class HybridDecoder(_StandaloneDecoder):
    cache_class = _HybridCache
    dispatch_model_masks = True
    final_norm_name = "final_layernorm"
    mask_single_recurrent_token = False

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        **layer_inputs,
    ):
        if use_cache and cache is None:
            cache = self.cache_class(self.layer_windows)
        return super().forward(
            input_ids,
            position_ids,
            attention_mask,
            cache,
            use_cache,
            inputs_embeds=inputs_embeds,
            padding=attention_mask,
            **layer_inputs,
        )

    def layer_context(self, x, rotations):
        return rotations

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        return layer(x, context, mask, recurrent_mask, cache)

    def finish_layers(self, x, context):
        return x

    def run_layers(self, x, input_ids, rotations, masks, cache, *, padding=None, **layer_options):
        recurrent_mask = None
        if isinstance(padding, dict):
            padding = padding.get("linear_attention")
        if isinstance(padding, torch.Tensor) and padding.ndim == 2 and (x.size(1) > 1 or self.mask_single_recurrent_token):
            recurrent_mask = padding[:, -x.size(1) :, None].to(x.dtype)
        start = cache.get_seq_length() if isinstance(cache, _HybridCache) else None
        context = self.layer_context(x, rotations, **layer_options)
        for layer, window in zip(self.text_backbone.layers, self.layer_windows, strict=True):
            x = self.run_layer(layer, x, context, masks[window], recurrent_mask, cache)
        if start is not None:
            # Sequential hybrids may have a recurrent layer at index zero, or no attention layers.
            cache.seen = start + x.size(1)
        return self.finish_layers(x, context)
