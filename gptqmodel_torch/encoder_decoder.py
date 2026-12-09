# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Request-owned encoder outputs and cross-attention KV for continuous decoding."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
from torch.utils._pytree import tree_leaves, tree_map


class _CrossLayer(NamedTuple):
    keys: torch.Tensor
    values: torch.Tensor


class _CrossAttentionCache:
    """Encoder K/V projections are written once per decoder layer."""

    def __init__(self):
        self.layers = {}
        self.is_updated = {}

    def update(self, key, value, layer_idx, *args, **kwargs):
        self.layers[layer_idx] = _CrossLayer(key, value)
        return key, value


class _EncoderDecoderCache:
    """Join a step's self-attention pages to the request's persistent encoder KV."""

    def __init__(self, self_attention_cache, cross_attention_cache):
        self.self_attention_cache = self_attention_cache
        self.cross_attention_cache = cross_attention_cache
        self.is_updated = cross_attention_cache.is_updated

    def __getattr__(self, name):
        return getattr(self.self_attention_cache, name)

    def get_seq_length(self, layer_idx=0):
        return self.self_attention_cache.get_seq_length(layer_idx)

    def get_query_offset(self, layer_idx=0):
        return self.self_attention_cache.get_query_offset(layer_idx)

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.self_attention_cache.get_mask_sizes(query_length, layer_idx)


@dataclass
class _EncoderContext:
    encoder_inputs: dict
    encoder_outputs: object = None
    source_attention_mask: torch.Tensor | None = None
    decoder_prompt_mask: torch.Tensor | None = None
    ready: tuple = ()
    position: int = 0
    cross_attention_cache: _CrossAttentionCache = field(default_factory=_CrossAttentionCache)


class EncoderDecoderAdapter:
    """Encode each source once, then run only the decoder on each scheduling step."""

    def __init__(self, model, device=None):
        self.model = model
        self.device = device

    def new_context(self, processor_inputs):
        if not isinstance(processor_inputs, Mapping):
            raise TypeError("processor_inputs must be a mapping of encoder input names to values")
        reserved = {"cache", "past_key_values", "cache_position", "use_cache", "return_dict", "labels"}
        conflicts = reserved.intersection(processor_inputs)
        if conflicts:
            raise ValueError(f"Dispatcher owns generation arguments {sorted(conflicts)}")
        inputs = tree_map(
            lambda value: value.detach().to(self.device, copy=True) if torch.is_tensor(value) else value,
            dict(processor_inputs),
        )
        devices = {v.device for v in tree_leaves(inputs) if torch.is_tensor(v) and v.is_cuda}
        ready = tuple(torch.cuda.current_stream(device).record_event() for device in devices)
        outputs = inputs.pop("encoder_outputs", None)
        inputs.pop("decoder_input_ids", None)  # The scheduler owns the decoder prompt.
        decoder_mask = inputs.pop("decoder_attention_mask", None)
        return _EncoderContext(inputs, outputs, inputs.get("attention_mask"), decoder_mask, ready=ready)

    def decoder_step_kwargs(self, input_ids, attention_mask):
        return {}

    @torch.no_grad()
    def forward_step(self, *, input_ids, attention_mask, cache, context, position):
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or position != context.position:
            raise ValueError("An encoder-decoder step must continue one request at its current token position")
        device = self.device if self.device is not None else input_ids.device
        if context.ready:
            for event in context.ready:
                torch.cuda.current_stream(event.device).wait_event(event)
            owned = (context.encoder_inputs, context.encoder_outputs, context.decoder_prompt_mask)
            for value in tree_leaves(owned):
                if torch.is_tensor(value) and value.is_cuda:
                    value.record_stream(torch.cuda.current_stream(value.device))
            context.ready = ()
        if context.encoder_inputs:
            encoder_inputs = {
                name: value.to(device) if torch.is_tensor(value) else value
                for name, value in context.encoder_inputs.items()
            }
            context.source_attention_mask = encoder_inputs.get("attention_mask")
            if context.encoder_outputs is None:
                context.encoder_outputs = self.model.get_encoder()(**encoder_inputs, return_dict=True)
            context.encoder_inputs = {}  # Release the source features after the encoder pass.
        if context.encoder_outputs is None:
            raise ValueError("Encoder-decoder generation requires source inputs or encoder_outputs")

        if context.decoder_prompt_mask is not None:
            # The scheduler supplies a 2D mask including prior decoder tokens.
            # Preserve padding in a caller-supplied decoder prefix during later steps.
            prompt_mask = context.decoder_prompt_mask.to(input_ids.device)
            if attention_mask is None:
                attention_mask = input_ids.new_ones((input_ids.size(0), position + input_ids.size(1)))
            width = min(prompt_mask.size(-1), attention_mask.size(-1))
            attention_mask = attention_mask.clone()
            attention_mask[:, :width] *= prompt_mask[:, :width].to(attention_mask.dtype)

        output = self.model(
            encoder_outputs=context.encoder_outputs,
            attention_mask=context.source_attention_mask,
            decoder_input_ids=input_ids,
            decoder_attention_mask=attention_mask,
            cache=_EncoderDecoderCache(cache, context.cross_attention_cache),
            use_cache=True,
            return_dict=True,
            **self.decoder_step_kwargs(input_ids, attention_mask),
        )
        context.position += input_ids.size(1)
        return output.logits[:, -1, :]
