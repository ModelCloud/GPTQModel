# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ordered pipeline stages for token decoders with a single hidden-state boundary."""

from types import SimpleNamespace

import torch
import torch.distributed as dist

from ..models.ports.runtime.cache import DynamicCache, resolve_layer_cache_traits
from ..models.ports.runtime.distributed_pipeline import PipelineIdentityLayer


def stage_layers(depth: int, stages: int, rank: int) -> range:
    """Return contiguous global layer IDs, assigning remainder layers to earlier stages."""
    if not 0 <= rank < stages <= depth:
        raise ValueError("Pipeline requires at least one decoder layer per stage and a valid rank")
    width, extra = divmod(depth, stages)
    start = rank * width + min(rank, extra)
    return range(start, start + width + int(rank < extra))


class StageCache(DynamicCache):
    """Local mask and position queries use local indices. Attention writes use global IDs."""

    def __init__(self, config, layer_range):
        super().__init__(config=config)
        self.layer_range = layer_range
        self.layers = self.layers[layer_range.start:layer_range.stop]

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx not in self.layer_range:
            raise ValueError(f"Layer {layer_idx} belongs to another pipeline stage")
        return super().update(key_states, value_states, layer_idx - self.layer_range.start, *args, **kwargs)


class PipelineStage:
    """Destructively partition a native decoder before applying rank-local tensor sharding.

    All ranks must submit matching batch shapes and metadata in the same order.
    The first stage owns token lookup. Only the last stage projects logits. Tied
    endpoints keep their respective local copies of the original shared weight.
    """

    def __init__(self, model, context, *, activation_dtype=None):
        topology = context.topology
        self.context = context
        self.model = model
        self.decoder = model.base_model
        self.first = topology.pp_rank == 0
        self.last = topology.pp_rank == topology.pp_size - 1
        self.activation_dtype = activation_dtype or model.dtype
        if not self.activation_dtype.is_floating_point:
            raise ValueError("Pipeline activations require a floating-point dtype")
        layers = self.decoder.layers
        self.layer_range = stage_layers(len(layers), topology.pp_size, topology.pp_rank)
        self.hidden_size = self.decoder.config.hidden_size
        if topology.pp_size == 1:
            return
        traits = resolve_layer_cache_traits(self.decoder.config)
        if len(traits) != len(layers) or any(
            t.reuse_from is not None or t.storage not in ("full_attention", "sliding_attention")
            for t in traits
        ):
            raise ValueError("Pipeline requires independent full or sliding attention per layer")
        if not model.forward_traits.inputs_embeds or not model.forward_traits.logits_to_keep:
            raise ValueError("Pipeline requires embedding inputs and last-token projection")
        norm = getattr(model, "decoder_final_norm", "norm")
        if not hasattr(self.decoder, norm) or model.get_output_embeddings() is None:
            raise ValueError("Pipeline requires a decoder norm and language model head")
        if not self.first:
            model.set_input_embeddings(PipelineIdentityLayer())
        if not self.last:
            setattr(self.decoder, norm, PipelineIdentityLayer())
            model.set_output_embeddings(PipelineIdentityLayer())
        for idx in range(len(layers)):
            if idx not in self.layer_range:
                # Layer-specific mask selection runs before the block is invoked.
                # Retain the mask key without retaining any projection weights.
                identity = PipelineIdentityLayer()
                identity.mlp = None  # Nonlocal blocks have no resident experts.
                kind = getattr(getattr(layers[idx], "self_attn", None), "layer_type", None)
                if kind is not None:
                    identity.self_attn = SimpleNamespace(layer_type=kind)
                layers[idx] = identity
        if (aliases := getattr(model, "parameter_aliases", None)) is not None:
            aliases.restrict_to_stage(model)

    @torch.inference_mode()
    def forward(self, input_ids, *, cache=None, attention_mask=None, position_ids=None):
        if input_ids.ndim != 2:
            raise ValueError("Expected [batch, sequence] token IDs")
        ctx = self.context
        if ctx.topology.pp_size > 1:
            if cache is None:
                cache = StageCache(self.decoder.config, self.layer_range)
            elif getattr(cache, "layer_range", None) != self.layer_range:
                raise ValueError("Expected this pipeline stage's local cache")
        kwargs = {"cache": cache, "attention_mask": attention_mask, "position_ids": position_ids,
                  "use_cache": True, "return_dict": True}
        if self.first:
            kwargs["input_ids"] = input_ids
        else:
            hidden = torch.empty((*input_ids.shape, self.hidden_size), device=ctx.device, dtype=self.activation_dtype)
            dist.recv(hidden, src=ctx.prev_rank, group=ctx.pp_group)
            kwargs["inputs_embeds"] = hidden
        if self.last:
            output = self.model(**kwargs, logits_to_keep=1)
            return output.logits, output.cache
        output = self.decoder(**kwargs)
        hidden = output.last_hidden_state.to(dtype=self.activation_dtype).contiguous()
        dist.send(hidden, dst=ctx.next_rank, group=ctx.pp_group)
        return None, output.cache
