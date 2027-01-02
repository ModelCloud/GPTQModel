# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Multi-stream stages with replicated recurrent mixers and whole routed experts."""

import torch
import torch.distributed as dist
from torch import nn

from .pipeline import stage_layers
from .plan import ProjectionSlice, ResolvedParallelPlan


def residual_plan(model, topology):
    decoder = model.base_model
    local = stage_layers(len(decoder.layers), topology.pp_size, topology.pp_rank)
    heads, slices = [], []
    size = topology.tp_size
    for index in local:
        block = decoder.layers[index]
        heads.append(model.config.num_key_value_heads if hasattr(block, "self_attn") else 0)
        bank = block.mlp.experts
        if bank.num_experts % size:
            raise ValueError("Whole experts must divide evenly over tensor ranks")
        if size > 1:
            width = bank.num_experts // size
            start = width * topology.tp_rank
            for field in ("gate_up_proj", "down"):
                slices.append(ProjectionSlice(f"model.layers.{index}.mlp.experts.{field}", 0, start, start + width))
    return ResolvedParallelPlan(topology, local, topology.pp_rank == 0,
                                topology.pp_rank == topology.pp_size - 1, tuple(heads), tuple(slices))


def _local_routes(start):
    def remap(bank, args):
        x, ids, weights = args
        local = ids - start
        remote = (local < 0) | (local >= bank.num_experts)
        # The grouped and batched expert kernels reserve num_experts as a sentinel.
        return x, local.masked_fill(remote, bank.num_experts), weights
    return remap


class ResidualStage:
    def __init__(self, model, context, plan, activation_dtype):
        self.context = context
        self.model = model
        self.decoder = model.base_model
        self.layer_range = plan.layer_range
        self.first, self.last = plan.owns_embedding, plan.owns_head
        self.activation_dtype = activation_dtype or model.dtype
        self.streams = model.residual_streams
        self.hidden_size = self.streams * model.config.hidden_size
        if self.activation_dtype != model.dtype:
            raise ValueError("Residual stream transport must preserve the model dtype")
        if plan.projections:
            model.set_experts_implementation("grouped_mm")
        if not self.first:
            self.decoder.token_embedding = None
        if not self.last:
            self.decoder.hyper_connection_mixer = None
            model.lm_head = None
        for i in range(len(self.decoder.layers)):
            if i not in self.layer_range:
                self.decoder.layers[i] = nn.Identity()
        for part in plan.projections:
            path, field = part.path.rsplit(".", 1)
            bank = model.get_submodule(path)
            weight = getattr(bank, field)
            shard = weight[part.start:part.stop].detach().clone()
            setattr(bank, field, nn.Parameter(shard, requires_grad=False))
            if field == "down":
                bank.num_experts = len(shard)
                bank._is_expert_parallel = True
                bank.routed_output_group = context.tp_group
                bank.register_forward_pre_hook(_local_routes(part.start))

    @torch.inference_mode()
    def forward(self, input_ids, *, cache=None, attention_mask=None, position_ids=None):
        if self.first and self.last:
            out = self.model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1,
                             attention_mask=attention_mask, position_ids=position_ids)
            return out.logits, out.cache
        if attention_mask is not None or position_ids is not None:
            raise ValueError("Multi-stream pipeline requires contiguous unpadded inputs")
        ctx = self.context
        batch, length = input_ids.shape
        if cache is None:
            cache = self.model.residual_cache(config=self.model.config)
        seen = cache.get_seq_length(self.layer_range.start)
        if self.first:
            hidden = self.decoder.token_embedding(input_ids).repeat(1, 1, self.streams)
        else:
            hidden = torch.empty((batch, length, self.hidden_size), device=ctx.device, dtype=self.activation_dtype)
            dist.recv(hidden, src=ctx.prev_rank, group=ctx.pp_group)
        positions = torch.arange(seen, seen + length, device=ctx.device).expand(3, batch, length)
        phases = self.decoder.rotary_emb(hidden, positions)
        valid = torch.ones((batch, seen + length), device=ctx.device, dtype=torch.bool)
        for index in self.layer_range:
            hidden = self.decoder.layers[index](
                hidden, position_embeddings=phases, compression_mask=valid, cache=cache, ple_input_ids=input_ids,
            )
        if not self.last:
            dist.send(hidden.contiguous(), dst=ctx.next_rank, group=ctx.pp_group)
            return None, cache
        return self.model.lm_head(self.decoder.hyper_connection_mixer(hidden)[:, -1:]), cache
