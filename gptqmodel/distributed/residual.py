# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Multi-stream stages with replicated recurrent mixers and whole routed experts."""

import torch
import torch.distributed as dist
from torch import nn

from .pipeline import stage_layers
from .plan import ProjectionSlice, ResolvedParallelPlan


def residual_plan(model, topology, layout):
    decoder = model.base_model
    local = stage_layers(len(decoder.layers), topology.pp_size, topology.pp_rank)
    heads, slices = [], []
    paths = {module: name for name, module in model.named_modules()}
    size = topology.tp_size
    for index in local:
        block = decoder.layers[index]
        partition = block.layer_partition
        heads.append(partition.kv_heads)
        if partition.expert_bank is None:
            continue
        bank = block.get_submodule(partition.expert_bank)
        if bank.num_experts % size:
            raise ValueError("Whole experts must divide evenly over tensor ranks")
        if size > 1:
            width = bank.num_experts // size
            start = width * topology.tp_rank
            for field in ("gate_up_proj", "down"):
                slices.append(ProjectionSlice(f"{paths[bank]}.{field}", 0, start, start + width))
    return ResolvedParallelPlan(topology, local, topology.pp_rank == 0,
                                topology.pp_rank == topology.pp_size - 1, tuple(heads), tuple(slices), layout)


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
        self.streams = plan.residual.streams
        self.layout = plan.residual
        self.hidden_size = self.streams * model.config.hidden_size
        if self.activation_dtype != model.dtype:
            raise ValueError("Residual stream transport must preserve the model dtype")
        if plan.projections:
            model.set_experts_implementation("grouped_mm")
        remove = [] if self.first else [self.layout.input_embedding]
        if not self.last:
            remove.extend(self.layout.output_modules)
        for path in remove:
            parent, _, field = path.rpartition(".")
            setattr(model.get_submodule(parent), field, None)
        for i in range(len(self.decoder.layers)):
            if i not in self.layer_range:
                self.decoder.layers[i] = nn.Identity()
        if context.topology.pp_size > 1:
            model.parameter_aliases.restrict_to_stage(model)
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
            cache = self.layout.cache_factory(config=self.model.config)
        if self.first:
            embedding = self.model.get_submodule(self.layout.input_embedding)
            hidden = embedding(input_ids).repeat(1, 1, self.streams)
        else:
            hidden = torch.empty((batch, length, self.hidden_size), device=ctx.device, dtype=self.activation_dtype)
            dist.recv(hidden, src=ctx.prev_rank, group=ctx.pp_group)
        hidden = self.layout.run_layers(self.decoder, self.layer_range, hidden, input_ids, cache)
        if not self.last:
            dist.send(hidden.contiguous(), dst=ctx.next_rank, group=ctx.pp_group)
            return None, cache
        return self.layout.project_logits(self.model, hidden), cache
