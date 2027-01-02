# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Collective decoder inference. A model instance belongs to exactly one rank."""

import math

import torch
import torch.distributed as dist

from .topology import ParallelContext


class DistributedInference:
    """Partition a native model in place. Call public batch operations on all ranks.

    Each rank supplies the same unpadded batch. Only the local replica's rows
    are evaluated. For asynchronous admissions use DistributedScheduler instead.
    """

    def __init__(self, model, context: ParallelContext, *, optimization=None, activation_dtype=None):
        from .pipeline import PipelineStage
        from .tensor import apply_tensor, validate_tensor

        if getattr(model, "parallel_context", None) is not None:
            raise ValueError("Model already belongs to a distributed inference context")
        model.eval()
        validate_tensor(model, context)
        self.context = context
        self.model = model
        self.stage = PipelineStage(model, context, activation_dtype=activation_dtype)
        apply_tensor(model, context)
        first = next(model.parameters(), None)
        if first is not None and not first.is_meta and first.device != context.device:
            model.to(context.device)
        model.parallel_context = context
        self._owns_context = False
        self._closed = False
        if optimization is not None:
            from .optimization import configure_stage

            configure_stage(self.stage, optimization, context)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if not self._closed and self._owns_context:
            self.context.close()
        self._closed = True

    def _batch(self, input_ids):
        if self._closed:
            raise RuntimeError("Distributed inference context is closed")
        if input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.long, torch.int):
            raise ValueError("Expected a nonempty [batch, sequence] integer tensor")
        t = self.context.topology
        return input_ids[t.dp_rank::t.dp_size].to(self.context.device, dtype=torch.long).contiguous()

    def _collect_rows(self, local, rows):
        """Undo strided routing. Only the final result crosses replica boundaries."""
        ctx = self.context
        size = ctx.topology.dp_size
        if size == 1:
            return local
        width = (rows + size - 1) // size
        if local.shape[0] < width:
            padded = local.new_zeros((width, *local.shape[1:]))
            padded[:local.shape[0]].copy_(local)
            local = padded
        gathered = torch.empty((size * width, *local.shape[1:]), dtype=local.dtype, device=ctx.device)
        dist.all_gather_into_tensor(gathered, local.contiguous(), group=ctx.dp_group)
        return gathered.unflatten(0, (size, width)).transpose(0, 1).flatten(0, 1)[:rows]

    @torch.inference_mode()
    def local_forward(self, input_ids, *, cache=None, attention_mask=None, position_ids=None):
        if self._closed:
            raise RuntimeError("Distributed inference context is closed")
        return self.stage.forward(input_ids, cache=cache, attention_mask=attention_mask, position_ids=position_ids)

    @torch.inference_mode()
    def forward(self, input_ids):
        """Return last-token logits in float32 on all ranks, including idle replicas."""
        ctx = self.context
        local = self._batch(input_ids)
        vocab = self.model.config.get_text_config().vocab_size
        logits = torch.empty((len(local), 1, vocab), device=ctx.device, dtype=torch.float32)
        if len(local):
            output, _ = self.local_forward(local)
            if ctx.topology.rank == ctx.sampling_rank:
                logits.copy_(output[:, -1:, :vocab])
            if ctx.replica_group is not None:
                dist.broadcast(logits, src=ctx.sampling_rank, group=ctx.replica_group)
        return self._collect_rows(logits, len(input_ids))

    @torch.inference_mode()
    def sample(self, logits, *, batch_size, temperature=0.0, generators=None):
        ctx = self.context
        if ctx.topology.rank == ctx.sampling_rank:
            scores = logits[:, -1, :self.model.config.get_text_config().vocab_size]
            if temperature == 0:
                tokens = scores.argmax(-1, keepdim=True)
            else:
                probabilities = (scores.float() / temperature).softmax(-1)
                tokens = torch.stack([
                    torch.multinomial(row, 1, generator=gen)
                    for row, gen in zip(probabilities, generators, strict=True)
                ])
        else:
            tokens = torch.empty((batch_size, 1), dtype=torch.long, device=ctx.device)
        if ctx.replica_group is not None:
            dist.broadcast(tokens, src=ctx.sampling_rank, group=ctx.replica_group)
        return tokens

    @torch.inference_mode()
    def generate(self, input_ids, *, max_new_tokens, temperature=0.0, seed=0, eos_token_id=None, pad_token_id=None):
        """Generate a fixed-width batch. Optional EOS pads the remaining slots."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        local = self._batch(input_ids)
        t = self.context.topology
        rows, width = local.shape
        result = local.new_empty((rows, width + max_new_tokens))
        result[:, :width] = local
        if rows and max_new_tokens:
            generators = None
            if temperature:
                generators = [
                    torch.Generator(device=local.device).manual_seed(seed + index)
                    for index in range(t.dp_rank, len(input_ids), t.dp_size)
                ]
            if eos_token_id is not None:
                finished = torch.zeros((rows, 1), dtype=torch.bool, device=local.device)
                if pad_token_id is None:
                    pad_token_id = eos_token_id
            cache = None
            for step in range(max_new_tokens):
                logits, cache = self.local_forward(local, cache=cache)
                local = self.sample(logits, batch_size=rows, temperature=temperature, generators=generators)
                if eos_token_id is not None:
                    local.masked_fill_(finished, pad_token_id)
                    finished |= local == eos_token_id
                result[:, width + step:width + step + 1] = local
        return self._collect_rows(result, len(input_ids))
