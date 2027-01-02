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

    def __init__(self, model, context: ParallelContext, *, optimization=None, activation_dtype=None, kv=None):
        from .pipeline import PipelineStage
        from .plan import resolve_inference_plan
        from .tensor import apply_tensor

        if getattr(model, "parallel_context", None) is not None:
            raise ValueError("Model already belongs to a distributed inference context")
        if kv is not None:
            from .sealed import normalize_cache

            kv = normalize_cache(kv)
        model.eval()
        self.plan = resolve_inference_plan(model, context.topology)
        self.context = context
        self.model = model
        if getattr(model, "residual_streams", None) is not None:
            from .residual import ResidualStage

            if kv is not None or optimization is not None:
                raise ValueError("Multi-stream inference requires native caching and eager execution")
            self.stage = ResidualStage(model, context, self.plan, activation_dtype)
        else:
            self.stage = PipelineStage(model, context, activation_dtype=activation_dtype)
            apply_tensor(model, context)
        first = next(model.parameters(), None)
        if first is not None and not first.is_meta and first.device != context.device:
            model.to(context.device)
        model.parallel_context = context
        self._owns_context = False
        self._closed = False
        self.kv = kv
        if optimization is not None:
            from .optimization import configure_stage

            configure_stage(self.stage, optimization, context)

    @classmethod
    def load(cls, src, *, distributed, dtype=None, backend=None, optimization=None, kv=None):
        """Collectively load a local checkpoint. Close the returned engine on every rank."""
        import json
        from pathlib import Path

        from ..dtypes import DtypeConfig
        from ..models.auto import GPTQModel
        from ..utils import BACKEND
        from ..utils.load_policy import PlacementConfig
        from .loader import load_distributed_checkpoint

        if kv is not None:
            from .sealed import normalize_cache

            kv = normalize_cache(kv)
        path = Path(src)
        root = path if path.is_dir() else path.parent
        metadata = json.loads((root / "config.json").read_text())
        packed = bool(metadata.get("quantization_config")) or (root / "quantize_config.json").is_file()
        ctx = ParallelContext.create(distributed)
        try:
            if metadata.get("checkpoint_layout") == "mlx_affine_bf16_text":
                from .qwen4_checkpoint import load_prepared_text

                if metadata.get("model_type") != "qwen4_moe_text" or packed:
                    raise ValueError("Expected prepared Qwen4 MoE text weights")
                if backend not in (None, BACKEND.AUTO) or dtype not in (None, torch.bfloat16) or kv or optimization:
                    raise ValueError("Prepared Qwen4 requires BF16, automatic backend, native cache and eager execution")
                engine = load_prepared_text(path, metadata, ctx)
            elif packed and backend == BACKEND.GPTQ_TORCH:
                from .packed_loader import load_packed_checkpoint

                engine = load_packed_checkpoint(path, ctx, dtype=dtype)
            elif packed:
                # Reuse validated packer/loader state. Quantized weights must initially
                # fit on each rank until local projections have been bound.
                wrapper = GPTQModel.load(
                    src, placement=PlacementConfig(device=ctx.device),
                    backend=BACKEND.AUTO if backend is None else backend,
                    dtypes=DtypeConfig(compute=dtype) if dtype is not None else None,
                )
                engine = cls(wrapper.model, ctx)
                engine.tokenizer = wrapper.tokenizer
            else:
                if backend not in (None, BACKEND.AUTO):
                    raise ValueError("Dense distributed loading requires the automatic backend")
                engine = load_distributed_checkpoint(path, ctx, dtype=dtype)
            engine._owns_context = True
            if optimization is not None:
                from .optimization import configure_stage

                configure_stage(engine.stage, optimization, ctx)
            engine.kv = kv
            return engine
        except BaseException:
            ctx.close()
            raise

    def rank_report(self):
        """Describe this rank without collectives. Count aliased model storage only once."""
        from itertools import chain

        storage = {}
        for tensor in chain(self.model.parameters(), self.model.buffers()):
            if not tensor.is_meta:
                data = tensor.untyped_storage()
                storage[tensor.device, data.data_ptr()] = data.nbytes()
        stage = self.stage
        itemsize = stage.activation_dtype.itemsize
        kv = sum(count * stage.decoder.layers[i].self_attn.head_dim
                 for i, count in zip(self.plan.layer_range, self.plan.kv_heads, strict=True) if count)
        return {
            "rank": self.plan.topology.rank,
            "device": str(self.context.device),
            "layers": tuple(self.plan.layer_range),
            "kv_heads": self.plan.kv_heads,
            "model_storage_bytes": sum(storage.values()),
            "dense_kv_bytes_per_token": 2 * kv * itemsize,
            "pipeline_send_bytes_per_token": 0 if stage.last else stage.hidden_size * itemsize,
        }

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
        if self.kv is not None:
            if attention_mask is not None or position_ids is not None:
                raise ValueError("Distributed SealKV requires unmasked contiguous inputs")
            if cache is None:
                from .sealed import stage_cache

                cache = stage_cache(self.stage, self.kv)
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
    def generate(self, input_ids, *, max_new_tokens, temperature=0.0, seed=0, eos_token_id=None,
                 pad_token_id=None, microbatch_size=None):
        """Generate a fixed-width batch. Optional EOS pads the remaining slots."""
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        local = self._batch(input_ids)
        t = self.context.topology
        rows, width = local.shape
        if microbatch_size is not None and (type(microbatch_size) is not int or microbatch_size < 1):
            raise ValueError("microbatch_size must be a positive integer")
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
            chunk = microbatch_size or rows
            caches = [None] * ((rows + chunk - 1) // chunk)
            for step in range(max_new_tokens):
                # Issue the next microbatch as soon as the downstream stage
                # accepts the preceding activations. Sample once after draining.
                outputs = []
                for i, batch in enumerate(local.split(chunk)):
                    scores, caches[i] = self.local_forward(batch, cache=caches[i])
                    if scores is not None:
                        outputs.append(scores)
                logits = torch.cat(outputs) if len(outputs) > 1 else scores
                local = self.sample(logits, batch_size=rows, temperature=temperature, generators=generators)
                if eos_token_id is not None:
                    local.masked_fill_(finished, pad_token_id)
                    finished |= local == eos_token_id
                result[:, width + step:width + step + 1] = local
        return self._collect_rows(result, len(input_ids))
