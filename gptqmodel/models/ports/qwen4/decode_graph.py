# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fixed-batch greedy replay for unpadded Qwen4 MoE text sequences."""

import torch

from gptqmodel_torch.graph_workspace import BufferSpec, GraphBindings, GraphTraits, GraphWorkspace

from ..runtime.moe import decode_experts
from .modeling_qwen4 import Qwen4Cache


class _Prefill(Qwen4Cache):
    """Append directly into the graph's backing storage and expose only live rows."""

    def __init__(self, config, indexed):
        super().__init__(config=config)
        self.indexed = indexed
        for i, buffers in indexed.items():
            self.layers[i].compressed_states["indexer"] = buffers.centers

    def update(self, key, value, layer_idx):
        layer = self.layers[layer_idx]
        start = layer.get_seq_length()
        stop = start + key.size(2)
        slot = self.indexed[layer_idx]
        if key.shape != (slot.batch, 2, stop - start, 64) or key.shape != value.shape or stop >= slot.capacity:
            raise ValueError("Invalid Qwen4 prefill dimensions")
        if not layer.is_initialized:
            layer.lazy_initialization(key, value)
        slot.keys[:, :, start:stop].copy_(key)
        slot.values[:, :, start:stop].copy_(value)
        layer.keys, layer.values = slot.keys[:, :, :stop], slot.values[:, :, :stop]
        return layer.keys, layer.values


class _State(Qwen4Cache):
    device_indexed_decode = True

    def get_seq_length(self, layer_idx=0):
        # Position IDs come from the workspace. No growing dense mask is consumed.
        return 0


class Qwen4DecodeGraph:
    """One stream and batch. Bind a fresh equal-length prefix before each generation."""

    traits = GraphTraits(
        device_lengths=True, device_page_table=False, writes_kv=True, output_borrowed=True, fixed_kv=True
    )

    def __init__(self, model, runner, batch, capacity, *, compact_kv=True):
        from gptqmodel_torch.qwen4_index_cuda import IndexedState

        config = model.config
        t = IndexedState.traits
        idx = config.indexer
        if (
            type(batch) is not int
            or type(capacity) is not int
            or runner.policy.backend != "inductor"
            or config.resolved_attn != "sdpa"
            or not runner.policy.compile_decode
            or not runner.policy.trace_fusion
            or runner.policy.mode != "reduce-overhead"
            or "indexed_attention" not in config.layer_types
            or not config.experts
            or not 1 <= batch <= runner.decode_traits.max_rows
            or not 2 <= capacity <= config.max_position_embeddings
            or config.ple.layer_ids
            or config.output_router_logits
            or not config.experts_plan.capture_safe_decode
            or config.head_dim != t.width
            or config.kv_heads != t.kv_heads
            or idx.head_dim != t.width
            or idx.heads != t.index_heads
            or idx.compress_ratio != t.group_size
            or idx.group_budget != t.group_budget
            or config.rope_parameters.get("rope_type") != "default"
            or config.head_dim * config.rope_parameters["partial_rotary_factor"] != t.rotary_width
            or model.dtype != t.dtype
            or model.device.type != "cuda"
            or torch.version.hip
            or torch.cuda.get_device_capability(model.device)[0] < 8
            or not all(getattr(layer.mlp.experts, "supports_device_routing", False) for layer in model.model.layers)
            or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
        ):
            raise ValueError("Unsupported Qwen4 device decode geometry or execution policy")
        self.device = model.device
        self.model, self.runner = model, runner
        self.experts = config.experts_plan
        self.attention = config.attention_plan
        self.batch, self.capacity = batch, capacity
        self.stream = torch.cuda.current_stream(model.device)
        self.workspace = GraphWorkspace(
            model.device, self.traits, inputs=BufferSpec((batch, 1), torch.long), position=BufferSpec((1,), torch.long)
        )
        self.state = _State(config=config)
        self.state.position = self.workspace.buffers["position"]
        self.state.indexed = {
            i: IndexedState(batch, capacity, model.device, compact_kv=compact_kv)
            for i, kind in enumerate(config.layer_types)
            if kind == "indexed_attention"
        }
        self.graph = None
        self.remaining = 0

    def _check(self):
        if (
            not torch.is_inference_mode_enabled()
            or self.stream != torch.cuda.current_stream(self.device)
            or torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks
            or self.model.config.attention_plan is not self.attention
            or self.model.training
            or self.model.config.experts_plan is not self.experts
            or self.model._execution_policy is not self.runner.policy
        ):
            raise RuntimeError("Recreate Qwen4 graph after changing execution policy or stream")

        if self.graph is not None:
            self.bindings.check()

    def _load(self, cache, length):
        for index, layer in enumerate(cache.layers):
            if index in self.state.indexed:
                self.state.indexed[index].tail.copy_(layer.compression_tails["indexer"][:, 0])
            else:
                dest = self.state.layers[index]
                if self.graph is None:
                    dest.lazy_initialization(
                        conv_states=layer.conv_states[0], conv_kernel_size=layer.conv_kernel_size[0]
                    )
                    dest.lazy_initialization(recurrent_states=layer.recurrent_states[0])
                    dest.has_previous_state[0] = True
                dest.conv_states[0].copy_(layer.conv_states[0])
                dest.recurrent_states[0].copy_(layer.recurrent_states[0])
                dest.cumulative_length_linear.fill_(length)
        self.state.position.fill_(length)

    def prefill(self, ids, chunk_size=128):
        """Initialize one unpadded batch and return its first greedy choices."""
        self._check()
        if (
            ids.ndim != 2
            or ids.shape[0] != self.batch
            or ids.dtype != torch.long
            or ids.device != self.device
            or not 0 < ids.size(1) < self.capacity
            or type(chunk_size) is not int
            or chunk_size < 1
        ):
            raise ValueError("Expected an unpadded CUDA prompt with room for decode")
        self.remaining = 0
        cache = _Prefill(self.model.config, self.state.indexed)
        with self.runner(True, self.batch * chunk_size):
            for part in ids.split(chunk_size, dim=1):
                result = self.model(input_ids=part, cache=cache, use_cache=True, logits_to_keep=1)
        first = result.logits[:, -1].argmax(-1)
        self._bind(cache, ids.size(1))
        return first

    def _bind(self, cache, length):
        """Import an unpadded native prefill without mutating its cache during warmup."""
        self._load(cache, length)
        if self.graph is None:
            buffers = self.workspace.buffers
            buffers["inputs"].zero_()

            def launch():
                output = self.model(
                    input_ids=buffers["inputs"],
                    cache=self.state,
                    use_cache=True,
                    position_ids=self.state.position.expand(self.batch, 1),
                    logits_to_keep=1,
                )
                torch.argmax(output.logits[:, -1], dim=-1, out=buffers["inputs"][:, 0])
                self.state.position.add_(1)

            self.runner.whole_decode = True
            try:
                with self.runner(False, self.batch), decode_experts(self.model.config):
                    graph = self.workspace.capture(launch)
                    self.bindings = GraphBindings(self.model)
                    self.graph = graph
            finally:
                self.runner.whole_decode = False
            self._load(cache, length)
        self.remaining = self.capacity - length

    def decode(self, ids, steps):
        """Generate exactly steps greedy tokens, returning [steps, batch] on the GPU."""
        self._check()
        if (
            type(steps) is not int
            or not 1 <= steps <= self.remaining
            or ids.shape != (self.batch,)
            or ids.device != self.device
            or ids.dtype != torch.long
        ):
            raise ValueError("Expected a bound cache with space and one CUDA token per row")
        result = ids.new_empty(steps, self.batch)
        # The argmax writes the next input in place. Each replay exports only
        # the chosen tokens, with no per-layer or per-step input staging.
        self.workspace.buffers["inputs"][:, 0].copy_(ids)
        self.remaining -= steps
        for row in result:
            self.workspace.replay(self.graph, "inputs", destination=row[:, None])
        return result
