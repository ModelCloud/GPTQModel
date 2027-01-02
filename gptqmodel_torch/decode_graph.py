# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fixed-address, device-indexed decode for immutable inference models."""

import ctypes
import weakref
from dataclasses import dataclass
from functools import lru_cache

import torch

from .graph_workspace import BufferSpec, GraphTraits, GraphWorkspace
from .kv_policy import KVBitsConfig
from .paged_kv import SealedRows


@dataclass(frozen=True)
class DecodeTraits:
    page_size: int
    width: int
    bits: KVBitsConfig
    dtype: torch.dtype
    max_grid_batch: int
    splits: int


# Append uses grid.y and attention uses grid.z for the active batch.
_TRAITS = DecodeTraits(page_size=4096, width=64, bits=KVBitsConfig(4, 4), dtype=torch.bfloat16,
                       max_grid_batch=65535, splits=32)


@lru_cache(maxsize=None)
def _kernels(device):
    from cuda.bindings import driver

    from ._nvrtc import _check, compile_cuda
    from .paged_kv_cuda import _SOURCE

    with torch.cuda.device(device):
        major, minor = torch.cuda.get_device_capability(device)
        module, attn = compile_cuda(_SOURCE, b"cutlass_batch_attention", [
            f"-arch=sm_{major}{minor}", "-DBATCHED=1", f"-DWIDTH={_TRAITS.width}", "-DPACKED=1", "-DBF16=1",
            f"-DPAGE_SIZE={_TRAITS.page_size}", f"-DSPLIT_COUNT={_TRAITS.splits}",
        ])
        append = _check(driver.cuModuleGetFunction(module, b"cutlass_append_tail"))
        combine = _check(driver.cuModuleGetFunction(module, b"cutlass_combine_stripes"))
    return module, attn, append, combine


class DecodePlan:
    """One immutable model and stream per dispatcher, one capture per active batch."""

    traits = _TRAITS
    graph_traits = GraphTraits(device_lengths=True, device_page_table=True, writes_kv=True, output_borrowed=True)

    @classmethod
    def prepare(cls, model, config, runner, kv, device):
        t = cls.traits
        rope = (config.rope_parameters or {}).get("rope_type", "default")
        if ("dynamic" in rope or rope == "longrope" or not 0 < config.max_position_embeddings <= 2**31 - 1
                or not 0 < config.num_key_value_heads <= config.num_attention_heads <= 65535
                or config.num_attention_heads % config.num_key_value_heads):
            raise ValueError("Device decode requires fixed rotary frequencies and valid grouped attention")
        width = config.head_dim or config.hidden_size // config.num_attention_heads
        if (device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8
                or model.dtype != t.dtype or width != t.width or kv is None or kv.tokens_per_page != t.page_size
                or kv.quantization is None or kv.quantization.bits != t.bits or kv.radix is not None
                or runner is None or not runner.policy.compile_decode or runner.policy.mode != "reduce-overhead"
                or runner.policy.backend != "inductor"):
            raise ValueError("decode_graph requires SM80+ BF16, 64-wide K4V4 pages of 4096 tokens, "
                             "radix=None and compiled reduce-overhead projections")
        if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
            raise ValueError("Device decode requires an immutable evaluation model without forward hooks")
        return cls(model, config, runner, device)

    def __init__(self, model, config, runner, device):
        self.model = model
        self.runner = runner
        self.config = config
        self.experts_plan = getattr(config, "experts_plan", None)
        self.device = device
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.layers = config.num_hidden_layers
        page = self.traits.page_size
        self.max_tokens = config.max_position_embeddings
        self.capacity = (self.max_tokens + page - 1) // page
        self.batch_sizes = range(0)
        self.buckets = {}
        self.replays = 0
        self.module, self.attn, self.append, self.combine = _kernels(device)

    def bind_batch(self, capacity):
        """Intersect the scheduler limit and kernel geometry, without capturing unused sizes."""
        maximum = min(capacity, self.traits.max_grid_batch, self.runner.decode_traits.max_rows)
        self.batch_sizes = range(1, maximum + 1)

    def accepts(self, requests):
        return len(requests) in self.batch_sizes and all(
            r.position >= r.prompt_length and r.context is None and r.position < self.max_tokens
            and (r.selection is None or r.selection.cache_key is None) for r in requests
        )

    def run(self, requests, codec, forward):
        if (getattr(self.config, "experts_plan", None) is not self.experts_plan
                or self.model.training or self.model._execution_policy is not self.runner.policy
                or torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks):
            raise RuntimeError("Model execution policy changed. Recreate the dispatcher.")
        batch = len(requests)
        if batch not in self.batch_sizes:
            raise ValueError("Unsupported decode graph batch size")
        with torch.cuda.device(self.device):
            if batch not in self.buckets:
                self.buckets[batch] = DecodeState(self, batch, codec)
            state = self.buckets[batch]
            state.bind(requests)
            if state.graph is None:
                self.runner.whole_decode = True
                try:
                    state.capture(forward)
                finally:
                    self.runner.whole_decode = False
            # Captured weight pointers must never outlive their physical storage.
            state.check_bindings()
            tokens = state.workspace.replay(state.graph, "tokens")
            self.replays += 1
            return tokens


class DecodeState:
    """The page table is refreshed on admission, regrouping and page rollover."""

    is_paged_dispatch_cache = True

    def __init__(self, plan, batch, codec):
        self.plan = weakref.proxy(plan)
        self.batch = batch
        t = plan.traits
        self.signs, self.book = codec.tables_for(t.width)
        for table, size in ((self.signs, t.width), (self.book, 1024)):
            if (table.shape != (size,) or table.device != plan.device or table.dtype != torch.float32
                    or not table.is_contiguous() or table.is_neg()):
                raise ValueError("Invalid SealKV decode tables")
        self.workspace = GraphWorkspace(
            plan.device, plan.graph_traits,
            inputs=BufferSpec((2, batch, 1), torch.long),
            pages=BufferSpec((plan.layers, batch, plan.capacity, 2), torch.long),
            partial=BufferSpec((batch, plan.heads, t.splits, t.width + 2), torch.float32),
            tokens=BufferSpec((batch,), torch.long),
        )
        self.inputs = self.workspace.buffers["inputs"]
        self.ids, self.positions = self.inputs.unbind()
        self.pages = self.workspace.buffers["pages"]
        self.partial = self.workspace.buffers["partial"]
        self.tokens = self.workspace.buffers["tokens"]
        self.graph = None
        self.generation = None

    def bind(self, requests):
        p, t = self.plan, self.plan.traits
        positions = [r.position for r in requests]
        if len(requests) != self.batch or any(pos < 0 or pos >= p.max_tokens for pos in positions):
            raise ValueError("Decode position outside page table")
        ids = [r.tokens[r.position] for r in requests]
        host_inputs = torch.tensor([ids, positions], dtype=torch.long, device="cpu")
        self.inputs.copy_(host_inputs.unsqueeze(-1), non_blocking=True)
        # Dispatch clears cuda_tables on sealing. A fresh cookie also invalidates
        # a table when the same requests are reordered or switch batch buckets.
        if self.generation is not None and all(
            r.cuda_tables.get("decode") == (self.generation, row) for row, r in enumerate(requests)
        ):
            return
        host = torch.zeros_like(self.pages, device="cpu", pin_memory=True)
        shape = (p.kv_heads, t.page_size, t.width)
        for row, req in enumerate(requests):
            if req.first_page or len(req.pages) != req.position // t.page_size + 1:
                raise ValueError("Incomplete decode page table")
            for i, page in enumerate(req.pages):
                for layer in range(p.layers):
                    for slot in range(2):
                        name = layer, slot
                        if i == len(req.pages) - 1:
                            if name not in page.layers:
                                if req.position % t.page_size:
                                    raise ValueError("Missing partial KV page")
                                page.layers[name] = torch.empty(shape, dtype=t.dtype, device=p.device)
                            tensor = page.layers[name]
                            if tensor.dtype != t.dtype or tensor.shape != shape or tensor.is_neg():
                                raise ValueError("Invalid dense tail")
                        else:
                            sealed = page.layers[name]
                            if (not isinstance(sealed, SealedRows) or sealed.bits != 4 or sealed.dtype != t.dtype
                                    or sealed.signs is not self.signs or sealed.book is not self.book):
                                raise ValueError("Incompatible sealed KV page")
                            tensor = sealed.storage
                            size = p.kv_heads * (t.page_size + 1) * (t.width // 2 + 2)
                            if (tensor is None or tensor.dtype != torch.uint8 or tensor.numel() != size
                                    or tensor.storage_offset() % 2):
                                raise ValueError("Invalid compact KV storage")
                        if tensor.device != p.device or not tensor.is_contiguous():
                            raise ValueError("Invalid KV layout or device")
                        host[layer, row, i, slot] = tensor.data_ptr()
        self.pages.copy_(host, non_blocking=True)
        self.generation = object()
        for row, req in enumerate(requests):
            req.cuda_tables["decode"] = (self.generation, row)

    def check_bindings(self):
        for slots, name, tensor, pointer in self.bindings:
            if slots.get(name) is not tensor or tensor.data_ptr() != pointer:
                raise RuntimeError("Decode weight storage changed. Recreate the dispatcher.")
        for module, children in self.modules:
            if (module.training or module._forward_hooks or module._forward_pre_hooks
                    or module._modules != children):
                raise RuntimeError("Decode module tree changed. Recreate the dispatcher.")

    def capture(self, forward):
        def step():
            self.visited = []
            result = forward(input_ids=self.ids, position_ids=self.positions, cache=self,
                             attention_mask=self.mask, use_cache=True, logits_to_keep=1)
            if self.visited != list(range(self.plan.layers)):
                raise RuntimeError("Incomplete device attention coverage")
            torch.argmax(result.logits[:, -1], dim=-1, out=self.tokens)

        self.mask = torch.zeros((self.batch, 1, 1, 1), device=self.plan.device, dtype=self.plan.traits.dtype)
        graph = self.workspace.capture(step)
        self.modules = [(m, m._modules.copy()) for m in self.plan.model.modules()]
        self.bindings = [(slots, name, tensor, tensor.data_ptr())
                         for m, _ in self.modules for slots in (m._buffers, m._parameters)
                         for name, tensor in slots.items() if tensor is not None]
        self.graph = graph

    def sealkv_decode(self, module, query, key, value, mask, options):
        from cuda.bindings import driver

        from ._nvrtc import _check

        p, t = self.plan, self.plan.traits
        layer = module.layer_idx
        if (mask is not None and mask is not self.mask) or options.get("output_attentions"):
            raise ValueError("Device decode requires ordinary unmasked single-query attention")
        if layer != len(self.visited) or layer >= p.layers or p.heads % p.kv_heads:
            raise ValueError("Unexpected attention geometry")
        self.visited.append(layer)
        for x, heads in ((query, p.heads), (key, p.kv_heads), (value, p.kv_heads)):
            if (x.shape != (self.batch, heads, 1, t.width) or x.dtype != t.dtype or x.device != p.device
                    or x.is_neg()):
                raise ValueError("Unexpected device decode operands")
        q, k, v = query.contiguous(), key.contiguous(), value.contiguous()
        out = torch.empty_like(q)
        stream = torch.cuda.current_stream().cuda_stream

        def launch(fn, grid, threads, tensors, scalars=(), types=()):
            args = tuple(x.data_ptr() for x in tensors) + scalars
            signature = (ctypes.c_void_p,) * len(tensors) + types
            _check(driver.cuLaunchKernel(fn, *grid, threads, 1, 1, 0, stream, (args, signature), 0))

        pages = self.pages[layer]
        launch(p.append, (p.kv_heads, self.batch, 1), t.width,
               (k, v, pages, self.positions), (p.capacity,), (ctypes.c_int,))
        launch(p.attn, (p.heads, t.splits, self.batch), 256,
               (q, pages, self.positions, self.signs, self.book, self.partial),
               (p.capacity, float(module.scaling), p.heads // p.kv_heads),
               (ctypes.c_int, ctypes.c_float, ctypes.c_int))
        launch(p.combine, (p.heads * self.batch, 1, 1), t.width, (self.partial, out))
        return out.transpose(1, 2)
