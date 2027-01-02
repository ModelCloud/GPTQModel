# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Stage-local immutable K4V4 pages using native CUDA append, attention and trellis encoding."""

from types import SimpleNamespace

import torch

from gptqmodel_torch.decode_graph import DecodePlan, DecodeState
from gptqmodel_torch.kv_policy import KVCacheConfig, SealKVConfig
from gptqmodel_torch.paged_kv import PageCodec

from ..utils.sealkv_trellis import CudaPageCodec
from .pipeline import StageCache


class _Row:
    first_page = 0
    # DecodeState.bind populates token IDs for captured forwards. Only positions
    # and page tables are consumed here, so supply synthetic IDs without storage.
    tokens = range(2**31)

    def __init__(self):
        self.pages = []
        self.position = 0
        self.cuda_tables = {}


class SealedStageCache(StageCache):
    def __init__(self, stage, quantization):
        config = stage.decoder.config
        super().__init__(config, stage.layer_range)
        device = stage.context.device
        t = DecodePlan.traits
        width = config.head_dim or config.hidden_size // config.num_attention_heads
        if (device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8
                or stage.activation_dtype != t.dtype or width != t.width or any(self.is_sliding)
                or config.resolved_attn != "sdpa"):
            raise ValueError("Distributed SealKV requires SM80+ CUDA, BF16, SDPA full attention and head_dim=64")
        self.codec = PageCodec(quantization, device, backend=CudaPageCodec())
        self.codec.compact_page_size = t.page_size
        tp = stage.context.topology.tp_size
        local = getattr(stage.model, "local_kv_heads", {})
        counts = {local.get(i, config.num_key_value_heads) for i in self.layer_range}
        if len(counts) != 1 or config.num_attention_heads % tp:
            raise ValueError("Distributed SealKV requires uniform local head counts")
        shape = SimpleNamespace(num_attention_heads=config.num_attention_heads // tp,
                                num_key_value_heads=counts.pop(), num_hidden_layers=len(self.layer_range),
                                max_position_embeddings=config.max_position_embeddings)
        self.plan = DecodePlan(None, shape, None, device)
        self.rows = []
        self.state = None
        self.length = 0
        if not self.codec.backend.supports(torch.empty((1, 1, width), device=device, dtype=t.dtype), 4):
            raise ValueError("Distributed SealKV requires the native CUDA trellis encoder")

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_query_offset(self, layer_idx=0):
        return self.length

    def get_mask_sizes(self, query_length, layer_idx):
        return self.length + query_length, 0

    def batch_select_indices(self, indices):
        keep = indices.tolist()
        if len(set(keep)) != len(keep):
            raise ValueError("SealKV compaction cannot alias writable pages")
        self.rows = [self.rows[i] for i in keep]
        self.state = None

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.length:
            raise ValueError("Distributed SealKV requires a single prefill then single-token native decode")
        batch, heads, length, width = key_states.shape
        p = self.plan
        page = p.traits.page_size
        if (length > p.max_tokens or heads != p.kv_heads or width != p.traits.width
                or batch > p.traits.max_grid_batch or key_states.shape != value_states.shape):
            raise ValueError("Unsupported SealKV prefill geometry")
        index = self.layer_range.index(layer_idx)
        if index == 0:
            self.rows = [_Row() for _ in range(batch)]
            for row in self.rows:
                row.pages = [SimpleNamespace(layers={}) for _ in range(length // page + 1)]
        for row_idx, row in enumerate(self.rows):
            for i, block in enumerate(row.pages):
                for slot, tensor in enumerate((key_states, value_states)):
                    source = tensor[row_idx, :, i * page:(i + 1) * page]
                    if tensor.dtype != p.traits.dtype or tensor.device != p.device:
                        raise ValueError("Unsupported SealKV operand")
                    if source.size(1) == page:
                        if not self.codec.backend.supports(source, 4):
                            raise ValueError("Native SealKV encoder unavailable")
                        stored = self.codec.pack(source, slot)
                    elif source.size(1):
                        stored = tensor.new_empty((heads, page, width))
                        stored[:, :source.size(1)].copy_(source)
                    else:
                        continue
                    block.layers[index, slot] = stored
        if index == p.layers - 1:
            self.length = length
        return key_states, value_states

    def sealkv_decode(self, module, query, key, value, mask, options):
        if mask is not None:
            raise ValueError("Distributed SealKV requires unmasked decoding")
        if not self.length:
            return None
        index = self.layer_range.index(module.layer_idx)
        if index == 0:
            if self.state is None:
                self.state = DecodeState(self.plan, len(self.rows), self.codec)
            for row in self.rows:
                row.position = self.length
            self.state.bind(self.rows)
            self.state.visited = []
        layer = SimpleNamespace(layer_idx=index, scaling=module.scaling)
        with torch.cuda.device(self.plan.device):
            result = self.state.sealkv_decode(layer, query, key, value, mask, options)
        if index == self.plan.layers - 1:
            self.length += 1
            if self.length % self.plan.traits.page_size == 0:
                for row in self.rows:
                    tail = row.pages[-1]
                    tail.layers = self.codec.pack_page(tail.layers)
                    row.pages.append(SimpleNamespace(layers={}))
                    row.cuda_tables.clear()
        return result


def normalize_cache(kv_config):
    if kv_config is None or kv_config == KVCacheConfig():
        return None
    if (not isinstance(kv_config, KVCacheConfig) or kv_config.backend != "paged"
            or kv_config.tokens_per_page != DecodePlan.traits.page_size or kv_config.radix is not None
            or kv_config.attn != "native" or not isinstance(kv_config.quantization, SealKVConfig)
            or kv_config.quantization.bits != DecodePlan.traits.bits):
        raise ValueError("Expected native paged SealKV K4V4 with 4096 tokens per page")
    return kv_config


def stage_cache(stage, kv_config):
    config = normalize_cache(kv_config)
    return None if config is None else SealedStageCache(stage, config.quantization)
