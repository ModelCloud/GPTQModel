# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Page storage policy and single-query attention for continuous decoding."""

from dataclasses import dataclass
from typing import Callable

import torch

from .graph_workspace import BufferSpec, GraphTraits, GraphWorkspace
from .kv_codec import KVBitsConfig, _codec_tables, _unrotate, replay_rows, seal_rows


@dataclass(frozen=True)
class CacheStats:
    requests: int
    hits: int
    partial_hits: int
    reused_tokens: int
    evictions: int
    prefix_pages: int
    prefix_state_bytes: int
    kv_bytes: int
    dense_equivalent_bytes: int
    shared_bytes: int
    native_calls: int
    text_forwards: int = 0
    mixed_adapter_forwards: int = 0
    mixed_adapter_rows: int = 0

    @property
    def hit_rate(self):
        return self.hits / self.requests if self.requests else 0.0

    @property
    def compression_savings_bytes(self):
        return self.dense_equivalent_bytes - self.kv_bytes


@dataclass(frozen=True)
class SealedRows:
    fields: tuple
    bits: int
    book: torch.Tensor
    signs: torch.Tensor
    dtype: torch.dtype
    dense_bytes: int
    storage: torch.Tensor | None = None
    decoder: Callable | None = None

    def read(self):
        return (self.decoder or replay_rows)(*self.fields, self.bits, self.book, self.signs, self.dtype)

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.fields)


class PageCodec:
    """Seal immutable pages only. Tables are shared across layers and requests."""

    def __init__(self, config, device, backend=None):
        self.backend = backend
        self.config = config
        self.device = device
        self.tables = {}
        self.compact_page_size = 16
        self.capture_sealing = False
        self.seal_workspace = None

    def _compact(self, tensor):
        return (tensor.is_cuda and torch.version.hip is None and tensor.size(-1) in (64, 128)
                and tensor.ndim == 3 and tensor.size(1) == self.compact_page_size and self.config.bits == KVBitsConfig(4, 4)
                and tensor.dtype in (torch.float16, torch.bfloat16))

    def pack_page(self, layers):
        # All slots in an immutable page share its lifetime. Allocate once
        # per device and write fields directly into disjoint byte ranges.
        sizes = {}
        totals = {}
        for name, rows in layers.items():
            if self._compact(rows):
                size = rows.size(0) * (rows.size(1) + 1) * (rows.size(-1) // 2 + 2)
                offset = totals.get(rows.device, 0)
                sizes[name] = (offset, size)
                totals[rows.device] = offset + size
        buffers = {dev: torch.empty(n, device=dev, dtype=torch.uint8) for dev, n in totals.items()}
        packed = {}
        for name, rows in layers.items():
            storage = None
            if name in sizes:
                offset, size = sizes[name]
                storage = buffers[rows.device].narrow(0, offset, size)
            if (self.capture_sealing and storage is not None and self.backend is not None
                    and self.backend.supports(rows, 4) and rows.is_contiguous() and not rows.is_neg()
                    and not torch.is_grad_enabled()):
                packed[name] = self._seal_graph(rows, storage)
            else:
                packed[name] = self.pack(rows, name[1], storage)
        return packed

    def _seal_graph(self, rows, storage):
        # Both slots use the same 4-bit codec and codebook. Copy the result
        # into the page allocation before reusing the private staging buffers.
        if self.seal_workspace is None:
            self.tables_for(rows.size(-1))
            workspace = GraphWorkspace(
                rows.device,
                GraphTraits(device_lengths=False, device_page_table=False, writes_kv=False, output_borrowed=False),
                source=BufferSpec(tuple(rows.shape), rows.dtype),
                payload=BufferSpec(tuple(storage.shape), storage.dtype),
            )
            source, payload = workspace.buffers["source"], workspace.buffers["payload"]
            source.copy_(rows)
            layout = []

            def encode():
                result = self.pack(source, 0, payload)
                layout[:] = [(x.nbytes, x.dtype, x.shape) for x in result.fields]

            self.seal_graph = workspace.capture(encode)
            self.seal_layout = layout
            self.seal_workspace = workspace
        workspace = self.seal_workspace
        source = workspace.buffers["source"]
        if source.shape != rows.shape or source.dtype != rows.dtype or source.device != rows.device:
            return self.pack(rows, 0, storage)
        source.copy_(rows)
        workspace.replay(self.seal_graph, "payload", destination=storage)
        chunks = storage.split([size for size, _, _ in self.seal_layout])
        fields = tuple(chunk.view(dtype).view(shape)
                       for chunk, (_, dtype, shape) in zip(chunks, self.seal_layout, strict=True))
        signs, book = self.tables_for(rows.size(-1))
        return SealedRows(fields, 4, book, signs, rows.dtype, rows.nbytes, storage, self.backend.decode)

    def tables_for(self, width):
        if width < 8 or width & (width - 1):
            raise ValueError("SealKV requires power-of-two KV widths of at least 8")
        if width not in self.tables:
            self.tables[width] = tuple(t.to(self.device) for t in _codec_tables(
                width, self.config.seed, self.config.codebook,
            ))
        return self.tables[width]

    def pack(self, tensor, slot, storage=None):
        width = tensor.size(-1)
        signs, book = self.tables_for(width)
        bits = self.config.bits.value if slot else self.config.bits.key
        rows = _unrotate(tensor.float(), signs)
        backend = self.backend if self.backend is not None and self.backend.supports(tensor, bits) else None
        fields = seal_rows(rows, rows.mean(-2, keepdim=True), bits, book,
                           encoder=backend.encode if backend else None)
        if storage is not None or self._compact(tensor):
            storage = torch.cat([t.view(torch.uint8).reshape(-1) for t in fields], out=storage)
            chunks = storage.split([t.nbytes for t in fields])
            fields = tuple(chunk.view(t.dtype).view_as(t) for chunk, t in zip(chunks, fields))
        return SealedRows(fields, bits, book, signs, tensor.dtype, tensor.nbytes, storage, backend.decode if backend else None)


def read_rows(rows):
    return rows.read() if isinstance(rows, SealedRows) else rows


def _page_attn(q, k, v, mask, scale):
    # Fold the query group into the sequence axis. Each row sees all keys
    # in this span, so no KV expansion or triangular mask is required.
    # A single flash logsumexp loses the page mass when the common
    # score dwarfs log(page_length). Keep peak and mass separate.
    scores = q.float() @ k.float().transpose(-2, -1)
    scores.mul_(q.size(-1) ** -0.5 if scale is None else scale)
    if mask is not None:
        if mask.dtype == torch.bool:
            scores.masked_fill_(~mask, -torch.inf)
        else:
            scores.add_(mask.float())
    # Keep the normalizer separate: at finite padding sentinels even
    # logsumexp rounds to the maximum, losing the page's token count.
    peak = scores.amax(-1)
    weights = torch.exp(scores - peak.nan_to_num(neginf=0).unsqueeze(-1))
    mass = weights.sum(-1)
    weights = weights / mass.clamp_min(1).unsqueeze(-1)
    return weights @ v.float(), peak, mass


def paged_attn(query, spans, scale, *, single_page=False):
    """Merge normalized page means without concatenating KV."""
    # Autocast otherwise narrows both FP32 matmuls, overflowing even finite
    # scaled scores before softmax can subtract the page maximum.
    device = query.device.type
    if device != "meta" and torch.is_autocast_enabled(device):
        with torch.autocast(device, enabled=False):
            return _merge_pages(query, spans, scale, single_page)
    return _merge_pages(query, spans, scale, single_page)


def _merge_pages(query, spans, scale, single_page):
    result = peak = mass = None
    for key, value, mask in spans:
        q = query.reshape(1, key.size(0), -1, query.size(-1))
        if single_page and mask is None:
            return torch.nn.functional.scaled_dot_product_attention(
                q, key.unsqueeze(0), value.unsqueeze(0), scale=scale,
            ).reshape_as(query)
        out, page_peak, page_mass = _page_attn(q, key.unsqueeze(0), value.unsqueeze(0), mask, scale)
        out = out.float()
        if result is None:
            result, peak, mass = out, page_peak, page_mass
        else:
            merged = torch.maximum(peak, page_peak)
            origin = merged.nan_to_num(neginf=0)
            left = mass * (peak - origin).exp()
            right = page_mass * (page_peak - origin).exp()
            mass = left + right
            denom = mass.clamp_min(1)
            result = result * (left / denom).unsqueeze(-1) + out * (right / denom).unsqueeze(-1)
            peak = merged
    return result.reshape_as(query).to(query.dtype)
