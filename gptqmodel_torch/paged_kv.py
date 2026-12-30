# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Page storage policy and single-query attention for continuous decoding."""

from dataclasses import dataclass
from typing import Literal

import torch

from .kv_codec import _CPTC_TAPS, KVBitsConfig, _codec_tables, _unrotate, replay_rows, seal_rows


@dataclass(frozen=True, kw_only=True)
class PagedKVConfig:
    """One immutable policy per dispatcher. True selects SealKV K4V4."""

    page_size: int = 16
    max_prefix_pages: int = 256
    max_prefix_state_bytes: int = 1 << 30
    partial_prefix: bool = True
    attn: Literal["native", "gather"] = "native"
    quantize: bool | KVBitsConfig = False
    seed: int = 0
    codebook: str = "cptc"

    def __post_init__(self):
        for name in ("page_size", "max_prefix_pages", "max_prefix_state_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < int(name == "page_size"):
                raise ValueError(f"Invalid {name}")
        if self.attn not in ("native", "gather"):
            raise ValueError("attn must be native or gather")
        if type(self.partial_prefix) is not bool or not isinstance(self.quantize, (bool, KVBitsConfig)):
            raise TypeError("partial_prefix must be boolean and quantize must be boolean or KVBitsConfig")
        if self.codebook not in (*_CPTC_TAPS, "1mad") or type(self.seed) is not int:
            raise ValueError("Invalid SealKV codebook or seed")

    @property
    def bits(self):
        if isinstance(self.quantize, KVBitsConfig):
            return self.quantize
        return KVBitsConfig() if self.quantize else None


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

    def read(self):
        return replay_rows(*self.fields, self.bits, self.book, self.signs, self.dtype)

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.fields)


class PageCodec:
    """Seal immutable pages only. Tables are shared across layers and requests."""

    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.tables = {}

    def _compact(self, tensor):
        return (tensor.is_cuda and torch.version.hip is None and tensor.size(-1) in (64, 128)
                and tensor.ndim == 3 and tensor.size(1) == 16 and self.config.bits == KVBitsConfig(4, 4)
                and tensor.dtype in (torch.float16, torch.bfloat16))

    def pack_page(self, layers):
        # All slots in an immutable page share its lifetime. Allocate once
        # per device and write fields directly into disjoint byte ranges.
        sizes = {}
        totals = {}
        for name, rows in layers.items():
            if self._compact(rows):
                size = rows.size(0) * 17 * (rows.size(-1) // 2 + 2)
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
            packed[name] = self.pack(rows, name[1], storage)
        return packed

    def pack(self, tensor, slot, storage=None):
        width = tensor.size(-1)
        if width < 8 or width & (width - 1):
            raise ValueError("SealKV requires power-of-two KV widths of at least 8")
        if width not in self.tables:
            self.tables[width] = tuple(t.to(self.device) for t in _codec_tables(
                width, self.config.seed, self.config.codebook,
            ))
        signs, book = self.tables[width]
        bits = self.config.bits.value if slot else self.config.bits.key
        rows = _unrotate(tensor.float(), signs)
        fields = seal_rows(rows, rows.mean(-2, keepdim=True), bits, book)
        if storage is not None or self._compact(tensor):
            storage = torch.cat([t.view(torch.uint8).reshape(-1) for t in fields], out=storage)
            chunks = storage.split([t.nbytes for t in fields])
            fields = tuple(chunk.view(t.dtype).view_as(t) for chunk, t in zip(chunks, fields))
        return SealedRows(fields, bits, book, signs, tensor.dtype, tensor.nbytes, storage)


def read_rows(rows):
    return rows.read() if isinstance(rows, SealedRows) else rows


def _page_attn(q, k, v, mask, scale):
    # Fold the query group into the sequence axis. Each row sees all keys
    # in this span, so no KV expansion or triangular mask is required.
    if q.device.type == "cpu" and mask is None:
        return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, scale=scale)
    if (q.device.type == "cuda" and torch.version.hip is None and mask is None
            and q.size(-1) % 8 == 0 and q.dtype in (torch.float16, torch.bfloat16)):
        params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, False)
        if torch.backends.cuda.can_use_flash_attention(params):
            out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, scale=scale)
            return out, lse[..., :q.size(-2)]
    scores = q.float() @ k.float().transpose(-2, -1)
    scores.mul_(q.size(-1) ** -0.5 if scale is None else scale)
    if mask is not None:
        if mask.dtype == torch.bool:
            scores.masked_fill_(~mask, -torch.inf)
        else:
            scores.add_(mask.float())
    lse = scores.logsumexp(-1)
    weights = torch.exp(scores - lse.nan_to_num(neginf=0).unsqueeze(-1))
    return weights @ v.float(), lse


def paged_attn(query, spans, scale):
    """Merge per-page attention with online log-normalizers, never concatenating KV."""
    result = total = None
    for key, value, mask in spans:
        q = query.reshape(1, key.size(0), -1, query.size(-1))
        out, lse = _page_attn(q, key.unsqueeze(0), value.unsqueeze(0), mask, scale)
        out = out.float()
        if result is None:
            result, total = out, lse
        else:
            merged = torch.logaddexp(total, lse)
            normalizer = merged.nan_to_num(neginf=0)
            result = result * (total - normalizer).exp().unsqueeze(-1) + out * (lse - normalizer).exp().unsqueeze(-1)
            total = merged
    return result.reshape_as(query).to(query.dtype)
