# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Row-addressable SealKV trellis coding for tagged static embedding tables."""

from dataclasses import dataclass
from fnmatch import fnmatchcase

import torch
from torch import nn

from ..weight_loader import safe_open
from .sealkv import _codec_tables, _encode
from .turboquant import _rotate, _unpack_codes, _unrotate


@dataclass(frozen=True)
class EngramConfig:
    """Quantization settings for model-tagged hashed n-gram embedding tables."""

    bits: int = 3
    chunk_rows: int = 1024

    def __post_init__(self):
        if type(self.bits) is not int or self.bits not in (2, 3, 4):
            raise ValueError("engram bits must be 2, 3 or 4")
        if type(self.chunk_rows) is not int or self.chunk_rows < 1:
            raise ValueError("engram chunk_rows must be a positive integer")


class PackedEngramEmbedding(nn.Module):
    def __init__(self, rows, width, bits, device=None, dtype=None):
        super().__init__()
        if width < 8 or width.bit_count() != 1 or bits not in (2, 3, 4):
            raise ValueError("packed engrams require a power-of-two width >= 8 and 2–4 bits")
        self.embedding_dim = width
        self.bits = bits
        self.register_buffer("codes", torch.empty(rows, width * bits // 8, device=device, dtype=torch.uint8))
        self.register_buffer("scale", torch.empty(rows, 1, device=device, dtype=dtype))
        signs, book = _codec_tables(width, 0, "cptc")
        self.register_buffer("signs", signs.to(device=device, dtype=self.scale.dtype))
        self.register_buffer("book", book.to(device=device, dtype=self.scale.dtype))

    @torch.no_grad()
    def pack(self, source, chunk_rows, compute_device, offset=0):
        signs = self.signs.to(compute_device).float()
        book = self.book.to(compute_device).float()
        encode = _encode
        if signs.is_cuda:
            from . import sealkv_trellis

            if sealkv_trellis.standalone_encode_supported(signs):
                encode = sealkv_trellis.encode
        row_count = source.shape[0] if isinstance(source, torch.Tensor) else source.get_shape()[0]
        for start in range(0, row_count, chunk_rows):
            chunk = slice(start, min(start + chunk_rows, row_count))
            dst = slice(offset + chunk.start, offset + chunk.stop)
            rows = _unrotate(source[chunk].to(compute_device).float(), signs)
            scale = rows.square().mean(-1, keepdim=True).sqrt() * 0.5
            self.codes[dst].copy_(encode(rows / scale.clamp_min(1e-30), self.bits, book))
            self.scale[dst].copy_(scale)

    def _cpu_book_indices(self, packed: torch.Tensor) -> torch.Tensor:
        # The 10-bit window starts at the first bit of the current symbol.
        # Read adjacent bytes directly and wrap the last window within its row.
        bit = torch.arange(self.embedding_dim, dtype=torch.int32, device=packed.device) * self.bits
        byte, shift = bit // 8, bit % 8
        row_bytes = packed.shape[-1]
        windows = packed.index_select(1, byte).to(torch.int32)
        windows |= packed.index_select(1, (byte + 1) % row_bytes).to(torch.int32) << 8
        if self.bits == 3:
            windows |= packed.index_select(1, (byte + 2) % row_bytes).to(torch.int32) << 16
        return (windows >> shift) & 1023

    def forward(self, ids):
        # index_select preserves embedding's bounds checking, including negative IDs.
        flat = ids.reshape(-1)
        packed = self.codes.index_select(0, flat)
        if packed.device.type == "cpu":
            index = self._cpu_book_indices(packed)
        else:
            symbols = _unpack_codes(packed, self.bits, self.embedding_dim)
            index = symbols.clone()
            for offset in range(1, (10 + self.bits - 1) // self.bits):
                index |= symbols.roll(-offset, -1) << (offset * self.bits)
            index &= 1023
        rows = self.book[index].float() * self.scale.index_select(0, flat)
        return _rotate(rows, self.signs).to(self.scale.dtype).reshape(*ids.shape, self.embedding_dim)


def quantize_engrams(wrapper, config):
    if not isinstance(config, EngramConfig):
        raise TypeError("engram requires EngramConfig")
    model = wrapper.model
    targets = [(name, module) for name, module in model.named_modules()
               if any(fnmatchcase(name, tag) for tag in getattr(wrapper, "engram_modules", ()))]
    if not targets:
        raise ValueError("model has no tagged engram tables")
    replacements = []
    for name, module in targets:
        if isinstance(module, PackedEngramEmbedding) and module.bits == config.bits:
            continue
        if not isinstance(module, nn.Embedding):
            raise ValueError(f"{name} requires a dense source embedding for conversion")
        weight = module.weight
        device = torch.device("cpu") if weight.is_meta else weight.device
        compute = torch.device("cuda") if device.type == "cpu" and torch.cuda.is_available() else device
        packed = PackedEngramEmbedding(*weight.shape, config.bits, device=device, dtype=weight.dtype)
        if weight.is_meta:
            session = getattr(getattr(wrapper, "checkpoint_source", None), "session", None)
            if session is None:
                raise ValueError(f"missing checkpoint source for {name}")
            keys = [name + ".weight"]
            if not session.has(keys[0]):
                keys = []
                while session.has(f"{name}.shard_{len(keys)}.weight"):
                    keys.append(f"{name}.shard_{len(keys)}.weight")
            offset = 0
            for key in keys:
                with safe_open(session.shard_path(session.shard_of(key)), framework="pt") as shard:
                    source = shard.get_slice(key)
                    rows, width = source.get_shape()
                    if width != weight.shape[1] or offset + rows > weight.shape[0]:
                        raise ValueError(f"unexpected engram checkpoint shape for {key}")
                    packed.pack(source, config.chunk_rows, compute, offset)
                    offset += rows
            if offset != weight.shape[0]:
                raise ValueError(f"incomplete checkpoint rows for {name}")
        else:
            packed.pack(weight, config.chunk_rows, compute)
        replacements.append((name, packed))
    for name, packed in replacements:
        model.set_submodule(name, packed)
    getattr(model.config, "text_config", model.config).engram_bits = config.bits
