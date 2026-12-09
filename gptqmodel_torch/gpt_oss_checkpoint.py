# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded GPT-OSS views for published, fused dense, and split expert weights."""

from dataclasses import dataclass, replace

import torch

from .checkpoint import _FLOAT_TYPES, CheckpointIndexView, TransposedCheckpointWeight
from .mx import decode_e8m0_e2m1


@dataclass(frozen=True)
class _MxWeight:
    name: str
    blocks: object
    exponents: object

    @property
    def shape(self):
        rows, blocks = self.exponents.shape
        return rows, blocks * 32

    dtype = torch.bfloat16

    @property
    def row_bytes(self):
        return self.shape[1] * self.dtype.itemsize

    def load(self, *, rows=None):
        return decode_e8m0_e2m1(self.blocks.load(rows=rows), self.exponents.load(rows=rows), self.dtype)


@dataclass(frozen=True)
class _InterleavedRows:
    name: str
    source: object
    offset: int

    @property
    def shape(self):
        return (self.source.shape[0] // 2, *self.source.shape[1:])

    @property
    def dtype(self):
        return self.source.dtype

    @property
    def row_bytes(self):
        return 2 * self.source.shape[1] * self.dtype.itemsize

    def load(self, *, rows=None):
        rows = rows or (0, self.shape[0])
        return self.source.load(rows=(rows[0] * 2, rows[1] * 2))[self.offset::2].contiguous()


def _split_bank(ref, count, tail, dtypes):
    if ref.shape != (count, *tail) or ref.dtype not in dtypes:
        raise ValueError(f"Invalid GPT-OSS expert bank {ref.name}: {ref.shape}, {ref.dtype}")
    size = ref.wire.nbytes // count
    begin = ref.wire.begin
    return [replace(ref, wire=ref.wire._replace(shape=tail, begin=begin + i * size, end=begin + (i + 1) * size))
            for i in range(count)]


def _normalize_bank(refs, bank, count, inputs, outputs, *, native, interleaved):
    layout = {name: refs.pop(f"{bank}{suffix}", None) for name, suffix in (
        ("weight", ""), ("bias", "_bias"), ("blocks", "_blocks"), ("scales", "_scales"),
    )}
    bias = layout["bias"]
    if not any(value is not None for value in layout.values()):
        return
    mx = layout["blocks"] is not None or layout["scales"] is not None
    parts = ("blocks", "scales") if mx else ("weight",)
    if bias is None or any(layout[key] is None for key in parts) or (mx and layout["weight"] is not None) or (native and not mx):
        raise ValueError(f"Incomplete or conflicting GPT-OSS expert bank {bank}")
    if mx:
        if inputs % 32:
            raise ValueError(f"Invalid MXFP4 input width for {bank}")
        blocks = _split_bank(layout["blocks"], count, (outputs, inputs // 32, 16), (torch.uint8,))
        scales = _split_bank(layout["scales"], count, (outputs, inputs // 32), (torch.uint8,))
    else:
        weights = _split_bank(layout["weight"], count, (inputs, outputs), _FLOAT_TYPES)
    biases = _split_bank(bias, count, (outputs,), _FLOAT_TYPES)
    owner, _, projection = bank.rpartition(".")
    for expert, bias_ref in enumerate(biases):
        prefix = f"{owner}.{expert}."
        if native:
            views = {projection: {"blocks": blocks[expert], "scales": scales[expert], "bias": bias_ref}}
        else:
            name = f"{prefix}{projection}.weight"
            weight = _MxWeight(name, blocks[expert], scales[expert]) if mx else TransposedCheckpointWeight(name, weights[expert])
            if interleaved:
                views = {
                    name: {
                        "weight": _InterleavedRows(f"{prefix}{name}.weight", weight, offset),
                        "bias": _InterleavedRows(f"{prefix}{name}.bias", bias_ref, offset),
                    }
                    for offset, name in enumerate(("gate_proj", "up_proj"))
                }
            else:
                views = {projection: {"weight": weight, "bias": bias_ref}}
        for name, tensors in views.items():
            for part, ref in tensors.items():
                key = f"{prefix}{name}.{part}"
                if key in refs:
                    raise ValueError(f"Conflicting GPT-OSS checkpoint keys for {key}")
                refs[key] = ref


def normalize_expert_banks(index, config, *, native):
    refs = dict(index.refs)
    width, inner = config["hidden_size"], config["intermediate_size"]
    count = config["num_local_experts"]
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}.mlp.experts."
        _normalize_bank(refs, prefix + "gate_up_proj", count, width, 2 * inner, native=native, interleaved=True)
        _normalize_bank(refs, prefix + "down_proj", count, inner, width, native=native, interleaved=False)
    return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
