# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded checkpoint views for Inkling 2's mixed ModelOpt expert banks."""

from dataclasses import dataclass
from functools import partial

import torch

from .checkpoint import CheckpointIndexView, InterleavedCheckpointRows, rename_checkpoint_keys, split_checkpoint_rows
from .inkling2_checkpoint_names import release_key
from .mixtral import normalize_expert_index
from .mx import decode_e2m1_rows


@dataclass(frozen=True)
class _ScaledExpertRows:
    name: str
    weights: object
    scales: object
    amax: object
    denominator: object
    expert: int
    dtype = torch.bfloat16

    @property
    def shape(self):
        rows, cols = self.weights.shape
        return rows, cols * (2 if self.amax is not None else 1)

    @property
    def row_bytes(self):
        overhead = 2 if isinstance(self.weights, InterleavedCheckpointRows) else 1
        return overhead * self.shape[1] * self.dtype.itemsize

    def load(self, *, rows=None):
        weight = self.weights.load(rows=rows)
        scales = self.scales.load(rows=rows)
        if self.amax is None:
            factors = scales.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
            dense = weight.float().unflatten(-1, (-1, 32)) * factors
            return dense.flatten(-2).to(self.dtype)
        amax = self.amax.load()[self.expert]
        denominator = self.denominator.load().reshape(())
        if not torch.isfinite(amax) or amax < 0 or not torch.isfinite(denominator) or denominator <= 0:
            raise ValueError(f"{self.name}: invalid NVFP4 global dequantization factors")
        dense = decode_e2m1_rows(weight, scales, torch.float32, block_size=16)
        return (dense * (amax / denominator)).to(self.dtype)


def _slice_experts(refs, key, count, shape, dtype):
    archive = refs.pop(key, None)
    if archive is None or archive.shape != (count, *shape) or archive.dtype != dtype:
        raise ValueError(f"{key}: invalid Inkling 2 expert-bank shape or dtype")
    slices = {key: archive}
    names = [str(i) for i in range(count)]
    split_checkpoint_rows(slices, key, [(name, 1) for name in names], shape, drop_row_axis=True)
    return [slices[name] for name in names]


def _consume_bank(refs, prefix, storage, names, count, rows, width, dtype):
    def key(suffix):
        return f"{prefix}.{storage}_{suffix}"

    nvfp4 = dtype == torch.uint8
    mxfp8 = dtype == torch.float8_e4m3fn
    block = 16 if nvfp4 else 32
    if not (nvfp4 or mxfp8 or dtype in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError(f"{key('weight')}: expected dense, NVFP4, or MXFP8 weights")
    if (nvfp4 or mxfp8) and width % block:
        raise ValueError(f"{key('weight')}: expert inputs do not fit checkpoint blocks")
    weights = _slice_experts(refs, key("weight"), count, (rows, width // (2 if nvfp4 else 1)), dtype)
    scales = [None] * count
    if nvfp4 or mxfp8:
        scales = _slice_experts(refs, key("scales"), count, (rows, width // block),
                                torch.float8_e4m3fn if nvfp4 else torch.uint8)
    amax, denominator = None, None
    if nvfp4:
        amax, denominator = refs.pop(key("amax"), None), refs.pop(key("outer_scale"), None)
        if (
            amax is None or amax.dtype != torch.float32 or amax.shape != (count,)
            or denominator is None or denominator.dtype != torch.float32 or denominator.shape != (1,)
        ):
            raise ValueError(f"{key('weight')}: invalid NVFP4 global dequantization factors")
    for index, (matrix, scale_matrix) in enumerate(zip(weights, scales, strict=True)):
        for part, name in enumerate(names):
            target = f"{prefix}.{index}.{name}.weight"
            if target in refs:
                raise ValueError(f"Conflicting expert projection keys for {target}")
            weight, scale = matrix, scale_matrix
            if len(names) == 2:
                weight = InterleavedCheckpointRows(target, matrix, part)
                if scale_matrix is not None:
                    scale = InterleavedCheckpointRows(target, scale_matrix, part)
            refs[target] = weight if scale is None else _ScaledExpertRows(target, weight, scale, amax, denominator, index)


def normalize_inkling2_index(index, arch, family, *, layers, composite):
    index = rename_checkpoint_keys(index, partial(release_key, composite=composite), family)
    refs = dict(index.refs)
    count, width, inner = arch.n_routed_experts, arch.hidden_size, arch.moe_intermediate_size
    for layer in range(arch.num_hidden_layers):
        prefix = f"{layers}.{layer}.mlp.experts"
        gate, down = refs.get(prefix + ".gate_up_weight"), refs.get(prefix + ".down_weight")
        if gate is None and down is None:
            continue
        if gate is None or down is None or gate.dtype != down.dtype:
            raise ValueError(f"{prefix}: expected matching gate/up and down expert encodings")
        _consume_bank(refs, prefix, "gate_up", ("gate_proj", "up_proj"), count, 2 * inner, width, gate.dtype)
        _consume_bank(refs, prefix, "down", ("down_proj",), count, width, inner, down.dtype)
    if refs.keys() != index.refs.keys():
        index = CheckpointIndexView(refs)
    return normalize_expert_index(index, count, width, inner, family, layers=layers)
