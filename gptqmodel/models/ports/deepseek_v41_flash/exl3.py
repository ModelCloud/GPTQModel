# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Packed EXL3 routed-expert projections for DeepSeek V4.1 Flash.

Routed experts use either the Q4NX codebook (fused ``exl3_moe_coop`` path) or a
standard EXL3 trellis codebook (3inst / mcg / mul1, K in {2, 3}), which runs
through the grouped expert kernels of :mod:`gptqmodel.exllamav3.moe_grouped`.
Either fused path falls back to the per-expert loop when it cannot run.
"""

import math
import weakref
from dataclasses import dataclass

import pcre
import torch

from ....exllamav3.ext import _runtime_op
from ....exllamav3.modules.quant.exl3_lib.quantize import validate_exl3_quantization_geometry
from ....exllamav3.trellis import validate_trellis_k
from ....nn_modules.exllamav3 import ExllamaV3Linear
from ....nn_modules.exllamav3_bf16_kernels import FP16_SAFE_AMAX, try_prescale
from ....nn_modules.exllamav3_torch import ExllamaV3TorchLinear
from ....utils.backend import BACKEND
from ....utils.kernel import resolve_kernel_config


def is_routed_projection(path):
    return pcre.fullmatch(r"layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)", path) is not None


# Routed-expert codebooks the DeepSeek V4.1 EXL3 checkpoint accepts.
ROUTED_CODEBOOKS = ("q4nx", "3inst", "mcg", "mul1")


def make_q4nx_projection(source, path, spec, backend, kernel=None):
    if (not isinstance(spec, dict) or set(spec) != {"bits", "codebook"}
            or spec["codebook"] not in ROUTED_CODEBOOKS):
        raise ValueError(f"Invalid DeepSeek V4.1 EXL3 projection specification for {path}")
    if not is_routed_projection(path) or not getattr(source, "fp4", False):
        raise ValueError(f"DeepSeek V4.1 EXL3 checkpoint cannot replace {path}")
    k, n = source.in_features, source.out_features
    stored_n = validate_exl3_quantization_geometry(k, n, label=path)
    bits, codebook = spec["bits"], spec["codebook"]
    validate_trellis_k(bits, codebook == "mcg", codebook == "mul1", q4nx=codebook == "q4nx")
    tensors = {
        "trellis": torch.empty((k // 16, stored_n // 16, int(bits * 16)), dtype=torch.int16),
        "suh": torch.empty(k, dtype=torch.float16),
        "svh": torch.empty(stored_n, dtype=torch.float16),
    }
    if codebook != "3inst":
        tensors[codebook] = torch.empty((), dtype=torch.int32)
    if backend in (BACKEND.TORCH, BACKEND.EXL3_TORCH):
        return ExllamaV3TorchLinear.from_tensors(in_features=k, out_features=n, name=path, tensors=tensors)
    return V41Q4NXLinear.from_tensors(in_features=k, out_features=n, name=path, tensors=tensors, kernel=kernel)


class V41Q4NXLinear(ExllamaV3Linear):
    _route_owner = None

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in ("trellis", "suh", "svh", "q4nx", "mcg", "mul1", "bias"):
            self._clear_routing_tables()

    def _clear_routing_tables(self):
        owner = self._route_owner() if self._route_owner is not None else None
        if owner is not None:
            owner._q4nx_tables = None

    def clear_weight_cache(self):
        super().clear_weight_cache()
        self._clear_routing_tables()

    def _apply(self, fn, recurse=True):
        self._clear_routing_tables()
        return super()._apply(fn, recurse=recurse)

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_route_owner", None)
        return state

    def post_init(self):
        # A fused layer can consume all packed buffers directly. The ordinary
        # per-projection handle is only built if the projection is called.
        self.clear_weight_cache()
        self._coerce_buffer_dtypes()

    def _needs_torch_fallback(self):
        return (super()._needs_torch_fallback() or torch.version.hip is not None
                or (self.trellis.is_cuda and torch.cuda.get_device_capability(self.trellis.device) < (8, 0)))


def bind_q4nx_routing(model, paths, *, kernel=None):
    exact = resolve_kernel_config(kernel, use_process_default=False).exl3_exact_decode
    for name in {path.partition(".experts.")[0] for path in paths}:
        layer = model.get_submodule(name)
        layer._q4nx_routing = True
        layer._q4nx_forward = routed_q4nx
        layer._q4nx_tables = None
        layer._q4nx_exact_decode = exact


@dataclass(frozen=True)
class _RoutingTables:
    pointers: tuple
    rates: tuple
    experts: tuple
    scale_versions: tuple
    width: int
    intermediate: int
    input_bound: float
    down_scale: float


def _routing_tables(layer, device, width):
    experts = tuple(layer.experts)
    owner = weakref.ref(layer)
    banks = [tuple(getattr(expert, name) for expert in experts) for name in ("gate", "up", "down")]
    for expert in experts:
        expert._route_owner = owner
    for bank in banks:
        for linear in bank:
            if isinstance(linear, V41Q4NXLinear):
                linear._route_owner = owner
    rates = []
    shapes = []
    if any(expert.limit != layer.experts[0].limit for expert in layer.experts):
        return False
    if all(isinstance(linear, V41Q4NXLinear) and getattr(linear, "q4nx", None) is None
           for bank in banks for linear in bank):
        return _grouped_tables(banks, experts, device, width, layer._q4nx_exact_decode)
    for bank in banks:
        first = bank[0]
        if not isinstance(first, V41Q4NXLinear) or first.trellis is None:
            return False
        shape = tuple(first.trellis.shape)
        if len(shape) != 3 or shape[-1] not in (40, 48, 56):
            return False
        k, n = shape[0] * 16, shape[1] * 16
        if any(
            not isinstance(linear, V41Q4NXLinear)
            or linear.q4nx is None or linear.bias is not None
            or linear.in_features != k or linear.out_features != n
            or linear.trellis.dtype != torch.int16
            or tuple(linear.trellis.shape) != shape
            or any(t is None or t.device != device or not t.is_contiguous()
                   for t in (linear.trellis, linear.suh, linear.svh))
            or any(t.dtype != torch.float16 or t.shape != (width,)
                   for t, width in ((linear.suh, k), (linear.svh, n)))
            or any(t.data_ptr() % 16 for t in (linear.trellis, linear.suh, linear.svh))
            for linear in bank
        ):
            return False
        rates.append(shape[-1] / 16)
        shapes.append((k, n))
    k, intermediate = shapes[0]
    if k != width or shapes[1] != shapes[0] or shapes[2] != (intermediate, width) or rates[0] != rates[1]:
        return False
    scales = [tuple(linear.suh for linear in bank) for bank in banks]
    maxima = torch.stack([torch.stack(bank).abs().amax() for bank in scales]).tolist()
    if not all(math.isfinite(value) for value in maxima):
        return False
    versions = tuple((t, t._version) for bank in scales for t in bank if not t.is_inference())
    # Allocate the immutable pointer tables once. The projections remain the
    # owners of packed weights and sign vectors. Device moves and reassignment
    # invalidate the tables before the next launch.
    pointers = torch.tensor(
        [[getattr(linear, leaf).data_ptr() for linear in bank]
         for bank in banks for leaf in ("trellis", "suh", "svh")],
        dtype=torch.int64, device=device,
    )
    return _RoutingTables(
        tuple(pointers.unbind(0)), tuple(rates), experts, versions, width, intermediate,
        FP16_SAFE_AMAX / max(1.0, *maxima[:2]), max(1.0, maxima[2]),
    )


@dataclass(frozen=True)
class _GroupedTables:
    grouped: object
    experts: tuple
    scale_versions: tuple
    width: int
    exact: bool


def _grouped_tables(banks, experts, device, width, exact):
    """Pointer tables for standard-codebook (3inst / mcg / mul1) routed experts."""

    from ....exllamav3.moe_grouped import build_grouped_experts

    if any(linear.bias is not None or linear.trellis is None or linear.trellis.is_meta
           for bank in banks for linear in bank):
        return False
    grouped = build_grouped_experts(*banks, device)
    if grouped is None or grouped.hidden != width:
        return False
    versions = tuple((linear.suh, linear.suh._version) for bank in banks for linear in bank
                     if not linear.suh.is_inference())
    return _GroupedTables(grouped, experts, versions, width, exact)


def _routed_grouped(tables, x, indices, weights, limit, activation_bound):
    from ....exllamav3.moe_grouped import grouped_experts_forward

    if tables.grouped.workspace.device != x.device:
        return None
    return grouped_experts_forward(
        tables.grouped, x, indices, weights, limit=limit, activation_bound=activation_bound,
        exact=tables.exact,
    )


def routed_q4nx(layer, x, indices, weights):
    if (x.dtype != torch.bfloat16 or x.numel() == 0 or not x.is_cuda
            or torch.version.hip is not None or x.requires_grad or weights.requires_grad):
        return None
    limit = layer.experts[0].limit
    topk = indices.size(1)
    # A normalized route weight is at most abs(scale). The negative SiLU
    # lobe has magnitude below 0.279 and the up value is clamped symmetrically.
    # Allow headroom for BF16 rounding before the down input rotation.
    activation_bound = max(limit, 0.279) * limit * abs(layer.router.scale)
    if (not layer.router.normalize or topk <= 1 or topk > 16 or limit <= 0
            or not activation_bound <= FP16_SAFE_AMAX / 2):
        return None
    tables = layer._q4nx_tables
    if tables and (
        tables.experts != tuple(layer.experts)
        or any(t._version != version for t, version in tables.scale_versions)
    ):
        tables = None
    if tables is None:
        if torch.cuda.get_device_capability(x.device) < (8, 0) or torch.cuda.is_current_stream_capturing():
            return None
        tables = _routing_tables(layer, x.device, x.size(1))
        layer._q4nx_tables = tables
    if tables is False:
        return None
    if isinstance(tables, _GroupedTables):
        return _routed_grouped(tables, x, indices, weights, limit, activation_bound)

    if (tables.pointers[0].device != x.device or tables.width != x.size(1)
            or not activation_bound * tables.down_scale <= FP16_SAFE_AMAX / 2):
        return None
    op = _runtime_op("exl3_moe_coop")
    # Keep the expert-ID accumulation order of V41MoE's reference loop.
    ordered, order = indices.sort(dim=1)
    weights = weights.gather(1, order)
    width, intermediate = tables.width, tables.intermediate
    # Preallocate one output and prescale each native chunk's rows, so the
    # FP16 prescale plane and the FP32 result never overlap at full-batch size.
    rows_total = x.size(0)
    out = torch.empty((rows_total, width), dtype=torch.float32, device=x.device)
    chunk_rows = 256 // topk
    for start in range(0, rows_total, chunk_rows):
        stop = min(start + chunk_rows, rows_total)
        prepared = try_prescale(x[start:stop].contiguous(), bound=tables.input_bound)
        if prepared is None:
            return None
        rows, scale = prepared
        ids = ordered[start:stop]
        rw = weights[start:stop]
        capacity = min(256, max(32, 2 * ids.numel()))
        had_g, had_u = rows.new_empty((2, capacity, width)).unbind(0)
        gu_g, gu_u = rows.new_empty((2, capacity, intermediate), dtype=torch.float32).unbind(0)
        act = rows.new_empty((capacity, intermediate))
        down = rows.new_empty((capacity, width), dtype=torch.float32)
        count = capacity * (intermediate // 128 + 2) + rows.size(0) * (width // 128) + 3
        counters = rows.new_zeros((count,), dtype=torch.int32)
        op(
            rows, ids, rw, -1, -1, width, *tables.pointers, None, None, None, *tables.rates,
            False, False, 0, limit, True, had_g, had_u, gu_g, gu_u, act,
            down, counters, out[start:stop], q4nx=True, flash_input_scale=scale,
        )
    return out
