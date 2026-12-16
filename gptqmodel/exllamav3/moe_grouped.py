# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Grouped EXL3 routed-expert kernels over per-expert EXL3 projections.

Every routed expert keeps GPTQModel's EXL3 storage (``trellis`` int16
``[in/16, out/16, 16K]``, ``suh``/``svh`` fp16 and the codebook marker) for its
``gate``, ``up`` and ``down`` projections. :func:`build_grouped_experts` checks
that the experts share one geometry and codebook and builds int64 pointer tables
once, so a single native launch per projection stage can address every expert.
No weight is copied or re-packed.

:func:`grouped_experts_forward` runs the routed SwiGLU experts of one MoE layer:

* up to 64 routed (token, expert) pairs: stream-K grouped GEMV (decode);
* more pairs: grouped tensor-core GEMM over an expert plan (prefill).

The result equals the reference loop ``sum_j bf16(down_e(bf16(silu(gate_e(x)) *
up_e(x) * w_j)))`` summed in fp32 in slot order, where each projection output
is rounded to BF16 as the per-projection modules do. ``exact=False`` (default)
lets the decode kernels multiply the unrounded codebook values (pair-sum for
3inst/mcg, integer-h for mul1); ``exact=True`` decodes every weight to the
bit-exact fp16 value. The prefill GEMMs always decode exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from ..nn_modules.exllamav3_bf16_kernels import FP16_SAFE_AMAX, try_prescale
from .ext import _runtime_op


CODEBOOK_IDS = {"3inst": 0, "mcg": 1, "mul1": 2}
DECODE_MAX_PAIRS = 64
# Exact power-of-two prescale of the rotated gate/up input: EXL3's suh carries
# the global weight scale (|suh| ~ 0.02 on real experts), so unscaled rotated
# activations reach FP16 subnormals for small inputs.
GATE_UP_PRESCALE = 16.0


@dataclass(frozen=True)
class GroupedEXL3Experts:
    """Pointer tables over the experts' EXL3 tensors (owners keep the storage)."""

    pointers: tuple
    K: int
    codebook: int
    hidden: int
    intermediate: int
    gate_up_suh_max: float
    down_suh_max: float
    workspace: torch.Tensor
    owners: tuple


def _projection_tensors(module):
    """Return (trellis, suh, svh, codebook name) or None for unsupported projections."""

    from .modules.quant.exl3 import LinearEXL3

    if isinstance(module, LinearEXL3):
        if module.q4nx or module.r4nx or module.bias is not None:
            return None
        mcg, mul1 = module.mcg, module.mul1
    else:
        from ..nn_modules.exllamav3 import ExllamaV3Linear

        if not isinstance(module, ExllamaV3Linear):
            return None
        if any(getattr(module, name, None) is not None for name in ("q4nx", "r4nx", "bias")):
            return None
        mcg = getattr(module, "mcg", None) is not None
        mul1 = getattr(module, "mul1", None) is not None
    if mcg and mul1:
        return None
    trellis, suh, svh = module.trellis, module.suh, module.svh
    if trellis is None or suh is None or svh is None:
        return None
    return trellis, suh, svh, "mcg" if mcg else "mul1" if mul1 else "3inst"


def build_grouped_experts(
    gates: Sequence, ups: Sequence, downs: Sequence, device: torch.device
) -> Optional[GroupedEXL3Experts]:
    """Validate the experts' projections and build the pointer tables, or ``None``."""

    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 0):
        return None
    if not (len(gates) == len(ups) == len(downs) > 0):
        return None
    banks = []
    codebooks = set()
    rates = set()
    for bank in (gates, ups, downs):
        entries = []
        for module in bank:
            found = _projection_tensors(module)
            if found is None:
                return None
            trellis, suh, svh, codebook = found
            if (
                trellis.dtype != torch.int16 or trellis.dim() != 3 or trellis.shape[-1] not in (32, 48)
                or suh.dtype != torch.float16 or svh.dtype != torch.float16
                or suh.dim() != 1 or svh.dim() != 1
                or suh.numel() != trellis.shape[0] * 16 or svh.numel() != trellis.shape[1] * 16
                or any(t.device != device or not t.is_contiguous() or t.data_ptr() % 16 for t in (trellis, suh, svh))
            ):
                return None
            codebooks.add(codebook)
            rates.add(trellis.shape[-1] // 16)
            entries.append((trellis, suh, svh))
        banks.append(entries)
    if len(codebooks) != 1 or len(rates) != 1:
        return None
    shapes = [{tuple(t.shape) for t, _, _ in bank} for bank in banks]
    if any(len(s) != 1 for s in shapes):
        return None
    (gate_shape,), (up_shape,), (down_shape,) = shapes
    hidden, intermediate = gate_shape[0] * 16, gate_shape[1] * 16
    if up_shape != gate_shape or (down_shape[0] * 16, down_shape[1] * 16) != (intermediate, hidden):
        return None
    if hidden % 256 or intermediate % 128:
        return None
    gate_up = torch.stack([suh.abs().amax() for bank in banks[:2] for _, suh, _ in bank]).amax()
    down = torch.stack([suh.abs().amax() for _, suh, _ in banks[2]]).amax()
    maxima = torch.stack((gate_up, down)).float().tolist()
    if not all(math.isfinite(value) and value > 0 for value in maxima):
        return None
    pointers = torch.tensor(
        [[t.data_ptr() for t in leaf] for bank in banks for leaf in zip(*bank, strict=True)],
        dtype=torch.int64, device=device,
    )
    workspace_len = int(_runtime_op("exl3_moe_grouped_workspace_len")(hidden, intermediate))
    return GroupedEXL3Experts(
        pointers=tuple(pointers.unbind(0)),
        K=rates.pop(),
        codebook=CODEBOOK_IDS[codebooks.pop()],
        hidden=hidden,
        intermediate=intermediate,
        gate_up_suh_max=maxima[0],
        down_suh_max=maxima[1],
        workspace=torch.zeros(workspace_len, dtype=torch.int32, device=device),
        owners=tuple(t for bank in banks for entry in bank for t in entry),
    )


def down_prescale(experts: GroupedEXL3Experts, activation_bound: float) -> Optional[float]:
    """Power-of-two prescale keeping the rotated down input inside FP16, or ``None``."""

    if not activation_bound > 0 or not math.isfinite(activation_bound):
        return None
    room = FP16_SAFE_AMAX / 2 / (activation_bound * experts.down_suh_max)
    if room < 2.0 ** -8:
        return None
    return float(2.0 ** min(8, math.floor(math.log2(room))))


def grouped_experts_forward(
    experts: GroupedEXL3Experts,
    x: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    *,
    limit: float,
    activation_bound: float,
    exact: bool = False,
    mode: int = 0,
) -> Optional[torch.Tensor]:
    """Routed SwiGLU experts of one layer, fp32 ``[tokens, hidden]``, or ``None`` to fall back.

    ``indices``/``weights`` are ``[tokens, top_k]``; each token's slots are summed in
    ascending expert order. ``activation_bound`` bounds ``|silu(gate) * up * weight|``.
    """

    if (x.dim() != 2 or x.size(1) != experts.hidden or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16) or indices.shape != weights.shape
            or indices.dim() != 2 or indices.size(0) != x.size(0)):
        return None
    ps2 = down_prescale(experts, activation_bound)
    if ps2 is None:
        return None
    prepared = try_prescale(x.contiguous(), bound=FP16_SAFE_AMAX / (GATE_UP_PRESCALE * experts.gate_up_suh_max))
    if prepared is None:
        return None
    native_input, scales = prepared
    topk = indices.size(1)
    ordered, order = indices.sort(dim=1, stable=True)
    route = weights.gather(1, order).float().contiguous().view(-1)
    eid = ordered.to(torch.int32).contiguous().view(-1)
    out = torch.empty((x.size(0), experts.hidden), dtype=torch.float32, device=x.device)
    _runtime_op("exl3_moe_grouped")(
        native_input, scales.float().contiguous().view(-1), eid, route, topk, experts.intermediate,
        *experts.pointers, experts.K, experts.codebook, bool(exact), float(limit),
        GATE_UP_PRESCALE, ps2, experts.workspace, out, int(mode),
    )
    return out


def grouped_experts_probe(
    experts: GroupedEXL3Experts,
    x: torch.Tensor,
    indices: torch.Tensor,
    h: torch.Tensor,
    *,
    activation_bound: float,
    exact: bool = False,
    mode: int = 1,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Unrounded per-pair projection outputs of the grouped kernels (operator tests).

    Returns ``gu`` fp32 ``[tokens * top_k, 2 * intermediate]`` (``x[t] @ [W_gate | W_up]``)
    and ``y`` fp32 ``[tokens * top_k, hidden]`` (``h @ W_down``), pair ``p = t * top_k + j``,
    computed by the decode (``mode=1``) or prefill (``mode=2``) kernels.
    """

    ps2 = down_prescale(experts, activation_bound)
    prepared = try_prescale(x.contiguous(), bound=FP16_SAFE_AMAX / (GATE_UP_PRESCALE * experts.gate_up_suh_max))
    if ps2 is None or prepared is None:
        return None
    native_input, scales = prepared
    pairs = indices.numel()
    gu = torch.empty((pairs, 2 * experts.intermediate), dtype=torch.float32, device=x.device)
    y = torch.empty((pairs, experts.hidden), dtype=torch.float32, device=x.device)
    _runtime_op("exl3_moe_grouped_probe")(
        native_input, scales.float().contiguous().view(-1), indices.to(torch.int32).contiguous().view(-1),
        h.to(torch.bfloat16).contiguous(), indices.size(1), experts.intermediate, *experts.pointers,
        experts.K, experts.codebook, bool(exact), GATE_UP_PRESCALE, ps2, experts.workspace, gu, y, int(mode),
    )
    return gu, y


__all__ = [
    "CODEBOOK_IDS",
    "DECODE_MAX_PAIRS",
    "GroupedEXL3Experts",
    "build_grouped_experts",
    "down_prescale",
    "grouped_experts_forward",
    "grouped_experts_probe",
]
