# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FITQ weight quantizer (Hessian LDLQ over trellis-coded 16x16 tiles).

FITQ (https://github.com/Morrowmake/fitq) publishes its decoder only. This
encoder is GPT-QModel's:

1. Rotate the weight into the FITQ stored basis ``W~ = V W U^T`` (sign flip +
   block Hadamard on both sides, §7) and the Hessian into ``H~ = U H U^T``.
   The output rotation leaves ``tr(E H E^T)`` unchanged.
2. Give every output row an fp16 scale ``s_row`` (its RMS times a factor
   from ``scale_grid``). A scale that does not fit fp16 is rejected: the
   format stores fp16 row scales, so clamping one would silently distort
   every weight in that row.
3. Walk the input columns in 16-wide blocks (one column of tiles). Each tile
   is encoded with a tail-biting beam search (`fitq_codec` / native kernel),
   and the block's error is fed into the remaining columns through the
   Cholesky factor of ``H~^{-1}`` (block LDLQ, i.e. GPTQ with 16-column
   vector steps).
"""

from __future__ import annotations

import math
import threading
import time
from contextlib import nullcontext as _nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

from ..quantization.config import FITQConfig, fitq_code_name
from ..utils.fallback import should_use_fallback
from ..utils.kernel import resolve_kernel_config
from ..utils.logger import setup_logger
from ..utils.quant_metrics import relative_error_from_energies
from ..utils.triangular import solve_triangular as _solve_triangular
from . import fitq_codec as codec
from .gptq import native_correction_precision, recover_damped_hessian_factor
from .quantizer import _neutralize_dead_columns
from .tetra import Tetra


log = setup_logger()

MAX_ROT_IN = 4096
MAX_ROT_OUT = 128

# The checkpoint stores the FP16 bits, including positive subnormal scales.
_FP16_MIN_POSITIVE = 2.0 ** -24

# Beam width used to rank a ``scale_grid`` before the full-width encode. The
# proxy keeps the code and the block LDLQ error feedback, which a closed-form
# codebook estimate misses, at a fraction of the full search cost.
_SCALE_PROXY_KEEP = 4
# A full score this close to the proxy's first pick is treated as a tie: the
# proxy is not materially wrong, so the remaining points are not re-scored.
# The refit experiment moved the proxy by ~4% with no model-level change, so a
# 2% gap is well inside the noise this search is meant to optimize.
_SCALE_FALLBACK_TOLERANCE = 0.02

_STREAMS = threading.local()

# Upper bound on the transient error-feedback product. The decoded output is
# already one full-size matrix; chunking the product keeps the encoder's extra
# scratch bounded instead of allocating another full-size matrix per column.
_FEEDBACK_CHUNK_BYTES = 16 << 20

# Row-scale refitting only needs independent per-row reductions. Bound the
# FP64 workspace to one chunk instead of allocating several full-size matrices
# for every scale candidate.
_REFIT_CHUNK_ELEMS = 1 << 20


def _worker_stream(device: torch.device) -> Optional[torch.cuda.Stream]:
    """One CUDA stream per (worker thread, device).

    An LDLQ block column of an expert matrix is only a few dozen tiles, far
    below one wave. The looper quantizes several modules per device at once;
    private streams let their encoder launches overlap instead of queueing on
    the shared default stream.
    """

    if device.type != "cuda":
        return None
    streams = getattr(_STREAMS, "by_device", None)
    if streams is None:
        streams = _STREAMS.by_device = {}
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = streams.get(index)
    if stream is None:
        stream = streams[index] = torch.cuda.Stream(device=index)
    return stream


@dataclass
class FITQQuantResult:
    """Checkpoint payload of one FITQ ``packed`` record."""

    code: str
    unit: float
    streams: torch.Tensor            # [(N/16)*(K/16), W] int32, row-major tile order
    s_row: torch.Tensor              # [N] float16
    sign_in: torch.Tensor            # [ceil(K/32)] int32 (zeros when rot_in == 1)
    sign_out: torch.Tensor           # [ceil(N/32)] int32 (zeros when rot_out == 1)
    rot_in: int
    rot_out: int
    quantized_weight: Optional[torch.Tensor] = None
    stats: Dict[str, Any] = field(default_factory=dict)


def fitq_rotation_blocks(rows: int, columns: int) -> Tuple[int, int]:
    """FITQ converter rule (§7.2): largest power of two dividing K (capped at the
    engine must-support 4096) and min(128, largest power of two dividing N)."""

    return codec.largest_pow2_divisor(columns, MAX_ROT_IN), codec.largest_pow2_divisor(rows, MAX_ROT_OUT)


def fitq_signs(n: int, seed: int, side: str) -> torch.Tensor:
    """Deterministic ±1 vector. Input signs depend only on (seed, width), so every
    module reading the same activation (an input group, §7.3) shares one vector."""

    salt = 0x5155 if side == "in" else 0x7A3D
    return codec.random_signs(n, (int(seed) * 1_000_003 + n * 131 + salt) & 0x7FFFFFFFFFFF)


def encode_tiles(
    targets: torch.Tensor, code: codec.FITQCode, keep: int, *, warmup: int = 16, isa: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode q-domain ring targets ``[R, 256]`` -> (words int32 [R, W], q uint8 [R, 256]).

    ``isa`` caps the CPU encoder path: ``None``/``-1`` selects the best
    available path, ``0`` caps it at scalar, ``1`` at AVX2 and ``2`` at AVX-512.
    """

    if isa is None:
        isa = -1
    elif isinstance(isa, bool) or not isinstance(isa, int) or isa not in (-1, 0, 1, 2):
        raise ValueError("encode_tiles: `isa` must be -1, 0, 1, or 2")

    from ..utils.fitq import native_ops

    ops = native_ops(targets.device) if targets.is_cuda else None
    if ops is not None:
        family = 0 if not code.split else (1 if code.is_q2 else 2)
        per_parent = max(1, min(16, 4096 // keep))
        words, q = ops.encode(
            targets.contiguous().to(torch.float32),
            code.L,
            code.trellis_kS,
            family,
            code.sc,
            code.delta,
            code.f_bits,
            int(keep),
            per_parent,
            int(warmup),
        )
        return words, q
    if targets.device.type == "cpu":
        from ..utils.fitq_cpu import cpu_ops

        cpu = cpu_ops()
        if cpu is not None:
            family = 0 if not code.split else (1 if code.is_q2 else 2)
            per_parent = max(1, min(16, 4096 // keep))
            return cpu.encode(
                targets.contiguous().to(torch.float32), code.L, code.trellis_kS, family, code.sc, code.delta,
                code.f_bits, int(keep), per_parent, int(warmup), isa,
            )
    words, q = codec.encode_rings_reference(targets.to(torch.float32), code, keep=keep, warmup_steps=warmup)
    return codec.to_int32_words(words), q


@torch.no_grad()
def fitq_ldlq(
    weight_rot: torch.Tensor,
    factor: Optional[torch.Tensor],
    s_row: torch.Tensor,
    code: codec.FITQCode,
    unit: float,
    keep: int,
    *,
    compensate: bool = True,
    isa: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block LDLQ in the rotated basis. Returns (streams int32 [tiles, W], decoded W~q fp32).

    ``compensate=False`` encodes each 16-column block independently and ignores
    ``factor``; it is the data-independent fallback used when calibration
    coverage is below the configured threshold.
    """

    if compensate and factor is None:
        raise ValueError("fitq_ldlq: `factor` is required when compensation is enabled.")

    rows, columns = weight_rot.shape
    tile_rows, tile_cols = rows // codec.TILE, columns // codec.TILE
    # The decoded output doubles as the working buffer: each 16-column block is
    # read for its residual and then overwritten with its decoded value. This
    # keeps one full-size matrix instead of a separate `working` clone.
    decoded = weight_rot.clone()
    streams = torch.empty((tile_rows, tile_cols, code.W), dtype=torch.int32, device=weight_rot.device)
    s32 = s_row.to(torch.float32).unsqueeze(1)
    centre = torch.tensor(code.centre, dtype=torch.float32, device=weight_rot.device)
    unit_t = torch.tensor(unit, dtype=torch.float32, device=weight_rot.device)
    chunk_cols = max(codec.TILE, _FEEDBACK_CHUNK_BYTES // max(1, rows * 4))
    chunk_cols = (chunk_cols // codec.TILE) * codec.TILE or codec.TILE
    for j in range(tile_cols):
        start, end = j * codec.TILE, (j + 1) * codec.TILE
        block = decoded[:, start:end]
        targets = (block / s32) / unit_t + centre
        rings = targets.reshape(tile_rows, codec.TILE_VALUES)
        words, q = encode_tiles(rings, code, keep, isa=isa)
        streams[:, j] = words
        dq = ((q.reshape(rows, codec.TILE).to(torch.float32) - centre) * unit_t) * s32
        feedback = compensate and end < columns
        if feedback:
            error = block - dq
        decoded[:, start:end] = dq
        if feedback:
            scaled = _solve_triangular(factor[start:end, start:end].t(), error.t(), upper=False).t()
            for c0 in range(end, columns, chunk_cols):
                c1 = min(c0 + chunk_cols, columns)
                decoded[:, c0:c1] -= scaled @ factor[start:end, c0:c1]
    return streams.reshape(tile_rows * tile_cols, code.W), decoded


@torch.no_grad()
def refit_row_scales(
    weight_rot: torch.Tensor,
    decoded: torch.Tensor,
    s_row: torch.Tensor,
    hessian_rot: torch.Tensor,
) -> torch.Tensor:
    """Closed-form row scales for fixed codes.

    With the codes chosen, row ``r`` decodes to ``s_r * c_r`` (``c_r`` = the
    centred code values times ``unit``). The proxy error
    ``(w_r - s c_r) H (w_r - s c_r)^T`` of a row depends only on its own
    scale, so ``s_r* = (w_r H c_r^T) / (c_r H c_r^T)``. Returns fp16 scales.
    """

    h = hessian_rot.to(torch.float64)
    scales = s_row.to(torch.float64)
    rows, columns = weight_rot.shape
    chunk_rows = max(1, _REFIT_CHUNK_ELEMS // max(1, columns))
    refit = torch.empty(rows, dtype=torch.float64, device=weight_rot.device)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        base = scales[start:end]
        codes = decoded[start:end].to(torch.float64) / base.unsqueeze(1)
        ch = codes @ h
        num = (weight_rot[start:end].to(torch.float64) * ch).sum(1)
        den = (codes * ch).sum(1)
        row_refit = torch.where(den > 0, num / den.clamp_min(1e-300), base)
        refit[start:end] = torch.where(row_refit > 0, row_refit, base)
    # Do not clamp the upper end: a refit above the fp16 maximum is not
    # representable in the stored format, and the caller must drop that
    # candidate instead of accepting a silently saturated scale. At the lower
    # end use the smallest positive FP16 value to keep the decoder's scale
    # positive. The final error check rejects inappropriate reconstruction.
    return refit.clamp_min(_FP16_MIN_POSITIVE).to(torch.float16)


def _rotate_input_hessian(hessian: torch.Tensor, signs: torch.Tensor, block: int) -> torch.Tensor:
    right = codec.rotate(hessian, signs, block)
    return codec.rotate(right.T, signs, block).T.contiguous()


def hessian_error(error: torch.Tensor, hessian: torch.Tensor, reference: torch.Tensor) -> float:
    """Score a candidate in FP64. An invalid energy cannot win the grid search."""
    metric = hessian.double()
    energies = []
    for matrix in (error, reference):
        energy = metric.new_zeros(())
        for block in matrix.split(max(1, (1 << 20) // matrix.shape[1])):
            wide = block.double()
            energy += ((wide @ metric) * wide).sum()
        energies.append(float(energy))
    numerator, denominator = energies
    if not all(math.isfinite(value) and value >= 0 for value in energies):
        return math.inf
    return relative_error_from_energies(numerator, denominator)


def _proxy_scale_error(
    weight_rot: torch.Tensor,
    factor: Optional[torch.Tensor],
    s_row: torch.Tensor,
    code: codec.FITQCode,
    unit: float,
    keep: int,
    hessian_diagonal: torch.Tensor,
    isa: Optional[int] = None,
) -> float:
    """Rank one ``scale_grid`` candidate with a reduced-beam encode.

    A closed-form codebook proxy cannot see the block LDLQ error feedback, so it
    can rank a worse row scale first. Encoding with a narrow beam keeps the code
    and the feedback in the estimate; weighting the weight error by the Hessian
    diagonal aligns it with the full score without repeating the
    ``rows * columns^2`` quadratic form for every candidate.
    """

    probe_keep = max(1, min(int(keep), _SCALE_PROXY_KEEP))
    _, decoded = fitq_ldlq(
        weight_rot,
        factor,
        s_row,
        code,
        unit,
        probe_keep,
        compensate=factor is not None,
        isa=isa,
    )
    delta = decoded - weight_rot
    total = 0.0
    for block in delta.split(max(1, (1 << 20) // delta.shape[1])):
        total += float((block.square() * hessian_diagonal).sum())
    return total


class FITQ(Tetra):
    """FITQ quantizer for one ``nn.Linear`` / ``transformers.Conv1D``.

    Reuses Tetra's float64 Hessian accumulation (``add_batch``,
    ``materialize_hessian``, shared-input adoption) and replaces the solve.
    """

    def __init__(self, module, qcfg: Optional[FITQConfig] = None, bits: Any = None):
        super().__init__(module, qcfg=qcfg if qcfg is not None else FITQConfig())
        self.bits = self.qcfg.bits if bits is None else bits
        self.code = codec.get_code(fitq_code_name(self.bits))

    @torch.no_grad()
    def quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        target_dtype: Optional[torch.dtype] = None,
        *,
        owns_hessian: bool = False,
    ) -> Tuple[FITQQuantResult, float]:
        # Keep FP32 LDLQ feedback and scale selection independent of ambient
        # inference autocast, just as Tetra's solver does.
        with native_correction_precision(weight.device, hessian.device):
            return self._quantize_weight(
                weight, hessian, target_dtype, owns_hessian=owns_hessian,
            )

    def _quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        target_dtype: Optional[torch.dtype],
        *,
        owns_hessian: bool,
    ) -> Tuple[FITQQuantResult, float]:
        target_dtype = self._target_dtype() if target_dtype is None else target_dtype
        qcfg = self.qcfg
        code = self.code
        device = weight.device
        rows, columns = weight.shape
        isa = resolve_kernel_config(qcfg, use_process_default=False).fitq_cpu_isa
        if rows % codec.TILE or columns % codec.TILE:
            raise ValueError(
                f"FITQ: `{self.name}` has shape [{rows}, {columns}]; packed FITQ matrices need both "
                "dimensions to be multiples of 16."
            )
        started = time.time()
        self.fallback_used = False
        fallback_requested = should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )
        if fallback_requested:
            self.fallback_used = True
            log.warn(
                f"FITQ: `{self.name}` observed {self.nsamples} calibration tokens, below the "
                f"configured fallback {self.fallback!r}; encoding each block independently "
                "without Hessian compensation."
            )
            factor = None
            used_damp = 0.0
            hessian_metric = torch.eye(columns, dtype=torch.float32, device=device)
            weight = weight.to(torch.float32).clone()
        else:
            hessian = hessian.to(device=device, dtype=torch.float64)
            if not owns_hessian:
                hessian = hessian.clone()
            if not self._hessian_is_usable(hessian):
                log.warn(
                    f"FITQ: `{self.name}` has no usable Hessian (samples={self.nsamples}); using the identity."
                )
                hessian = torch.eye(columns, dtype=torch.float64, device=device)
                self.fallback_used = True
            weight = weight.to(torch.float32).clone()
            dead = _neutralize_dead_columns(hessian, weight)

        rot_in, rot_out = fitq_rotation_blocks(rows, columns)
        sign_in = fitq_signs(columns, qcfg.rotation_seed, "in").to(device)
        sign_out = fitq_signs(rows, qcfg.rotation_seed, "out").to(device)
        keep = int(qcfg.keep) if qcfg.keep is not None else code.default_keep
        unit = code.default_unit

        # An all-zero (or fully dead-column) weight has an exact zero record:
        # any non-zero code would be amplified by the fp16 scale floor.
        if not bool(torch.any(weight)):
            tile_rows, tile_cols = rows // codec.TILE, columns // codec.TILE
            return (
                FITQQuantResult(
                    code=code.name,
                    unit=unit,
                    streams=torch.zeros((tile_rows * tile_cols, code.W), dtype=torch.int32),
                    s_row=torch.zeros(rows, dtype=torch.float16),
                    sign_in=codec.pack_signs(sign_in).cpu(),
                    sign_out=codec.pack_signs(sign_out).cpu(),
                    rot_in=rot_in,
                    rot_out=rot_out,
                    quantized_weight=torch.zeros((rows, columns), dtype=target_dtype, device=device),
                    stats={
                        "fallback": self.fallback_used,
                        "damp": 0.0,
                        "keep": keep,
                        "scale_factor": None,
                        "scale_search": qcfg.scale_search,
                        "scale_candidates": 0,
                        "scale_evaluated": 0,
                        "hessian_relative_error": 0.0,
                        "weight_relative_error": 0.0,
                        "underflow_rows": rows,
                        "encode_seconds": time.time() - started,
                    },
                ),
                0.0,
            )

        weight_rot = codec.to_rotated_basis(weight, sign_in, rot_in, sign_out, rot_out)
        if not fallback_requested:
            signs = sign_in.to(torch.float64)
            hessian_rot = _rotate_input_hessian(hessian, signs, rot_in)

            factor, used_damp = recover_damped_hessian_factor(
                hessian_rot.to(torch.float32),
                damp_percent=float(qcfg.percdamp),
                damp_auto_increment=float(qcfg.damp_auto_increment),
                name=self.name,
            )
            if factor is None:
                raise RuntimeError(
                    f"FITQ: Hessian for `{self.name}` is not positive definite; increase `percdamp`."
                )
            factor = factor.to(torch.float32)
            if bool(dead.any()):
                # The live-mean placeholder stabilizes LDLQ. It carries no
                # observed energy in either the scale refit or candidate score.
                del hessian_rot
                hessian.diagonal().masked_fill_(dead, 0.0)
                hessian_metric = _rotate_input_hessian(hessian, signs, rot_in)
            else:
                hessian_metric = hessian_rot

        rms = weight_rot.square().mean(dim=1).sqrt()
        fp16_max = float(torch.finfo(torch.float16).max)
        candidates = []
        rejected = []
        for gamma in qcfg.scale_grid:
            scaled = (rms * gamma).clamp_min(_FP16_MIN_POSITIVE)
            s_row = scaled.to(torch.float16)
            if bool(torch.isfinite(s_row).all()):
                candidates.append((gamma, s_row))
            else:
                rejected.append((gamma, float(scaled.max())))
        if not candidates:
            detail = "; ".join(
                f"scale_grid factor {gamma:g} produced a non-finite row scale"
                if not math.isfinite(peak)
                else f"scale_grid factor {gamma:g} needs a row scale up to {peak:.6g}"
                for gamma, peak in rejected
            )
            raise ValueError(
                f"FITQ: `{self.name}` row scales exceed the fp16 maximum {fp16_max:g} "
                f"({detail}). FITQ stores one fp16 scale per output row, so this layer "
                "cannot be encoded; use a method with a wider scale format or keep it dense."
            )
        if rejected:
            log.warn(
                f"FITQ: `{self.name}` skipped {len(rejected)} scale_grid factor(s) whose row "
                f"scales exceed the fp16 maximum {fp16_max:g}."
            )
        def evaluate(index: int):
            """Run the full encode and score for one candidate."""

            gamma, s_row = candidates[index]
            streams, decoded = fitq_ldlq(
                weight_rot,
                factor,
                s_row,
                code,
                unit,
                keep,
                compensate=factor is not None,
                isa=isa,
            )
            err = hessian_error(weight_rot - decoded, hessian_metric, weight_rot)
            candidate = (err, index, gamma, s_row, streams, decoded)
            if qcfg.refit_scales and factor is not None:
                s_fit = refit_row_scales(weight_rot, decoded, s_row, hessian_metric)
                if not bool(torch.isfinite(s_fit).all()):
                    log.warn(
                        f"FITQ: `{self.name}` skipped a row-scale refit that exceeds the "
                        f"fp16 maximum {fp16_max:g}."
                    )
                else:
                    decoded_fit = decoded * (s_fit.to(torch.float32) / s_row.to(torch.float32)).unsqueeze(1)
                    err_fit = hessian_error(weight_rot - decoded_fit, hessian_metric, weight_rot)
                    if err_fit < candidate[0]:
                        candidate = (err_fit, index, gamma, s_fit, streams, decoded_fit)
            return candidate

        selected = list(range(len(candidates)))
        proxy_top = None
        proxy_order = []
        if (
            qcfg.scale_search == "two-stage"
            and keep > _SCALE_PROXY_KEEP
            and len(candidates) > int(qcfg.scale_topk)
        ):
            hessian_diagonal = hessian_metric.diagonal().to(torch.float32)
            proxy_order = sorted(
                (
                    (
                        _proxy_scale_error(
                            weight_rot,
                            factor,
                            s_row,
                            code,
                            unit,
                            keep,
                            hessian_diagonal,
                            isa,
                        ),
                        index,
                    )
                    for index, (_, s_row) in enumerate(candidates)
                ),
                key=lambda item: (item[0], item[1]),
            )
            selected = [index for _, index in proxy_order[: int(qcfg.scale_topk)]]
            proxy_top = proxy_order[0][1]

        best = None
        evaluated = set()
        full_errors = {}
        stream = _worker_stream(device)
        outer = torch.cuda.current_stream(device) if stream is not None else None
        if stream is not None:
            stream.wait_stream(outer)
        with torch.cuda.stream(stream) if stream is not None else _nullcontext():
            for index in selected:
                candidate = evaluate(index)
                evaluated.add(index)
                full_errors[index] = candidate[0]
                if best is None or candidate[0] < best[0]:
                    best = candidate
            if (
                proxy_top is not None
                and best[1] != proxy_top
                and best[0] < full_errors[proxy_top] * (1.0 - _SCALE_FALLBACK_TOLERANCE)
            ):
                # The proxy's first pick lost by a material margin. Distrust the
                # ordering and score the rest so the result matches a full grid.
                for _, index in proxy_order:
                    if index in evaluated:
                        continue
                    candidate = evaluate(index)
                    evaluated.add(index)
                    if candidate[0] < best[0]:
                        best = candidate
        if stream is not None:
            outer.wait_stream(stream)
        err, _, gamma, s_row, streams, decoded = best
        # A NaN error makes the strict ``<`` comparison keep the first candidate.
        if not math.isfinite(err):
            raise RuntimeError(
                f"FITQ: `{self.name}` produced a non-finite Hessian error; "
                "the scale grid cannot be ranked."
            )
        quantized = codec.from_rotated_basis(decoded, sign_in, rot_in, sign_out, rot_out)

        weight64 = weight.to(torch.float64)
        delta = quantized.to(torch.float64) - weight64
        loss = float(delta.square().sum() / weight64.square().sum().clamp_min(1e-300))
        del weight64, delta
        underflow_rows = int(((rms * gamma) < _FP16_MIN_POSITIVE).sum())
        max_weight_error = float(qcfg.max_weight_relative_error)
        if not math.isfinite(loss) or loss > max_weight_error:
            if underflow_rows:
                detail = (
                    f"{underflow_rows} of {rows} rows have an RMS below the fp16 scale floor "
                    "2^-24, so FITQ cannot represent them without amplifying the weight. "
                    "Prune or zero those rows, or use another quantization method."
                )
            else:
                detail = (
                    "The quantized weight is too far from the source weight; check the "
                    "calibration Hessian, raise `max_weight_relative_error`, or use another "
                    "quantization method."
                )
            raise RuntimeError(
                f"FITQ: `{self.name}` weight relative error {loss:.3g} exceeds "
                f"{max_weight_error:g}. {detail}"
            )
        result = FITQQuantResult(
            code=code.name,
            unit=unit,
            streams=streams.cpu(),
            s_row=s_row.cpu(),
            sign_in=codec.pack_signs(sign_in).cpu(),
            sign_out=codec.pack_signs(sign_out).cpu(),
            rot_in=rot_in,
            rot_out=rot_out,
            quantized_weight=quantized.to(target_dtype),
            stats={
                "fallback": self.fallback_used,
                "damp": used_damp,
                "keep": keep,
                "scale_factor": gamma,
                "scale_search": qcfg.scale_search,
                "scale_candidates": len(candidates),
                "scale_evaluated": len(evaluated),
                "hessian_relative_error": err,
                "weight_relative_error": loss,
                "underflow_rows": underflow_rows,
                "encode_seconds": time.time() - started,
            },
        )
        return result, err


__all__ = ["FITQ", "FITQQuantResult", "encode_tiles", "fitq_ldlq", "fitq_rotation_blocks", "fitq_signs"]
