#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak-memory and latency probe for LeapQuant boundary scratch.

The baseline arm reproduces the pre-change implementation in the same process:
the thin Gram decomposition uses ``eigh`` and a boundary state is quantized
without consuming its transient residual buffer.  The candidate arm calls the
shipped SVD decomposition and consumes the boundary state in place.  Both arms
run the same fused decode kernel, alternating order each round through
``scripts/bench_ab.py`` for latency.
"""

from __future__ import annotations

import argparse
import gc
import statistics
from copy import copy

import torch
from bench_ab import ab, format_result

from gptqmodel.utils import leapquant_cuda
from gptqmodel.utils.leapquant import (
    _EIGH_JITTER,
    _EPS,
    LeapQuantConfig,
    LeapQuantState,
    _check_finite,
    _fp32_context,
    _pack_codes,
    _thin_singular_pairs,
)
from gptqmodel.utils.metal_linalg import eigh as _metal_eigh


def _old_thin_singular_pairs(matrix):
    gram = matrix @ matrix.transpose(-1, -2)
    scale = gram.diagonal(dim1=-2, dim2=-1).amax(dim=-1, keepdim=True).clamp_min(_EPS)
    normalized = gram / scale.unsqueeze(-1)
    try:
        values, vectors = _metal_eigh(normalized)
    except torch.linalg.LinAlgError:
        eye = torch.eye(normalized.shape[-1], dtype=normalized.dtype, device=normalized.device)
        values, vectors = _metal_eigh(normalized + eye * _EIGH_JITTER)
    return vectors.flip(-1), (values.flip(-1).clamp_min(0.0) * scale).sqrt()


def _fit_compensator(state, dense, thin):
    b, h, k, v = dense.shape
    r = state.rank
    if r == 0:
        return (
            torch.zeros((b, h, k, 0), dtype=torch.float32, device=dense.device),
            torch.zeros((b, h, v, 0), dtype=torch.float32, device=dense.device),
        )
    if r >= min(k, v):
        from gptqmodel.utils.metal_linalg import svd
        u, s, vh = svd(dense, full_matrices=False)
        root = s.clamp_min(0.0).sqrt()
        return u[..., :r] * root[..., None, :], vh[..., :r, :].transpose(-1, -2) * root[..., None, :]
    columns = min(r + state.config.lowrank_oversample, min(k, v))
    omega = state._sketch(v, columns)
    q = state._orthonormalize(dense @ omega)
    for _ in range(state.config.lowrank_iters):
        z = state._orthonormalize(dense.transpose(-1, -2) @ q)
        q = state._orthonormalize(dense @ z)
    reduced = q.transpose(-1, -2) @ dense
    u, singular = thin(reduced)
    root = singular[..., :r].clamp_min(0.0).sqrt()
    root = root.clamp_min(root[..., :1].clamp_min(_EPS) * 1e-6)
    return (
        q @ (u[..., :r] * root[..., None, :]),
        (reduced.transpose(-1, -2) @ u[..., :r]) / root[..., None, :],
    )


def _quantize(obj, dense, *, thin, consume):
    tensor = obj._check_state(dense)
    _check_finite("state", tensor)
    qmax = obj.config.qmax
    with _fp32_context(tensor.device):
        fk, fv = _fit_compensator(obj, tensor, thin)
        fk = fk.to(torch.float16)
        fv = fv.to(torch.float16)
        if obj.rank == 0:
            residual = tensor if consume else tensor.clone()
        elif consume:
            residual = tensor
            batch = tensor.shape[0] * tensor.shape[1]
            residual_flat = tensor.reshape(batch, obj.key_dim, obj.value_dim)
            torch.baddbmm(
                residual_flat,
                fk.float().reshape(batch, obj.key_dim, obj.rank),
                fv.float().reshape(batch, obj.value_dim, obj.rank).transpose(-1, -2),
                beta=1.0, alpha=-1.0, out=residual_flat,
            )
        else:
            residual = fk.float() @ fv.float().transpose(-1, -2)
            torch.sub(tensor, residual, out=residual)
    if obj.config.smooth:
        if residual.device.type == "cuda":
            key_scale = torch.linalg.vector_norm(residual, ord=1, dim=-1)
            key_scale = (key_scale / residual.shape[-2]).sqrt()
        else:
            key_scale = residual.abs().mean(dim=-1).sqrt()
        key_scale = torch.where(key_scale == 0, _EPS, key_scale)
    else:
        key_scale = torch.ones_like(residual[..., 0])
    scaled = residual
    scaled.div_(key_scale[..., :, None])
    value_scale = torch.linalg.vector_norm(scaled, ord=float("inf"), dim=-2)
    value_scale = torch.where(value_scale == 0, _EPS, value_scale)
    scaled.div_(value_scale[..., None, :])
    scaled.mul_(qmax)
    torch.round_(scaled)
    scaled.clamp_(-qmax, qmax)
    obj._require_finite(
        ("key scale", key_scale),
        ("value scale", value_scale),
        ("factors key", fk),
        ("factors value", fv),
    )
    obj.codes.copy_(_pack_codes(scaled, obj.config.bits))
    obj.key_scale.copy_(key_scale)
    obj.value_scale.copy_(value_scale)
    obj.factors_key.copy_(fk)
    obj.factors_value.copy_(fv)
    obj._clear_window()

def _boundary_step(state, query, key, value, alpha, beta, *, thin, consume):
    index = state.window_count
    fused = leapquant_cuda.launch_step(
        codes=state.codes, key_scale=state.key_scale, value_scale=state.value_scale,
        factors_key=state.factors_key, factors_value=state.factors_value,
        buffer_keys=state.buffer_keys, buffer_updates=state.buffer_updates,
        buffer_alpha=state.buffer_alpha, query=query, key=key, value=value,
        alpha=alpha, beta=beta, window_count=index, window=state.config.window,
        rank=state.rank, gate_dim=state.gate_dim, bits=state.config.bits,
        buffer_dtype=state.config.buffer_dtype, device=state.device, scratch=state._scratch,
    )
    output, next_state, bad, staged_key, staged_update = fused
    if bool(bad.any()):
        raise ValueError("benchmark input became non-finite")
    if next_state is not None:
        _quantize(state, next_state, thin=thin, consume=consume)
    else:
        state.buffer_keys[:, :, index].copy_(staged_key)
        state.buffer_updates[:, :, index].copy_(staged_update)
        state.buffer_alpha[:, :, index].copy_(alpha)
        state.window_count = index + 1
    return output


def _prefill_pending(pending, query, key, value, alpha, beta, *, thin, consume):
    result = torch.empty(
        (pending.num_sequences, query.shape[1], pending.num_heads, pending.value_dim),
        dtype=torch.float32, device=pending.device,
    )
    for index in range(query.shape[1]):
        result[:, index] = _boundary_step(
            pending, query[:, index], key[:, index], value[:, index],
            alpha[:, index], beta[:, index], thin=thin, consume=consume,
        )
    return result


def _cloned(state):
    pending = copy(state)
    pending.__dict__.update(state._clone_tensors())
    return pending

def _peak_mib(fn):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    del result
    gc.collect()
    torch.cuda.synchronize()
    return peak


def _peak_ab(name, baseline, candidate, rounds):
    baseline_peaks = []
    candidate_peaks = []
    for round_index in range(rounds):
        order = ("baseline", "candidate") if round_index % 2 == 0 else ("candidate", "baseline")
        for arm in order:
            peak = _peak_mib(baseline if arm == "baseline" else candidate)
            (baseline_peaks if arm == "baseline" else candidate_peaks).append(peak)
    b = statistics.median(baseline_peaks)
    c = statistics.median(candidate_peaks)
    print(
        f"peak {name:18s} baseline {b:8.3f} MiB  candidate {c:8.3f} MiB  "
        f"saved {b - c:8.3f} MiB"
    )
    return b, c


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--prefill-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("requires a CUDA device")
    torch.manual_seed(0)
    device = torch.device("cuda")
    print(f"gpu {torch.cuda.get_device_name(device)}  torch {torch.__version__}")

    batch, heads, key_dim, value_dim = 8, 16, 128, 128
    dense = torch.randn(batch, heads, key_dim, value_dim, device=device) * 0.05
    query = torch.randn(batch, heads, key_dim, device=device) * 0.1
    key = torch.randn(batch, heads, key_dim, device=device) * 0.1
    value = torch.randn(batch, heads, value_dim, device=device) * 0.1
    alpha = torch.full((batch, heads, 1), 0.9, device=device)
    beta = torch.full((batch, heads), 0.5, device=device)
    config = LeapQuantConfig(bits=8, window=16, rank=4)

    def make_state():
        state = LeapQuantState(
            batch, heads, key_dim, value_dim, config, gate_dim=1, device=device,
        )
        state.quantize_(dense)
        return state

    def old_fit(matrix):
        return _old_thin_singular_pairs(matrix)
    new_fit = _thin_singular_pairs

    # Warm native kernels, cuBLAS and the allocator before any measurement.
    warm = make_state()
    warm._fit_compensator(dense)
    warm = None

    # Fit-only memory and latency.
    state = make_state()
    _peak_ab(
        "fit",
        lambda: _fit_compensator(state, dense, old_fit),
        lambda: state._fit_compensator(dense),
        args.rounds,
    )
    fit_result = ab(
        lambda: _fit_compensator(state, dense, old_fit),
        lambda: state._fit_compensator(dense),
        rounds=args.rounds, iters=max(2, args.iters), warmup=2,
    )
    print(format_result("fit", fit_result))

    # Public quantize: source must not be mutated in either arm.
    state = make_state()
    _peak_ab(
        "quantize_",
        lambda: _quantize(state, dense, thin=old_fit, consume=False),
        lambda: state._quantize_state(dense, consume=False),
        args.rounds,
    )
    quant_result = ab(
        lambda: _quantize(state, dense, thin=old_fit, consume=False),
        lambda: state._quantize_state(dense, consume=False),
        rounds=args.rounds, iters=max(2, args.iters), warmup=2,
    )
    print(format_result("quantize_", quant_result))

    # Boundary decode step at the last token of a window.  Prepare the state
    # outside the measured callable so only the step's own allocations count.
    def prepare():
        state = make_state()
        for _ in range(config.window - 1):
            _boundary_step(state, query, key, value, alpha, beta, thin=new_fit, consume=True)
        return state

    def measure_boundary(thin, consume, rounds):
        peaks = []
        for round_index in range(rounds):
            state = prepare()
            peaks.append(_peak_mib(lambda: _boundary_step(
                state, query, key, value, alpha, beta, thin=thin, consume=consume,
            )))
        return statistics.median(peaks)

    baseline_peak = measure_boundary(old_fit, False, args.rounds)
    candidate_peak = measure_boundary(new_fit, True, args.rounds)
    print(
        f"peak {'boundary step':18s} baseline {baseline_peak:8.3f} MiB  "
        f"candidate {candidate_peak:8.3f} MiB  saved {baseline_peak - candidate_peak:8.3f} MiB"
    )

    # Decode latency: one complete window cycle (15 steady steps + boundary).
    def decode_cycle(thin, consume):
        state = make_state()
        state.reset()
        state.quantize_(dense)
        def cycle():
            for _ in range(config.window):
                _boundary_step(state, query, key, value, alpha, beta, thin=thin, consume=consume)
        return cycle

    decode_result = ab(
        decode_cycle(old_fit, False), decode_cycle(new_fit, True),
        rounds=args.rounds, iters=max(2, args.iters // 2), warmup=2,
    )
    print(format_result("decode cycle", decode_result))

    # Prefill over full windows.
    prefill_batch, prefill_heads = 1, 8
    tokens = args.prefill_tokens
    pq = torch.randn(prefill_batch, tokens, prefill_heads, key_dim, device=device) * 0.1
    pk = torch.randn(prefill_batch, tokens, prefill_heads, key_dim, device=device) * 0.1
    pv = torch.randn(prefill_batch, tokens, prefill_heads, value_dim, device=device) * 0.1
    pa = torch.full((prefill_batch, tokens, prefill_heads, 1), 0.9, device=device)
    pb = torch.full((prefill_batch, tokens, prefill_heads), 0.5, device=device)
    prefill_state = LeapQuantState(
        prefill_batch, prefill_heads, key_dim, value_dim, config, gate_dim=1, device=device,
    )
    prefill_dense = torch.randn(prefill_batch, prefill_heads, key_dim, value_dim, device=device) * 0.05
    prefill_state.quantize_(prefill_dense)

    def base_prefill():
        s = _cloned(prefill_state)
        return _prefill_pending(s, pq, pk, pv, pa, pb, thin=old_fit, consume=False)

    def cand_prefill():
        s = _cloned(prefill_state)
        return _prefill_pending(s, pq, pk, pv, pa, pb, thin=new_fit, consume=True)

    _peak_ab("prefill", base_prefill, cand_prefill, args.rounds)
    prefill_result = ab(
        base_prefill, cand_prefill,
        rounds=args.rounds, iters=max(1, args.iters // 4), warmup=1,
    )
    print(format_result("prefill", prefill_result))


if __name__ == "__main__":
    main()
