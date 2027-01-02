#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak-memory and latency probe for LeapQuant state scratch.

The baseline arm reproduces the pre-change implementation in the same process:
full-plane compensator products, residual planes and replay updates through
Torch BLAS kernels.  The candidate arm calls the shipped native state kernels
for CUDA configurations and the bounded Torch fallback when ``use_cuda=False``.
Both arms run identical packed inputs and produce bitwise-identical states.

Peak values are MiB above the pre-call ``torch.cuda.memory_allocated()``
baseline.  Latency uses ``scripts/bench_ab.py`` with alternating arm order.
"""

from __future__ import annotations

import argparse
import gc
import statistics
from copy import copy

import torch
from bench_ab import ab, format_result, self_check

from gptqmodel.utils import leapquant_cuda
from gptqmodel.utils.leapquant import (
    LeapQuantConfig,
    LeapQuantState,
    _check_finite,
    _fp32_context,
    _pack_codes,
)


def _old_factor_product(factors_key, factors_value):
    return factors_key.float() @ factors_value.float().transpose(-1, -2)


def _old_dequantize(state):
    result = _old_factor_product(state.factors_key, state.factors_value)
    residual = state._codes_i8().float()
    residual.div_(state.config.qmax)
    residual.mul_(state.value_scale[..., None, :])
    residual.mul_(state.key_scale[..., :, None])
    result.add_(residual)
    return result


def _old_replay(state):
    result = _old_dequantize(state)
    for index in range(state.window_count):
        result.mul_(state._decay_row_scale(state.buffer_alpha[:, :, index]))
        result.add_(
            state.buffer_keys[:, :, index].float()[..., :, None]
            * state.buffer_updates[:, :, index].float()[..., None, :]
        )
    return result


def _old_quantize_state(state, source, *, consume):
    source = state._check_state(source)
    _check_finite("state", source)
    qmax = state.config.qmax
    with _fp32_context(source.device):
        factors_key, factors_value = state._fit_compensator(source)
        factors_key = factors_key.to(torch.float16)
        factors_value = factors_value.to(torch.float16)
        if state.rank == 0:
            residual = source if consume else source.clone()
        elif consume:
            residual = source
            batch = source.shape[0] * source.shape[1]
            residual_flat = source.reshape(batch, state.key_dim, state.value_dim)
            torch.baddbmm(
                residual_flat,
                factors_key.float().reshape(batch, state.key_dim, state.rank),
                factors_value.float().reshape(batch, state.value_dim, state.rank).transpose(-1, -2),
                beta=1.0,
                alpha=-1.0,
                out=residual_flat,
            )
        else:
            residual = _old_factor_product(factors_key, factors_value)
            torch.sub(source, residual, out=residual)
    if state.config.smooth:
        if residual.device.type == "cuda":
            key_scale = torch.linalg.vector_norm(residual, ord=1, dim=-1)
            key_scale = (key_scale / residual.shape[-2]).sqrt()
        else:
            key_scale = residual.abs().mean(dim=-1).sqrt()
        key_scale = torch.where(key_scale == 0, 1e-12, key_scale)
    else:
        key_scale = torch.ones_like(residual[..., 0])
    scaled = residual
    scaled.div_(key_scale[..., :, None])
    value_scale = torch.linalg.vector_norm(scaled, ord=float("inf"), dim=-2)
    value_scale = torch.where(value_scale == 0, 1e-12, value_scale)
    scaled.div_(value_scale[..., None, :])
    scaled.mul_(qmax)
    torch.round_(scaled)
    scaled.clamp_(-qmax, qmax)
    state._require_finite(
        ("key scale", key_scale),
        ("value scale", value_scale),
        ("factors key", factors_key),
        ("factors value", factors_value),
    )
    state.codes.copy_(_pack_codes(scaled, state.config.bits))
    state.key_scale.copy_(key_scale)
    state.value_scale.copy_(value_scale)
    state.factors_key.copy_(factors_key)
    state.factors_value.copy_(factors_value)
    state._clear_window()


def _old_step(state, query, key, value, alpha, beta):
    query = state._check_token("query", query, state.key_dim)
    key = state._check_token("key", key, state.key_dim)
    value = state._check_token("value", value, state.value_dim)
    alpha = state._check_alpha(alpha)
    beta = state._check_beta(beta)
    if state.window_count >= state.config.window:
        raise RuntimeError("LeapQuant window is full; quantize before the next step")
    index = state.window_count
    if state.config.use_cuda and state.rank > 0 and state.device.type == "cuda":
        fused = leapquant_cuda.launch_step(
            codes=state.codes,
            key_scale=state.key_scale,
            value_scale=state.value_scale,
            factors_key=state.factors_key,
            factors_value=state.factors_value,
            buffer_keys=state.buffer_keys,
            buffer_updates=state.buffer_updates,
            buffer_alpha=state.buffer_alpha,
            query=query,
            key=key,
            value=value,
            alpha=alpha,
            beta=beta,
            window_count=index,
            window=state.config.window,
            rank=state.rank,
            gate_dim=state.gate_dim,
            bits=state.config.bits,
            buffer_dtype=state.config.buffer_dtype,
            device=state.device,
            scratch=state._scratch,
        )
        if fused is not None:
            output, next_state, bad, staged_key, staged_update = fused
            if bool(bad.any()):
                raise ValueError("LeapQuant input contains non-finite values")
            if next_state is not None:
                _old_quantize_state(state, next_state, consume=True)
            else:
                state.buffer_keys[:, :, index].copy_(staged_key)
                state.buffer_updates[:, :, index].copy_(staged_update)
                state.buffer_alpha[:, :, index].copy_(alpha)
                state.window_count = index + 1
            return output
    decayed = _old_replay(state)
    decayed.mul_(state._decay_row_scale(alpha))
    prediction = (decayed * key[..., :, None]).sum(dim=-2)
    update = beta[..., None] * (value - prediction)
    decayed.add_(key[..., :, None] * update[..., None, :])
    next_state = decayed
    output = (next_state * query[..., :, None]).sum(dim=-2)
    buffered_key = key.to(state.config.buffer_dtype)
    buffered_update = update.to(state.config.buffer_dtype)
    state._require_finite(
        ("output", output),
        ("buffered key", buffered_key),
        ("buffered update", buffered_update),
    )
    if index + 1 == state.config.window:
        _old_quantize_state(state, next_state, consume=True)
    else:
        state.buffer_keys[:, :, index].copy_(buffered_key)
        state.buffer_updates[:, :, index].copy_(buffered_update)
        state.buffer_alpha[:, :, index].copy_(alpha)
        state.window_count = index + 1
    return output


def _old_prefill(state, query, key, value, alpha, beta):
    pending = copy(state)
    pending.__dict__.update(state._clone_tensors())
    result = torch.empty(
        (state.num_sequences, query.shape[1], state.num_heads, state.value_dim),
        dtype=torch.float32, device=state.device,
    )
    for index in range(query.shape[1]):
        result[:, index] = _old_step(
            pending,
            query[:, index],
            key[:, index],
            value[:, index],
            alpha[:, index],
            beta[:, index],
        )
    state.__dict__.update(pending.__dict__)
    return result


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


def _peak_ab(label, baseline, candidate, rounds, setup=None):
    baseline_peaks = []
    candidate_peaks = []
    for round_index in range(rounds):
        order = ("baseline", "candidate") if round_index % 2 == 0 else ("candidate", "baseline")
        for arm in order:
            target = baseline if arm == "baseline" else candidate
            fn = target if setup is None else target(setup())
            peak = _peak_mib(fn)
            (baseline_peaks if arm == "baseline" else candidate_peaks).append(peak)
    b = statistics.median(baseline_peaks)
    c = statistics.median(candidate_peaks)
    print(
        f"peak {label:24s} baseline {b:8.3f} MiB  candidate {c:8.3f} MiB  "
        f"saved {b - c:8.3f} MiB"
    )
    return b, c


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--prefill-tokens", type=int, default=512)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("requires a CUDA device")
    torch.manual_seed(0)
    device = torch.device("cuda")
    print(f"gpu {torch.cuda.get_device_name(device)}  torch {torch.__version__}")

    batch, heads, key_dim, value_dim = 4, 16, 128, 128
    window, rank = 8, 4
    dense = torch.randn(batch, heads, key_dim, value_dim, device=device) * 0.05
    query = torch.randn(batch, heads, key_dim, device=device) * 0.1
    key = torch.randn(batch, heads, key_dim, device=device) * 0.1
    value = torch.randn(batch, heads, value_dim, device=device) * 0.1
    alpha = torch.full((batch, heads, 1), 0.9, device=device)
    beta = torch.full((batch, heads), 0.5, device=device)
    state_mib = dense.numel() * dense.element_size() / 2**20
    print(f"state {batch}x{heads}x{key_dim}x{value_dim} = {state_mib:.3f} MiB FP32")

    def make_state(use_cuda, window_count=0):
        state = LeapQuantState(
            batch, heads, key_dim, value_dim,
            LeapQuantConfig(bits=8, window=window, rank=rank, use_cuda=use_cuda),
            gate_dim=1, device=device,
        )
        state.quantize_(dense)
        for _ in range(window_count):
            state.step(query, key, value, alpha, beta)
        return state

    # Warm every kernel and the allocator before measurements.
    warm = make_state(True)
    warm.dequantize()
    warm = make_state(False)
    warm.dequantize()
    control = self_check(lambda: warm.dequantize(), rounds=4, iters=4, warmup=1)
    print(f"self-check noise {control.noise_floor * 100:.1f}%")

    for use_cuda in (True, False):
        mode = "native" if use_cuda else "torch-fallback"
        print(f"=== {mode} ===")
        state = make_state(use_cuda, window - 1)
        _peak_ab(
            f"{mode} dequantize",
            lambda: _old_dequantize(state),
            lambda: state.dequantize(),
            args.rounds,
        )
        _peak_ab(
            f"{mode} materialize",
            lambda: _old_replay(state),
            lambda: state.materialize(),
            args.rounds,
        )
        fresh = make_state(use_cuda)
        _peak_ab(
            f"{mode} quantize_",
            lambda: _old_quantize_state(fresh, dense, consume=False),
            lambda: fresh._quantize_state(dense, consume=False),
            args.rounds,
        )
        print(format_result(
            f"{mode} dequantize",
            ab(lambda: _old_dequantize(state), lambda: state.dequantize(),
               rounds=args.rounds, iters=args.iters, warmup=2),
        ))
        print(format_result(
            f"{mode} materialize",
            ab(lambda: _old_replay(state), lambda: state.materialize(),
               rounds=args.rounds, iters=args.iters, warmup=2),
        ))
        print(format_result(
            f"{mode} quantize_",
            ab(lambda: _old_quantize_state(fresh, dense, consume=False),
               lambda: fresh._quantize_state(dense, consume=False),
               rounds=args.rounds, iters=args.iters, warmup=2),
        ))

        def old_cycle():
            st = make_state(use_cuda)
            for _ in range(window):
                _old_step(st, query, key, value, alpha, beta)

        def new_cycle():
            st = make_state(use_cuda)
            for _ in range(window):
                st.step(query, key, value, alpha, beta)

        print(format_result(
            f"{mode} {window}-token cycle",
            ab(old_cycle, new_cycle, rounds=args.rounds, iters=max(2, args.iters // 2), warmup=1),
        ))

    _peak_ab(
        "native boundary step",
        lambda st: (lambda: _old_step(st, query, key, value, alpha, beta)),
        lambda st: (lambda: st.step(query, key, value, alpha, beta)),
        args.rounds,
        setup=lambda: make_state(True, window - 1),
    )

    # Prefill T=512 on a decode-sized state.
    tokens = args.prefill_tokens
    p_batch, p_heads = 1, 8
    p_query = torch.randn(p_batch, tokens, p_heads, key_dim, device=device) * 0.1
    p_key = torch.randn(p_batch, tokens, p_heads, key_dim, device=device) * 0.1
    p_value = torch.randn(p_batch, tokens, p_heads, value_dim, device=device) * 0.1
    p_alpha = torch.full((p_batch, tokens, p_heads, 1), 0.9, device=device)
    p_beta = torch.full((p_batch, tokens, p_heads), 0.5, device=device)
    p_dense = torch.randn(p_batch, p_heads, key_dim, value_dim, device=device) * 5e-3

    def prefill_state(use_cuda):
        state = LeapQuantState(
            p_batch, p_heads, key_dim, value_dim,
            LeapQuantConfig(bits=8, window=window, rank=rank, use_cuda=use_cuda),
            gate_dim=1, device=device,
        )
        state.quantize_(p_dense)
        return state

    _peak_ab(
        "native prefill",
        lambda st: (
            lambda: _old_prefill(st, p_query, p_key, p_value, p_alpha, p_beta)
        ),
        lambda st: (
            lambda: st.prefill(p_query, p_key, p_value, p_alpha, p_beta)
        ),
        args.rounds,
        setup=lambda: prefill_state(True),
    )
    print(format_result(
        "native prefill",
        ab(
            lambda: _old_prefill(prefill_state(True), p_query, p_key, p_value, p_alpha, p_beta),
            lambda: prefill_state(True).prefill(p_query, p_key, p_value, p_alpha, p_beta),
            rounds=args.rounds, iters=max(1, args.iters // 4), warmup=1,
        ),
    ))


if __name__ == "__main__":
    main()
