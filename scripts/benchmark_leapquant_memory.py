# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure LeapQuant state scratch memory and decode latency.

The probe reports the peak allocated bytes above the pre-call baseline
(``torch.cuda.max_memory_allocated`` delta) for quantization, materialization,
decode steps, and retained per-layer scratch after a window boundary.

    python scripts/benchmark_leapquant_memory.py --device cuda
"""

import argparse
import statistics

import torch

from gptqmodel.utils.leapquant import LeapQuantConfig, LeapQuantState


def _peak_mib(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    return peak, result


def _allocated_mib():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 2**20


def _time_us(fn, repeats, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1e3)
    return statistics.median(samples)


def _realistic(device, batch, heads, key_dim, value_dim):
    generator = torch.Generator(device="cpu").manual_seed(0)
    query = torch.randn(batch, heads, key_dim, generator=generator).to(device)
    query = query / query.norm(dim=-1, keepdim=True) * (key_dim ** -0.5)
    key = torch.randn(batch, heads, key_dim, generator=generator).to(device)
    key = key / key.norm(dim=-1, keepdim=True)
    value = torch.randn(batch, heads, value_dim, generator=generator).to(device) * 0.1
    alpha = (torch.rand(batch, heads, 1, generator=generator) * 0.3 + 0.7).to(device)
    beta = (torch.rand(batch, heads, generator=generator) * 0.8 + 0.1).to(device)
    return query, key, value, alpha, beta


def _make_state(batch, heads, key_dim, value_dim, *, use_triton):
    return LeapQuantState(
        batch,
        heads,
        key_dim,
        value_dim,
        LeapQuantConfig(bits=8, window=16, rank=4, use_triton=use_triton),
        gate_dim=1,
        device="cuda",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("benchmark_leapquant_memory requires a CUDA device")

    torch.manual_seed(0)
    shapes = (
        ("decode", 1, 8, 128, 128),
        ("batch4", 4, 16, 128, 128),
        ("large", 8, 16, 128, 128),
    )
    for label, batch, heads, key_dim, value_dim in shapes:
        state_bytes = batch * heads * key_dim * value_dim * 4 / 2**20
        dense = torch.randn(batch, heads, key_dim, value_dim, device="cuda") * 0.05
        query, key, value, alpha, beta = _realistic(
            "cuda", batch, heads, key_dim, value_dim
        )
        print(f"=== {label}: state={state_bytes:.2f} MiB ===")

        state = _make_state(batch, heads, key_dim, value_dim, use_triton=True)
        peak, _ = _peak_mib(lambda: state.quantize_(dense))
        print(f"quantize_peak_mib {peak:.3f}")
        print(f"quantize_us {_time_us(lambda: state.quantize_(dense), args.repeats):.1f}")

        peak, _ = _peak_mib(lambda: state.dequantize())
        print(f"dequantize_peak_mib {peak:.3f}")
        print(f"dequantize_us {_time_us(lambda: state.dequantize(), args.repeats):.1f}")

        peak, _ = _peak_mib(lambda: state.materialize())
        print(f"materialize_peak_mib {peak:.3f}")

        if label == "decode":
            tokens = 512
            generator = torch.Generator(device="cpu").manual_seed(1)
            seq_query = torch.randn(batch, tokens, heads, key_dim, generator=generator).to("cuda")
            seq_query = seq_query / seq_query.norm(dim=-1, keepdim=True) * (key_dim ** -0.5)
            seq_key = torch.randn(batch, tokens, heads, key_dim, generator=generator).to("cuda")
            seq_key = seq_key / seq_key.norm(dim=-1, keepdim=True)
            seq_value = torch.randn(batch, tokens, heads, value_dim, generator=generator).to("cuda") * 0.1
            seq_alpha = (torch.rand(batch, tokens, heads, generator=generator) * 0.3 + 0.7).to("cuda")
            seq_beta = (torch.rand(batch, tokens, heads, generator=generator) * 0.8 + 0.1).to("cuda")
            prefill_state = _make_state(batch, heads, key_dim, value_dim, use_triton=False)
            peak, _ = _peak_mib(
                lambda: prefill_state.prefill(
                    seq_query, seq_key, seq_value, seq_alpha, seq_beta
                )
            )
            print(f"prefill_t{tokens}_peak_mib {peak:.3f}")

        torch_state = _make_state(batch, heads, key_dim, value_dim, use_triton=False)
        torch_state.quantize_(dense)
        for _ in range(3):
            torch_state.step(query, key, value, alpha, beta)
        peak, _ = _peak_mib(lambda: torch_state.step(query, key, value, alpha, beta))
        print(f"torch_step_peak_mib {peak:.3f}")
        torch_state.reset()
        torch_state.quantize_(dense)

        def torch_cycle():
            for _ in range(16):
                torch_state.step(query, key, value, alpha, beta)

        print(f"torch_cycle_us {_time_us(torch_cycle, 5, warmup=1):.1f}")

        fused = _make_state(batch, heads, key_dim, value_dim, use_triton=True)
        fused.quantize_(dense)
        for _ in range(15):
            fused.step(query, key, value, alpha, beta)
        before = _allocated_mib()
        peak, _ = _peak_mib(lambda: fused.step(query, key, value, alpha, beta))
        after = _allocated_mib()
        print(f"triton_boundary_peak_mib {peak:.3f}")
        print(f"triton_retained_after_boundary_mib {after - before:.3f}")
        fused.reset()
        fused.quantize_(dense)
        for _ in range(2):
            fused.step(query, key, value, alpha, beta)
        peak, _ = _peak_mib(lambda: fused.step(query, key, value, alpha, beta))
        print(f"triton_steady_peak_mib {peak:.3f}")
        fused.reset()
        fused.quantize_(dense)

        def triton_cycle():
            for _ in range(16):
                fused.step(query, key, value, alpha, beta)

        print(f"triton_cycle_us {_time_us(triton_cycle, 5, warmup=1):.1f}")


if __name__ == "__main__":
    main()
