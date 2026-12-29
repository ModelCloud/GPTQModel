#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GGUF Triton biased-forward transient memory and latency.

The baseline arm reproduces the pre-change two-stage forward in the same
process: widen a BF16 activation to FP32, allocate an FP32 matmul output, then
allocate a second public-dtype output in the bias epilogue. The candidate arm
calls the optimized ``GGUFTritonKernel.forward`` with its qtype/dtype/row bias
dispatch. Both arms share the packed module, cache, input and allocator, and
the latency protocol alternates arm order through ``scripts/bench_ab.py``.

Example:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_gguf_triton_bias_memory.py \
        --device cuda:0 --bits q4_k --in-features 4096 --out-features 4096
"""

from __future__ import annotations

import argparse
import json

import torch
from bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.nn_modules.qlinear.gguf_triton import GGUFTritonKernel


MIB = 1024 * 1024
DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


class _LegacyGGUFTritonKernel(GGUFTritonKernel):
    """Exact pre-change biased forward used as the same-process baseline."""

    def forward(self, x: torch.Tensor):
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            actual = "scalar" if x.ndim == 0 else x.shape[-1]
            raise ValueError(
                f"{self.__class__.__name__} expected input width {self.in_features}, "
                f"got {actual}."
            )
        if x.device.type != "cuda":
            raise RuntimeError(
                f"{self.__class__.__name__} only supports CUDA/ROCm inference. "
                "Load GGUF models on CUDA/ROCm or use BACKEND.GGUF_TORCH for the torch fallback."
            )
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)
        if torch.is_grad_enabled() and (
            x.requires_grad or (self.bias is not None and self.bias.requires_grad)
        ):
            return super().forward(x)

        original_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1])
        input_dtype = x_flat.dtype
        wide_dot = input_dtype in (torch.float32, torch.bfloat16)
        if self.bias is not None:
            x_work = x_flat.float().contiguous() if wide_dot else x_flat.contiguous()
        else:
            x_work = x_flat
        cache = (
            self._get_triton_cache(x_work.device, wide_dot=wide_dot)
            if self.bias is not None
            else None
        )
        output = self._forward_triton(
            x_work,
            output_dtype=torch.float32 if self.bias is not None else None,
            wide_dot=wide_dot,
            cache=cache,
        )
        if self.bias is not None:
            bias = self.bias.to(device=output.device).contiguous()
            output = self._bias_epilogue(output, x_work, bias, cache, input_dtype)
        elif input_dtype != output.dtype:
            output = output.to(dtype=input_dtype)
        if self.adapter:
            output = self.adapter.apply(x=x_flat, out=output)
        return output.reshape(original_shape)


for _name, _value in vars(GGUFTritonKernel).items():
    if _name.isupper():
        setattr(_LegacyGGUFTritonKernel, _name, _value)


def _packed_source(
    bits: str, in_features: int, out_features: int
) -> GGUFTorchLinear:
    torch.manual_seed(4811)
    linear = torch.nn.Linear(
        in_features, out_features, bias=True, dtype=torch.float32
    )
    with torch.no_grad():
        linear.weight.normal_(mean=0.0, std=0.001)
        linear.bias.normal_(mean=0.0, std=0.1)
    source = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=False,
    )
    source.pack_original(linear, scales=None, zeros=None)
    source.post_init()
    return source


def _module(
    source: GGUFTorchLinear,
    bits: str,
    in_features: int,
    out_features: int,
    device: torch.device,
    cls: type[GGUFTritonKernel] = GGUFTritonKernel,
) -> GGUFTritonKernel:
    module = cls(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
    )
    module.load_state_dict(source.state_dict(), strict=True)
    return module.to(device).eval()


def _peak_bytes(fn) -> int:
    with torch.inference_mode():
        for _ in range(2):
            warm = fn()
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del output
    torch.cuda.synchronize()
    return peak


def _run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    source = _packed_source(args.bits, args.in_features, args.out_features)
    rows_out = []
    checked = False
    for dtype_name in args.dtypes:
        dtype = DTYPES[dtype_name]
        module = _module(
            source, args.bits, args.in_features, args.out_features, device
        )
        legacy_module = _module(
            source,
            args.bits,
            args.in_features,
            args.out_features,
            device,
            cls=_LegacyGGUFTritonKernel,
        )
        for rows in args.rows:
            x = torch.randn(
                rows, args.in_features, device=device, dtype=dtype
            )
            if args.self_check and not checked:
                result = self_check(
                    lambda: legacy_module(x),
                    rounds=args.rounds,
                    iters=args.iters,
                    warmup=args.warmup,
                    warm_gpu_seconds=args.warm_gpu_seconds,
                    warm_gpu_device=device,
                )
                print(format_result("self-check", result))
                checked = True
            with torch.inference_mode():
                legacy = legacy_module(x)
                actual = module(x)
            if not torch.equal(actual, legacy):
                raise AssertionError(
                    f"{dtype_name} M={rows}: bias dispatch changed the output"
                )
            old_peak = _peak_bytes(lambda: legacy_module(x))
            new_peak = _peak_bytes(lambda: module(x))
            timing = ab(
                lambda: legacy_module(x),
                lambda: module(x),
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=args.warm_gpu_seconds,
                warm_gpu_device=device,
            )
            print(
                format_result(
                    f"{dtype_name} M={rows} peak {old_peak / MIB:.2f} -> "
                    f"{new_peak / MIB:.2f} MiB",
                    timing,
                )
            )
            rows_out.append(
                {
                    "dtype": dtype_name,
                    "rows": rows,
                    "old_peak_mib": old_peak / MIB,
                    "new_peak_mib": new_peak / MIB,
                    "old_ms": timing.baseline.median,
                    "new_ms": timing.candidate.median,
                    "speedup": timing.speedup,
                    "noise_floor": timing.noise_floor,
                    "verdict": timing.verdict(),
                }
            )
        torch.cuda.empty_cache()
    if args.json:
        print(json.dumps(rows_out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bits", default="q4_k")
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 256, 2048])
    parser.add_argument(
        "--dtypes", nargs="+", default=["fp16", "bf16", "fp32"],
        choices=sorted(DTYPES),
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warm-gpu-seconds", type=float, default=0.5)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--json", action="store_true")
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
