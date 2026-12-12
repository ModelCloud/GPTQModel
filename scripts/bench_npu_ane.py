#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Probe whether Apple's Neural Engine can accelerate GPT-QModel's linear math.

The ANE is only reachable through Core ML. This script converts a
representative dense linear (the dequantized shape of a GPT-QModel 4-bit
projection) to a Core ML ``mlprogram``, asks Core ML which device it schedules
the matmul on, and compares the latency with the CPU, MPS and MLX paths.

It also measures the honest "quantized linear" shape: ANE only sees dense
fp16, so a 4-bit weight has to be dequantized on the CPU/GPU first. The script
times that dequantization separately to show what the ANE cannot absorb.

Usage:

    python scripts/bench_npu_ane.py --hidden 2048 --out /tmp/ane.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch


def _time(fn, *, warmup: int = 5, iters: int = 20) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    samples.sort()
    return {
        "median_ms": round(statistics.median(samples), 3),
        "best_ms": round(samples[0], 3),
        "iters": iters,
    }


def _sync(device: str) -> None:
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def torch_paths(hidden: int, batch: int) -> dict:
    out = {}
    x32 = torch.randn(batch, hidden)
    w32 = torch.randn(hidden, hidden)
    lin = torch.nn.Linear(hidden, hidden, bias=False).eval()
    with torch.no_grad():
        lin.weight.copy_(w32)

    with torch.no_grad():
        out["torch_cpu_fp32"] = _time(lambda: torch.nn.functional.linear(x32, w32))

    bf16 = lin.to(torch.bfloat16)
    xb = x32.to(torch.bfloat16)
    with torch.no_grad():
        out["torch_cpu_bf16"] = _time(lambda: bf16(xb))

    if torch.backends.mps.is_available():
        m = lin.to("mps", torch.float16)
        xm = x32.to("mps", torch.float16)

        def run_mps():
            with torch.no_grad():
                m(xm)
            _sync("mps")

        out["torch_mps_fp16"] = _time(run_mps)
    return out


def mlx_path(hidden: int, batch: int) -> dict | None:
    try:
        import mlx.core as mx
    except Exception as exc:  # pragma: no cover - optional dependency
        return {"error": f"mlx unavailable: {exc}"}
    result: dict = {}
    try:
        mx.set_default_device(mx.gpu)
    except Exception as exc:
        # Keep benchmarking on MLX's default device, but say why we fell back.
        result["device_warning"] = f"mx.set_default_device(mx.gpu) failed: {exc}"
    x = mx.random.normal((batch, hidden)).astype(mx.float16)
    w = mx.random.normal((hidden, hidden)).astype(mx.float16)
    mx.eval(x, w)

    def run():
        mx.eval(mx.matmul(x, w))

    result["mlx_gpu_fp16"] = _time(run)
    return result


def _coreml_convert(program, shape, ct):
    return ct.convert(
        program,
        inputs=[ct.TensorType(name="x", shape=shape)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
    )


def _device_map(mlmodel, ct, MLComputePlan) -> list:
    plan = MLComputePlan.load_from_path(
        mlmodel.get_compiled_model_path(),
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    ops = []
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        device = getattr(usage, "preferred_compute_device", None) if usage else None
        name = getattr(device, "device_name", None) or (type(device).__name__ if device else None)
        ops.append({"op": op.operator_name, "device": name})
    return ops


def coreml_path(hidden: int, batch: int, dequant_quantized: bool) -> dict:
    result: dict = {}
    try:
        import coremltools as ct
        from coremltools.converters.mil import Builder as mb
        from coremltools.models.compute_plan import MLComputePlan
    except Exception as exc:  # pragma: no cover - optional dependency
        return {"error": f"coremltools unavailable: {exc}"}

    # This torch build ships without ``torch.jit.trace``, so build the MIL
    # program directly. ``matmul`` is exactly the op a linear layer needs.
    weight = torch.randn(hidden, hidden, dtype=torch.float16).numpy()
    x_np = torch.randn(batch, hidden, dtype=torch.float16).numpy()

    @mb.program(input_specs=[mb.TensorSpec(shape=(batch, hidden))], opset_version=ct.target.macOS14)
    def linear_program(x):
        w = mb.const(val=weight, name="weight")
        return mb.matmul(x=x, y=w, transpose_y=True)

    try:
        mlmodel = _coreml_convert(linear_program, (batch, hidden), ct)
    except Exception as exc:
        return {"error": f"conversion failed: {type(exc).__name__}: {exc}"}
    try:
        # Report where Core ML placed the matmul.
        ops = _device_map(mlmodel, ct, MLComputePlan)
        result["compute_plan"] = ops[:12]
        result["ane_ops"] = sum(1 for o in ops if "neural" in (o["device"] or "").lower())
    except Exception as exc:
        result["compute_plan_error"] = f"{type(exc).__name__}: {exc}"

    def predict():
        mlmodel.predict({"x": x_np})

    result.update(_time(predict, warmup=5, iters=20))
    result["converted"] = True

    # Sanity check that the ANE is reachable at all: a classic 3x3 conv.
    try:
        cin, spatial = 256, 56
        conv_w = torch.randn(cin, cin, 3, 3, dtype=torch.float16).numpy()

        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, cin, spatial, spatial))],
            opset_version=ct.target.macOS14,
        )
        def conv_program(x):
            return mb.relu(x=mb.conv(x=x, weight=mb.const(val=conv_w, name="w")))

        conv_model = _coreml_convert(conv_program, (1, cin, spatial, spatial), ct)
        conv_ops = _device_map(conv_model, ct, MLComputePlan)
        conv_x = torch.randn(1, cin, spatial, spatial, dtype=torch.float16).numpy()
        result["conv3x3_sanity"] = {
            "compute_plan": conv_ops,
            "ane_ops": sum(1 for o in conv_ops if "neural" in (o["device"] or "").lower()),
            **_time(lambda: conv_model.predict({"x": conv_x}), warmup=3, iters=10),
        }
    except Exception as exc:
        result["conv3x3_sanity_error"] = f"{type(exc).__name__}: {exc}"

    if dequant_quantized:
        # What an ANE path would still need per forward: turn packed 4-bit
        # weights back into dense fp16 on the host.
        groups = hidden // 128
        packed = torch.randint(0, 255, (hidden, hidden // 2), dtype=torch.uint8)
        scales = torch.rand(hidden, groups, dtype=torch.float16)

        def dequant():
            lo = (packed & 0x0F).to(torch.float16)
            hi = (packed >> 4).to(torch.float16)
            dense = torch.stack((lo, hi), dim=-1).reshape(hidden, hidden)
            return dense * scales.repeat_interleave(128, dim=1)

        result["dequant_4bit_ms"] = _time(dequant, warmup=2, iters=10)["median_ms"]
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    report = {
        "hidden": args.hidden,
        "batch": args.batch,
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
    }
    report.update(torch_paths(args.hidden, args.batch))
    mlx = mlx_path(args.hidden, args.batch)
    if mlx:
        report.update(mlx)
    report["coreml"] = coreml_path(args.hidden, args.batch, dequant_quantized=True)
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
