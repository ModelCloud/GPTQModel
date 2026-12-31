#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare AWQ/Marlin qlinear transient scratch before and after tiling.

Both arms run in one process.  The baseline classes are loaded from
``--baseline-root`` (a checkout of the base commit), so the timing protocol
alternates identical implementations that differ only in the forward tiling
under test.  Peak GPU memory is ``torch.cuda.max_memory_allocated`` over the
resident packed buffers and input; CPU peak is live tensor storage from a
``TorchDispatchMode`` probe.  Latency uses ``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_awq_qlinear_scratch.py --baseline-root /tmp/r9-base
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import (
    AwqGEMVFastTorchLinear,
    pack_intweight,
)
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.marlin_awq import AwqMarlinLinear
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.awq import awq_runtime_available
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.gemv import calculate_zeros_width


MIB = 1024 * 1024
GROUP_SIZE = 128


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live tensor storage allocated during one CPU call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _load_baseline_class(root: str, relative: str, module_name: str, name: str):
    path = Path(root).resolve() / relative
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.nn_modules.qlinear"
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


def _gpu_peak(fn, *, warmups=2):
    with torch.inference_mode():
        for _ in range(warmups):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB, out


def _cpu_peak(fn, ignore=()):
    probe = _LiveBytesProbe(ignore)
    with probe, torch.inference_mode():
        out = fn()
    return probe.peak / MIB, out


def _parity(a: torch.Tensor, b: torch.Tensor) -> str:
    if a.shape != b.shape or a.dtype != b.dtype:
        return "shape/dtype mismatch"
    if torch.equal(a, b):
        return "bitwise"
    ref = b.detach().cpu().double()
    cur = a.detach().cpu().double()
    relative = ((cur - ref).norm() / ref.norm().clamp_min(1e-12)).item()
    return f"rel={relative:.2e}"


def _gemv_fast_buffers(out_features: int, in_features: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(
        0, 16, (out_features, in_features),
        generator=generator, dtype=torch.int32,
    )
    scales = (
        torch.rand((groups, out_features), generator=generator, dtype=torch.float32)
        * 0.5 + 0.75
    ).half()
    offsets = (
        -scales.float()
        * torch.randint(0, 16, (groups, out_features), generator=generator).float()
    ).half()
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales.T
    qzeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qzeros[:, :groups] = offsets.T
    qweight = pack_intweight(codes.contiguous(), interleave=4, kstride=64)
    return qweight, qzeros.T.contiguous(), qscales.T.contiguous()


def _make_gemv_fast(cls, buffers, in_features, out_features, device):
    module = cls(
        bits=4, group_size=GROUP_SIZE, sym=False, desc_act=False,
        in_features=in_features, out_features=out_features, bias=True,
        pack_dtype=torch.int16, register_buffers=True,
    )
    qweight, qzeros, scales = buffers
    with torch.no_grad():
        module.qweight.copy_(qweight)
        module.scales.copy_(scales)
        module.qzeros.copy_(qzeros)
        module.bias.copy_(
            torch.linspace(-1, 1, out_features, dtype=torch.float16)
        )
    return module.to(device)


def _make_gemm(cls, in_features, out_features, scale_dtype, bias_dtype, has_bias):
    module = cls(
        bits=4, group_size=GROUP_SIZE, sym=False, desc_act=False,
        in_features=in_features, out_features=out_features,
        bias=has_bias, register_buffers=True,
    ).cuda().eval()
    generator = torch.Generator(device="cuda").manual_seed(
        20261229 + out_features
    )
    module.qweight.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qweight.shape,
            generator=generator, dtype=torch.int32, device="cuda",
        )
    )
    module.qzeros.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qzeros.shape,
            generator=generator, dtype=torch.int32, device="cuda",
        )
    )
    module.scales = (
        torch.rand(
            module.scales.shape, generator=generator, device="cuda"
        ) * 0.5 + 0.5
    ).to(scale_dtype)
    if has_bias:
        module.bias = torch.randn(
            out_features, generator=generator, device="cuda", dtype=bias_dtype
        )
    else:
        module.bias = None
    return module


def _pack_gptq_k(codes: torch.Tensor, bits: int) -> torch.Tensor:
    k, n = codes.shape
    pack_factor = 32 // bits
    shifts = (torch.arange(pack_factor, dtype=torch.int64) * bits).view(
        pack_factor, 1
    )
    words = (
        codes.reshape(k // pack_factor, pack_factor, n).to(torch.int64) << shifts
    ).sum(1)
    return words.to(torch.int32)


def _pack_gptq_n(codes: torch.Tensor, bits: int) -> torch.Tensor:
    groups, n = codes.shape
    pack_factor = 32 // bits
    shifts = torch.arange(pack_factor, dtype=torch.int64) * bits
    words = (
        codes.reshape(groups, n // pack_factor, pack_factor).to(torch.int64)
        << shifts
    ).sum(-1)
    return words.to(torch.int32)


def _fallback_tables(bits: int, seed: int, in_features: int, out_features: int):
    generator = torch.Generator().manual_seed(seed)
    groups = in_features // GROUP_SIZE
    maxq = (1 << bits) - 1
    codes = torch.randint(
        0,
        maxq + 1,
        (in_features, out_features),
        generator=generator,
        dtype=torch.int32,
    )
    zeros = torch.randint(
        0,
        maxq + 1,
        (groups, out_features),
        generator=generator,
        dtype=torch.int32,
    )
    scales = (
        torch.rand(
            (groups, out_features),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.5 + 0.5
    )
    scales[0, 0] = torch.nextafter(
        torch.tensor(0.5, dtype=torch.float32),
        torch.tensor(float("inf"), dtype=torch.float32),
    )
    return codes, zeros, scales


def _make_awq_marlin(cls, device, bits, seed, in_features=4096, out_features=4096):
    codes, zeros, scales = _fallback_tables(bits, seed, in_features, out_features)
    qweight, qzeros = pack_awq(codes, zeros, bits)
    layer = cls(
        bits=bits, group_size=GROUP_SIZE, desc_act=False, sym=False,
        in_features=in_features, out_features=out_features, bias=True,
        dtype=torch.float16,
        backend=BACKEND.MARLIN, register_buffers=True,
    ).to(device)
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        layer.qweight.copy_(qweight.to(device))
        layer.qzeros.copy_(qzeros.to(device))
        layer.scales = torch.nn.Parameter(
            scales.to(device), requires_grad=False
        )
        layer.bias.copy_(
            torch.randn(
                out_features, generator=generator, dtype=torch.float16
            ).to(device)
        )
        layer.post_init()
    assert layer._marlin_scale_fallback
    return layer


def _make_gptq_marlin(cls, device, bits, seed, in_features=4096, out_features=4096):
    codes, zeros, scales = _fallback_tables(bits, seed, in_features, out_features)
    layer = cls(
        bits=bits, group_size=GROUP_SIZE, desc_act=False, sym=False,
        in_features=in_features, out_features=out_features, bias=True,
        dtype=torch.float16,
        backend=BACKEND.MARLIN,
    ).to(device)
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        layer.qweight.copy_(_pack_gptq_k(codes, bits).to(device))
        layer.qzeros.copy_(_pack_gptq_n(zeros, bits).to(device))
        layer.scales = torch.nn.Parameter(
            scales.to(device), requires_grad=False
        )
        layer.g_idx.copy_(
            torch.arange(in_features, device=device, dtype=torch.int32)
            // GROUP_SIZE
        )
        layer.bias.copy_(
            torch.randn(
                out_features, generator=generator, dtype=torch.float16
            ).to(device)
        )
        layer.qzero_format(format=2)
        layer.post_init()
    assert layer._marlin_scale_fallback
    return layer


def _run_case(
    label, base_fn, cand_fn, *, device, rounds, iters, cpu=False, ignore=()
):
    if cpu:
        base_peak, base_out = _cpu_peak(base_fn, ignore)
        cand_peak, cand_out = _cpu_peak(cand_fn, ignore)
        result = ab(
            base_fn, cand_fn, rounds=rounds, iters=iters, warmup=2,
            warm_gpu_seconds=0, sync=lambda: None,
        )
    else:
        base_peak, base_out = _gpu_peak(base_fn)
        cand_peak, cand_out = _gpu_peak(cand_fn)
        result = ab(
            base_fn, cand_fn, rounds=rounds, iters=iters, warmup=2,
            warm_gpu_seconds=0.5,
        )
    parity = _parity(cand_out, base_out)
    print(
        f"{label:46} peak {base_peak:8.2f} -> {cand_peak:8.2f} MiB  "
        f"{format_result('', result).strip()}  parity={parity}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--cpu-rounds", type=int, default=4)
    parser.add_argument("--cpu-iters", type=int, default=4)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-gemm", action="store_true")
    parser.add_argument("--skip-gemv", action="store_true")
    parser.add_argument("--skip-marlin", action="store_true")
    parser.add_argument(
        "--marlin-shapes",
        default="4096x4096",
        help="comma-separated KxN shapes for the Marlin fallback cases",
    )
    parser.add_argument(
        "--marlin-rows",
        default="64,512",
        help="comma-separated token counts for the Marlin fallback cases",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        print(
            f"device={torch.cuda.get_device_name(device)} "
            f"torch={torch.__version__}"
        )

    baseline = {
        "gemm": _load_baseline_class(
            args.baseline_root,
            "gptqmodel/nn_modules/qlinear/gemm_awq.py",
            "gptqmodel.nn_modules.qlinear._baseline_gemm_awq",
            "AwqGEMMLinear",
        ),
        "gemv": _load_baseline_class(
            args.baseline_root,
            "gptqmodel/nn_modules/qlinear/gemv_fast_awq.py",
            "gptqmodel.nn_modules.qlinear._baseline_gemv_fast_awq",
            "AwqGEMVFastTorchLinear",
        ),
        "marlin": _load_baseline_class(
            args.baseline_root,
            "gptqmodel/nn_modules/qlinear/marlin.py",
            "gptqmodel.nn_modules.qlinear._baseline_marlin",
            "MarlinLinear",
        ),
        "awq_marlin": _load_baseline_class(
            args.baseline_root,
            "gptqmodel/nn_modules/qlinear/marlin_awq.py",
            "gptqmodel.nn_modules.qlinear._baseline_marlin_awq",
            "AwqMarlinLinear",
        ),
    }

    if not args.skip_gemm and device.type == "cuda" and awq_runtime_available():
        gemm_cases = [
            ("gemm fp16 1x4096->4096", 1, 4096, 4096, torch.float16, False, True),
            ("gemm fp16 512x4096->4096", 512, 4096, 4096, torch.float16, False, True),
            ("gemm fp16 512x4096->11008", 512, 4096, 11008, torch.float16, False, True),
            ("gemm fp16 2048x4096->4096", 2048, 4096, 4096, torch.float16, False, True),
            ("gemm fp16 4096x4096->4096", 4096, 4096, 4096, torch.float16, False, True),
            ("gemm fp16 2048x4096->11008", 2048, 4096, 11008, torch.float16, False, True),
            ("gemm fp16 4096x4096->11008", 4096, 4096, 11008, torch.float16, False, True),
            ("gemm fp16 4096x4096->11008 no-bias", 4096, 4096, 11008, torch.float16, False, False),
            ("gemm fp16 8192->4096 bias", 8192, 4096, 4096, torch.float16, False, True),
            ("gemm fp16 8192->4096 no-bias", 8192, 4096, 4096, torch.float16, False, False),
            ("gemm fp16 8192->11008 bias", 8192, 4096, 11008, torch.float16, False, True),
            ("gemm fp16 8192->11008 no-bias", 8192, 4096, 11008, torch.float16, False, False),
            ("gemm fp16 4096->16384 bias", 4096, 4096, 16384, torch.float16, False, True),
            ("gemm fp16 8192->16384 bias", 8192, 4096, 16384, torch.float16, False, True),
            ("gemm bf16 2048x4096->11008", 2048, 4096, 11008, torch.bfloat16, False, True),
            ("gemm bf16 2048x4096->4096", 2048, 4096, 4096, torch.bfloat16, False, True),
            ("gemm fp16 4096x4096->4096 no-bias", 4096, 4096, 4096, torch.float16, False, False),
            ("gemm wide 2048x4096->4096", 2048, 4096, 4096, torch.float16, True, True),
            ("gemm wide 2048x4096->11008", 2048, 4096, 11008, torch.float16, True, True),
            ("gemm wide 4096x4096->4096", 4096, 4096, 4096, torch.float16, True, True),
        ]
        for label, rows, in_features, out_features, dtype, wide, has_bias in gemm_cases:
            scale_dtype = torch.float32 if wide else dtype
            bias_dtype = torch.float32 if wide else dtype
            base_mod = _make_gemm(
                baseline["gemm"], in_features, out_features,
                scale_dtype, bias_dtype, has_bias,
            )
            cand_mod = _make_gemm(
                AwqGEMMLinear, in_features, out_features,
                scale_dtype, bias_dtype, has_bias,
            )
            x = torch.randn((rows, in_features), device=device, dtype=dtype)
            _run_case(
                label,
                lambda m=base_mod, x=x: m(x),
                lambda m=cand_mod, x=x: m(x),
                device=device, rounds=args.rounds, iters=args.iters,
            )
            del base_mod, cand_mod, x
            torch.cuda.empty_cache()

    if not args.skip_gemv and device.type == "cuda":
        in_features = out_features = 4096
        buffers = _gemv_fast_buffers(out_features, in_features, 20261229)
        base_mod = _make_gemv_fast(
            baseline["gemv"], buffers, in_features, out_features, device
        )
        cand_mod = _make_gemv_fast(
            AwqGEMVFastTorchLinear, buffers, in_features, out_features, device
        )
        for rows in (1, 128, 512):
            x = torch.randn(
                rows, in_features, device=device, dtype=torch.float16
            )
            _run_case(
                f"gemv_fast fp16 M={rows} 4096x4096",
                lambda m=base_mod, x=x: m(x),
                lambda m=cand_mod, x=x: m(x),
                device=device, rounds=args.rounds, iters=args.iters,
            )
            del x
        del base_mod, cand_mod, buffers
        torch.cuda.empty_cache()

    if not args.skip_marlin and device.type == "cuda":
        marlin_shapes = [tuple(int(value) for value in shape.split("x")) for shape in args.marlin_shapes.split(",")]
        marlin_rows = [int(rows) for rows in args.marlin_rows.split(",")]
        for label, base_cls, cand_cls, maker in [
            ("awq_marlin fallback", baseline["awq_marlin"], AwqMarlinLinear, _make_awq_marlin),
            ("gptq_marlin fallback", baseline["marlin"], MarlinLinear, _make_gptq_marlin),
        ]:
            for in_features, out_features in marlin_shapes:
                base_mod = maker(base_cls, device, 4, 20261231, in_features, out_features)
                cand_mod = maker(cand_cls, device, 4, 20261231, in_features, out_features)
                for rows in marlin_rows:
                    x = torch.randn(rows, in_features, device=device, dtype=torch.float16)
                    _run_case(
                        f"{label} fp16 M={rows} {in_features}x{out_features}",
                        lambda m=base_mod, x=x: m(x),
                        lambda m=cand_mod, x=x: m(x),
                        device=device,
                        rounds=args.rounds,
                        iters=args.iters,
                    )
                    del x
                del base_mod, cand_mod
                torch.cuda.empty_cache()

    if not args.skip_cpu and not args.skip_gemv:
        in_features = out_features = 4096
        buffers = _gemv_fast_buffers(out_features, in_features, 20261231)
        base_mod = _make_gemv_fast(
            baseline["gemv"], buffers, in_features, out_features,
            torch.device("cpu"),
        )
        cand_mod = _make_gemv_fast(
            AwqGEMVFastTorchLinear, buffers, in_features, out_features,
            torch.device("cpu"),
        )
        x = torch.randn(4, in_features, dtype=torch.float16)
        ignore = (
            x, base_mod.qweight, base_mod.qzeros, base_mod.scales,
            base_mod.bias, cand_mod.qweight, cand_mod.qzeros,
            cand_mod.scales, cand_mod.bias,
        )
        _run_case(
            "gemv_fast CPU fp16 M=4 4096x4096",
            lambda: base_mod(x), lambda: cand_mod(x),
            device=torch.device("cpu"),
            rounds=args.cpu_rounds, iters=args.cpu_iters, cpu=True,
            ignore=ignore,
        )


if __name__ == "__main__":
    main()
