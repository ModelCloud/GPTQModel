#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Same-commit A/B for model dequantization transient memory and latency.

Each case builds its inputs once, then alternates the pre-change full-plane
implementation and the installed tiled converter/materializer. Peak CUDA
allocation is a synchronized ``max_memory_allocated`` delta after cache
eviction; latency uses the alternating protocol in ``scripts/bench_ab.py``.

Run on an idle device:

    PYTHONPATH=. python scripts/bench_model_dequant_memory.py --device cuda:0
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear.torch import (
    TorchQuantEmbeddings,
    _decode_248_contiguous_weight,
    _decode_248_weight,
    _decode_248_work_dtype,
    _right_shift_unpack,
)
from gptqmodel.quantization.awq.utils.packing_utils import (
    reverse_awq_order,
    unpack_awq,
)
from gptqmodel.quantization.dtype import (
    decode_e8m0_scale,
    dequantize_f4_e2m1,
    dequantize_fp8,
)
from gptqmodel.utils.gemv import calculate_zeros_width
from gptqmodel.utils.model_dequant import (
    _expand_padded_block_scale,
    _ShardTensorLookup,
    convert_awq_file,
    convert_fp8_shard,
    convert_mx_shard,
    convert_nvfp4_shard,
    finalize_for_save,
)


MIB = 1024**2
KEY = "model.layers.0.mlp.down_proj.weight"


def _baseline_awq_gemm(qweight, qzeros, scales, bits):
    logical_out = scales.shape[-1]
    weight, zeros = unpack_awq(qweight, qzeros, bits, count=logical_out)
    weight, zeros = reverse_awq_order(weight, zeros, bits)
    weight = weight.to(torch.float32)
    zeros = zeros.to(torch.float32)
    groups = scales.shape[0]
    group_size = weight.shape[0] // groups
    scales_full = scales.to(torch.float32).repeat_interleave(group_size, dim=0)
    zeros_full = zeros.repeat_interleave(group_size, dim=0)
    return ((weight - zeros_full) * scales_full).t().contiguous()


def _baseline_awq_gemv(qweight, qzeros, scales, bits, group_size):
    codes, zeros = unpack_awq(qweight, qzeros, bits)
    codes = codes.to(torch.float32)
    zeros = zeros.to(torch.float32)
    in_features = codes.shape[1]
    groups = torch.arange(in_features, device=codes.device, dtype=torch.long) // group_size
    return (codes - zeros[:, groups]) * scales.to(torch.float32)[:, groups]


def _make_awq(path, layout, size, *, device):
    generator = torch.Generator().manual_seed(0)
    groups = size // 128
    if layout == "gemm":
        qweight = torch.randint(
            -(2**31), 2**31 - 1, (size, size // 8),
            generator=generator, dtype=torch.int32,
        )
        qzeros = torch.randint(
            -(2**31), 2**31 - 1, (groups, size // 8),
            generator=generator, dtype=torch.int32,
        )
        scales = (
            torch.rand((groups, size), generator=generator, dtype=torch.float32)
            * 0.5 + 0.5
        ).half()
    else:
        width = calculate_zeros_width(size, 128, 8)
        qweight = torch.randint(
            -(2**31), 2**31 - 1, (size, size // 8),
            generator=generator, dtype=torch.int32,
        )
        qzeros = torch.randint(
            -(2**31), 2**31 - 1, (size, width),
            generator=generator, dtype=torch.int32,
        )
        scales = torch.zeros((size, width * 8), dtype=torch.float16)
        scales[:, :groups] = (
            torch.rand((size, groups), generator=generator, dtype=torch.float32)
            * 0.5 + 0.5
        ).half()
    save_file(
        {
            KEY[:-len(".weight")] + ".qweight": qweight,
            KEY[:-len(".weight")] + ".qzeros": qzeros,
            KEY[:-len(".weight")] + ".scales": scales,
        },
        str(path),
    )


def _make_shards(root, size, device):
    generator = torch.Generator().manual_seed(7)
    cases = {}
    fp8_path = root / "fp8.safetensors"
    fp8_weight = torch.randint(
        0, 256, (size, size), generator=generator, dtype=torch.int32
    ).to(torch.uint8).view(torch.float8_e4m3fn)
    fp8_scale = (
        torch.rand((size // 128, size // 128), generator=generator, dtype=float)
        * 0.5 + 0.5
    )
    save_file({KEY: fp8_weight, KEY + "_scale_inv": fp8_scale}, str(fp8_path))
    fp8_lookup = _ShardTensorLookup(
        model_path=root,
        device=device,
        weight_map={KEY: fp8_path.name, KEY + "_scale_inv": fp8_path.name},
    )
    cases["fp8"] = (fp8_path, fp8_lookup)

    nv_path = root / "nvfp4.safetensors"
    nv_weight = torch.randint(
        0, 256, (size, size // 2), generator=generator, dtype=torch.uint8
    )
    nv_scale = torch.randint(
        1, 120, (size, size // 16), generator=generator, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    save_file(
        {
            KEY: nv_weight,
            KEY + "_scale": nv_scale,
            KEY + "_scale_2": torch.tensor(0.25),
        },
        str(nv_path),
    )
    cases["nvfp4"] = (nv_path, None)

    mx_path = root / "mx.safetensors"
    mx_weight = torch.randint(
        0, 256, (size, size), generator=generator, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    mx_scale = torch.randint(
        119, 135, (size, size // 32), generator=generator, dtype=torch.uint8
    )
    save_file(
        {
            KEY: mx_weight,
            KEY + "_scale": mx_scale,
            KEY + "_scale_2": torch.tensor(0.5),
        },
        str(mx_path),
    )
    cases["mx"] = (mx_path, None)
    return cases


def _peak_delta_mib(fn) -> float:
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        output = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del output
    torch.cuda.empty_cache()
    return peak


def _alternating_peak_mib(baseline, candidate, rounds: int) -> tuple[float, float]:
    samples = {"baseline": [], "candidate": []}
    for round_index in range(rounds):
        order = (
            (("baseline", baseline), ("candidate", candidate))
            if round_index % 2 == 0
            else (("candidate", candidate), ("baseline", baseline))
        )
        for name, fn in order:
            samples[name].append(_peak_delta_mib(fn))
    return (
        statistics.median(samples["baseline"]),
        statistics.median(samples["candidate"]),
    )


def _awq_case(root: Path, layout: str, size: int, device: str):
    path = root / f"awq_{layout}.safetensors"
    _make_awq(path, layout, size, device=device)
    qweight_key = KEY[:-len(".weight")] + ".qweight"
    qzeros_key = KEY[:-len(".weight")] + ".qzeros"
    scales_key = KEY[:-len(".weight")] + ".scales"

    def baseline():
        with safe_open(str(path), framework="pt", device=device) as reader:
            qweight = reader.get_tensor(qweight_key)
            qzeros = reader.get_tensor(qzeros_key)
            scales = reader.get_tensor(scales_key)
        if layout == "gemm":
            weight = _baseline_awq_gemm(qweight, qzeros, scales, 4)
        else:
            weight = _baseline_awq_gemv(qweight, qzeros, scales, 4, 128)
        return finalize_for_save(weight, torch.float16)

    def candidate():
        return convert_awq_file(
            path,
            torch.float16,
            device,
            config={"format": layout, "bits": 4, "group_size": 128},
        )[KEY]

    return baseline, candidate


def _fp8_case(root: Path, size: int, device: str, lookup):
    path = root / "fp8.safetensors"

    def baseline():
        with safe_open(str(path), framework="pt", device=device) as reader:
            weight = reader.get_tensor(KEY)
            scale_inv = reader.get_tensor(KEY + "_scale_inv")
        scale_arg = None
        scale_inv_arg = _expand_padded_block_scale(
            scale_inv, weight_shape=(size, size), block_shape=(128, 128)
        )
        scale_arg = torch.reciprocal(scale_inv.to(torch.float32))
        scale_inv_arg = None
        scale_arg = _expand_padded_block_scale(
            scale_arg, weight_shape=(size, size), block_shape=(128, 128)
        )
        deq = dequantize_fp8(
            weight,
            scale=scale_arg,
            scale_inv=scale_inv_arg,
            axis=None,
            target_dtype=torch.float16,
            scale_semantics="inverse",
        )
        return finalize_for_save(deq, torch.float16)

    def candidate():
        with safe_open(str(path), framework="pt", device=device) as reader:
            return convert_fp8_shard(
                reader,
                torch.float16,
                block_shape=(128, 128),
                scale_semantics="inverse",
                tensor_lookup=lookup,
            )[KEY]

    return baseline, candidate


def _nvfp4_case(root: Path, device: str):
    path = root / "nvfp4.safetensors"

    def baseline():
        with safe_open(str(path), framework="pt", device=device) as reader:
            weight = reader.get_tensor(KEY)
            scale = reader.get_tensor(KEY + "_scale")
            scale_2 = reader.get_tensor(KEY + "_scale_2")
        block_scale = scale.float()
        combined = block_scale * scale_2.float()
        deq = dequantize_f4_e2m1(
            weight, scale=combined, axis=None, target_dtype=torch.float16
        )
        return finalize_for_save(deq, torch.float16)

    def candidate():
        with safe_open(str(path), framework="pt", device=device) as reader:
            return convert_nvfp4_shard(
                reader, torch.float16, raw_e4m3_scales=True
            )[KEY]

    return baseline, candidate


def _mx_case(root: Path, device: str):
    path = root / "mx.safetensors"

    def baseline():
        with safe_open(str(path), framework="pt", device=device) as reader:
            weight = reader.get_tensor(KEY)
            e8m0 = reader.get_tensor(KEY + "_scale")
            scale_2 = reader.get_tensor(KEY + "_scale_2")
        scale = decode_e8m0_scale(e8m0).to(torch.float32) * scale_2.to(torch.float32)
        dense = dequantize_fp8(
            weight, scale=scale, axis=None, target_dtype=torch.float32
        )
        return finalize_for_save(dense, torch.float16)

    def candidate():
        with safe_open(str(path), framework="pt", device=device) as reader:
            return convert_mx_shard(reader, torch.float16)[KEY]

    return baseline, candidate


def _embedding_case(size: int, device: str):
    module = TorchQuantEmbeddings(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=size,
        out_features=size,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
        compile=False,
    )
    module.post_init()
    module.set_embedding_output_dtype(torch.bfloat16)
    generator = torch.Generator().manual_seed(5)
    module.qweight.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qweight.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.qzeros.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qzeros.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.scales.copy_(
        torch.rand(module.scales.shape, generator=generator, dtype=torch.float32)
        * 0.5 + 0.5
    )
    module.g_idx.copy_(torch.arange(size, dtype=torch.int32) // 128)
    module = module.to(device)
    decode_dtype = module._embedding_decode_dtype(torch.bfloat16)

    def baseline():
        return module.dequantize_weight(dtype=decode_dtype).detach().to(
            dtype=torch.bfloat16
        )

    def candidate():
        return module.dequantize_weight_tiled(
            dtype=torch.bfloat16, decode_dtype=decode_dtype
        )

    return baseline, candidate


def _linear_case(size: int, device: str):
    bits, pack_factor, maxq, group_size = 4, 8, 15, 128
    dequant_dtype = torch.int8
    decode_dtype = torch.float16
    generator = torch.Generator().manual_seed(7)
    groups = size // group_size
    rows = size // pack_factor
    qweight = torch.randint(
        -(2**31), 2**31 - 1, (rows, size),
        generator=generator, dtype=torch.int32,
    ).to(device)
    zeros = torch.randint(
        0, maxq + 1, (groups, size),
        generator=generator, dtype=dequant_dtype,
    ).to(device)
    scales = (
        torch.rand(groups, size, generator=generator) * 0.02 + 1e-4
    ).to(torch.float16).to(device)
    g_idx = torch.arange(size, dtype=torch.int64).to(device) // group_size
    shifts = (
        torch.arange(0, 32, bits, dtype=torch.int32)
        .reshape(1, pack_factor, 1)
        .to(device)
    )
    wide = decode_dtype != scales.dtype
    work_dtype = _decode_248_work_dtype(scales.dtype, decode_dtype)

    def baseline():
        weight = torch.bitwise_and(
            _right_shift_unpack(
                qweight.unsqueeze(1).expand(-1, pack_factor, -1),
                shifts,
                dequant_dtype,
            ),
            maxq,
        )
        weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])
        return _decode_248_contiguous_weight(
            weight,
            zeros,
            scales,
            in_features=size,
            group_size=group_size,
            wide=wide,
            work_dtype=work_dtype,
            decode_dtype=decode_dtype,
        )

    def candidate():
        return _decode_248_weight(
            qweight,
            zeros,
            g_idx,
            scales,
            pack_factor=pack_factor,
            wf_unsqueeze_neg_one=shifts,
            dequant_dtype=dequant_dtype,
            maxq=maxq,
            in_features=size,
            decode_dtype=decode_dtype,
            num_itr=1,
            contiguous_group_size=group_size,
        )

    return baseline, candidate


CASES = (
    "awq_gemm",
    "awq_gemv",
    "fp8",
    "nvfp4",
    "mx",
    "embedding",
    "torch_linear",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--memory-rounds", type=int, default=4)
    parser.add_argument(
        "--case",
        action="append",
        choices=CASES,
        help="case to run; repeatable (default: all)",
    )
    parser.add_argument("--allow-noisy", action="store_true")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error("CUDA is required for peak-allocation measurement")
    if args.rounds < 4 or args.memory_rounds < 1 or args.iters < 1:
        parser.error("rounds must be at least 4; memory-rounds and iters must be positive")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    print(
        f"device={torch.cuda.get_device_name(torch.cuda.current_device())} "
        f"torch={torch.__version__} size={args.size}"
    )

    def self_check_work():
        a = torch.randn(512, 512, dtype=torch.float16, device=device)
        b = torch.randn(512, 512, dtype=torch.float16, device=device)
        return lambda: torch.mm(a, b)

    check = self_check(
        self_check_work(),
        rounds=max(4, args.rounds),
        iters=max(10, args.iters),
        warmup=2,
        warm_gpu_seconds=0.2,
        warm_gpu_device=device,
    )
    print(format_result("A/A self-check", check))
    if check.is_effect and not args.allow_noisy:
        print("A/A self-check exceeded its noise floor; rerun on an idle GPU.")
        return 1

    selected = args.case or list(CASES)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        shard_cases = _make_shards(root, args.size, str(device))
        fp8_lookup = shard_cases["fp8"][1]
        for name in selected:
            if name == "awq_gemm":
                baseline, candidate = _awq_case(root, "gemm", args.size, str(device))
            elif name == "awq_gemv":
                baseline, candidate = _awq_case(root, "gemv", args.size, str(device))
            elif name == "fp8":
                baseline, candidate = _fp8_case(
                    root, args.size, str(device), fp8_lookup
                )
            elif name == "nvfp4":
                baseline, candidate = _nvfp4_case(root, str(device))
            elif name == "mx":
                baseline, candidate = _mx_case(root, str(device))
            elif name == "embedding":
                baseline, candidate = _embedding_case(args.size, str(device))
            else:
                baseline, candidate = _linear_case(args.size, str(device))

            old_peak, new_peak = _alternating_peak_mib(
                baseline, candidate, args.memory_rounds
            )
            result = ab(
                baseline,
                candidate,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=0.2,
                warm_gpu_device=device,
            )
            print(
                f"{name}: peak old={old_peak:.2f} MiB new={new_peak:.2f} MiB | "
                f"{format_result('latency', result)}"
            )
            del baseline, candidate
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
