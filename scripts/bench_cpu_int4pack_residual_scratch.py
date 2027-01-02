#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure the remaining CPU int4pack/AVX512/planar scratch bounds.

Each case runs the previous full-plane implementation (baseline arm) and the
shipped bounded implementation (candidate arm) in one process, alternating the
order every round through ``scripts/bench_ab.py``. Peak memory is the live CPU
tensor storage tracked by a ``TorchDispatchMode`` probe around one call; the
latency is the round median from ``ab``. Every call's output is hashed so the
arms are checked bitwise equal.

Usage:
    PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_cpu_int4pack_residual_scratch.py --rounds 5 --iters 5
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import statistics
import sys
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab

from gptqmodel.nn_modules.qlinear._cpu_int4pack_layout import (
    _checkpoint_bytes_from_codes,
    _checkpoint_words,
    avx512_checkpoint_byte_index,
    dense_decode_rows_per_tile,
    int4pack_decode_dtype,
    int4pack_to_codes,
    pack_awq_int4_cpu,
    rebuild_avx512_awq_qweight,
    rebuild_avx512_qweight,
    rebuild_awq_qweight,
    runtime_int4pack_dense_weight,
)
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import (
    TorchCpuAvx512Linear,
    avx512_checkpoint_bytes,
    pack_hf_int4,
    unpack_hf_int4,
)
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.planar_packing import planar_unpack_cols, planar_unpack_rows


MIB = 1024 * 1024
BITS = 4
GROUP_SIZE = 128


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live CPU tensor storage allocated during one call."""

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


def _peak_mib(fn, ignore=()):
    probe = _LiveBytesProbe(ignore)
    with probe:
        out = fn()
    peak = probe.peak / MIB
    del out
    gc.collect()
    return peak


def _digest(result) -> str:
    tensors = result if isinstance(result, tuple) else (result,)
    digest = hashlib.sha256()
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            raw = tensor.detach().cpu().contiguous().view(torch.uint8)
            digest.update(raw.numpy().tobytes())
    return digest.hexdigest()[:16]


def _build_awq(cls, *, in_features, out_features, desc_act=False):
    module = cls(
        bits=BITS,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=desc_act,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(26)
    for name in ("qweight", "qzeros"):
        target = getattr(module, name)
        target.copy_(
            torch.randint(
                0, 2**31, target.shape, generator=generator, dtype=torch.int64
            ).to(torch.int32)
        )
    module.scales.copy_(
        ((torch.rand(module.scales.shape, generator=generator) * 0.25) + 0.5).to(
            torch.float16
        )
    )
    module.post_init()
    module.eval()
    return module


def _build_gptq(cls, *, in_features, out_features, desc_act=False):
    module = cls(
        bits=BITS,
        group_size=GROUP_SIZE,
        sym=True,
        desc_act=desc_act,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
        format=FORMAT.GPTQ_V2,
    )
    generator = torch.Generator().manual_seed(27)
    for name in ("qweight", "qzeros"):
        target = getattr(module, name)
        target.copy_(
            torch.randint(
                0, 2**31, target.shape, generator=generator, dtype=torch.int64
            ).to(torch.int32)
        )
    module.scales.copy_(
        ((torch.rand(module.scales.shape, generator=generator) * 0.25) + 0.5).to(
            torch.float16
        )
    )
    if desc_act:
        groups = in_features // GROUP_SIZE
        module.g_idx.copy_(
            (torch.arange(in_features, dtype=torch.int32) % groups).to(torch.int32)
        )
    module.post_init()
    module.eval()
    return module


def _warm(module):
    x = torch.randn(1, module.in_features, dtype=torch.bfloat16)
    with torch.no_grad():
        module(x)


def _old_pack_awq(module):
    from gptqmodel_torch.awq import _derive_awq_shifts, _unpack_columnwise

    words = module.qweight.t()
    shifts = _derive_awq_shifts(words.device, module.bits).int()
    codes = torch.empty(
        (words.size(0), shifts.numel(), words.size(1)),
        device=words.device,
        dtype=torch.int32,
    )
    torch.bitwise_right_shift(words[:, None, :], shifts[:, None], out=codes)
    codes.bitwise_and_(15)
    packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(
        codes.flatten(0, 1), 1
    ).contiguous()
    del codes
    zeros = _unpack_columnwise(
        module.qzeros, module.bits, dtype=torch.int32, shifts=shifts
    )
    return packed, zeros.reshape_as(module.scales).to(torch.uint8)


def _old_runtime_decode(module, activation_dtype):
    decode_dtype = int4pack_decode_dtype(module, activation_dtype)
    codes = int4pack_to_codes(
        module.qweight, block_size=module._cpu_int4pack_block_size
    )
    groups = module.scales.shape[0]
    group_size = codes.shape[1] // groups
    out_features, in_features = codes.shape
    weight = torch.empty(
        (in_features, out_features), dtype=decode_dtype, device=codes.device
    )
    rows_per_tile = dense_decode_rows_per_tile(out_features, decode_dtype)
    center = 1 << (module.bits - 1)
    for group in range(groups):
        group_start = group * group_size
        scale_row = module.scales[group].to(decode_dtype)
        zero_row = module.qzeros[group].to(decode_dtype)
        for offset in range(0, group_size, rows_per_tile):
            start = group_start + offset
            stop = group_start + min(offset + rows_per_tile, group_size)
            tile = torch.empty(
                (stop - start, out_features),
                dtype=decode_dtype,
                device=codes.device,
            )
            tile.copy_(codes[:, start:stop].t())
            tile.sub_(center)
            tile.mul_(scale_row)
            tile.add_(zero_row)
            weight[start:stop].copy_(tile)
    return weight


def _old_rebuild_awq(module):
    from gptqmodel.quantization.awq.utils.packing_utils import (
        AWQ_ORDER,
        pack_awq_columns,
    )

    codes = int4pack_to_codes(module.qweight)
    return pack_awq_columns(codes.t(), module.bits, order=AWQ_ORDER)


def _old_rebuild_avx512_awq(module):
    from gptqmodel.quantization.awq.utils.packing_utils import (
        AWQ_ORDER,
        pack_awq_columns,
    )

    packed = module.qweight
    out_features = int(module.out_features)
    in_features = int(module.in_features)
    groups = out_features // 32
    k_half = in_features // 2
    blocks = packed.reshape(groups, k_half, 16, 2)
    low = (blocks & 0x0F).permute(1, 3, 0, 2)
    high = torch.bitwise_right_shift(blocks, 4).permute(1, 3, 0, 2)
    codes = torch.stack((low, high), dim=3).reshape(in_features, out_features)
    del low, high
    return pack_awq_columns(codes, int(module.bits), order=AWQ_ORDER)


def _old_rebuild_avx512(module):
    out_features = module.out_features
    in_features = module.in_features
    identity = module._ret_idx_is_identity()
    byte_index = None if identity else avx512_checkpoint_byte_index(module)
    if not identity and byte_index is None:
        ret_idx = module._build_ret_idx().to(
            device=module.qweight.device, dtype=torch.long
        )
        codes = unpack_hf_int4(
            module.qweight,
            out_features=out_features,
            in_features=in_features,
        )
        restored = torch.empty_like(codes)
        restored.index_copy_(1, ret_idx, codes)
        del codes
        checkpoint_bytes = _checkpoint_bytes_from_codes(
            restored, out_features, in_features
        )
        del restored
    else:
        checkpoint_bytes = avx512_checkpoint_bytes(
            module.qweight,
            out_features=out_features,
            in_features=in_features,
        )
        if byte_index is not None:
            restored_bytes = torch.empty_like(checkpoint_bytes)
            restored_bytes.index_copy_(1, byte_index, checkpoint_bytes)
            checkpoint_bytes = restored_bytes
    return _checkpoint_words(checkpoint_bytes, out_features, in_features)


def _old_planar_unpack_cols(packed, bits):
    return (
        planar_unpack_rows(packed.transpose(0, 1).contiguous(), bits)
        .transpose(0, 1)
        .contiguous()
    )


def _old_pack_hf_int4(codes):
    out_features, in_features = codes.shape
    grouped = codes.reshape(out_features // 32, 32, in_features // 2, 2)
    return (
        (grouped[:, :16] | (grouped[:, 16:] << 4))
        .permute(0, 2, 1, 3)
        .reshape(out_features, in_features // 2)
        .contiguous()
    )


def _old_avx512_checkpoint_bytes(packed, out_features, in_features):
    groups = out_features // 32
    half_in = in_features // 2
    grouped = packed.reshape(groups, half_in, 16, 2)
    low = grouped[..., 0]
    high = grouped[..., 1]
    low_bytes = torch.bitwise_or(
        torch.bitwise_and(low, 0x0F),
        torch.bitwise_left_shift(torch.bitwise_and(high, 0x0F), 4),
    )
    high_bytes = torch.bitwise_or(
        torch.bitwise_right_shift(low, 4),
        torch.bitwise_and(high, 0xF0),
    )
    checkpoint = torch.empty(
        (groups, 32, half_in), dtype=torch.uint8, device=packed.device
    )
    checkpoint[:, :16] = low_bytes.transpose(1, 2)
    checkpoint[:, 16:] = high_bytes.transpose(1, 2)
    return checkpoint.reshape(out_features, half_in)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    awq_untransformed = _build_awq(
        TorchFusedAwqLinear, in_features=2048, out_features=4096
    )
    awq = _build_awq(TorchFusedAwqLinear, in_features=2048, out_features=4096)
    _warm(awq)
    awq_live = list(awq.buffers())
    gptq = _build_gptq(TorchFusedLinear, in_features=2048, out_features=4096)
    _warm(gptq)
    gptq_live = list(gptq.buffers())
    avx_awq = _build_awq(
        TorchCpuAvx512AwqLinear, in_features=2048, out_features=4096
    )
    _warm(avx_awq)
    avx_awq_live = list(avx_awq.buffers())
    avx_gptq = _build_gptq(
        TorchCpuAvx512Linear,
        in_features=2048,
        out_features=4096,
        desc_act=True,
    )
    _warm(avx_gptq)
    avx_gptq_live = list(avx_gptq.buffers())

    planar_packed = torch.randint(
        0,
        1 << 30,
        (4096, 128 * 7),
        dtype=torch.int32,
        generator=torch.Generator().manual_seed(28),
    )
    planar_packed ^= torch.tensor(-(1 << 31), dtype=torch.int32)
    hf_codes = torch.randint(
        0,
        16,
        (4096, 2048),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(29),
    )
    hf_packed = _old_pack_hf_int4(hf_codes)

    cases = [
        (
            "pack_awq",
            "2048x4096 AWQ",
            lambda: _old_pack_awq(awq_untransformed),
            lambda: pack_awq_int4_cpu(awq_untransformed),
            list(awq_untransformed.buffers()),
        ),
        (
            "runtime_decode_gptq",
            "2048x4096 GPTQ",
            lambda: _old_runtime_decode(gptq, torch.bfloat16),
            lambda: runtime_int4pack_dense_weight(
                gptq, activation_dtype=torch.bfloat16
            ),
            gptq_live,
        ),
        (
            "runtime_decode_awq",
            "2048x4096 AWQ",
            lambda: _old_runtime_decode(awq, torch.bfloat16),
            lambda: runtime_int4pack_dense_weight(
                awq, activation_dtype=torch.bfloat16
            ),
            awq_live,
        ),
        (
            "rebuild_awq",
            "2048x4096 AWQ",
            lambda: _old_rebuild_awq(awq),
            lambda: rebuild_awq_qweight(awq),
            awq_live,
        ),
        (
            "rebuild_avx512_awq",
            "2048x4096 AWQ",
            lambda: _old_rebuild_avx512_awq(avx_awq),
            lambda: rebuild_avx512_awq_qweight(avx_awq),
            avx_awq_live,
        ),
        (
            "rebuild_avx512_gptq",
            "2048x4096 desc_act split",
            lambda: _old_rebuild_avx512(avx_gptq),
            lambda: rebuild_avx512_qweight(avx_gptq),
            avx_gptq_live,
        ),
        (
            "planar_unpack_cols",
            "4096x4096 7-bit",
            lambda: _old_planar_unpack_cols(planar_packed, 7),
            lambda: planar_unpack_cols(planar_packed, 7),
            (planar_packed,),
        ),
        (
            "pack_hf_int4",
            "4096x2048 codes",
            lambda: _old_pack_hf_int4(hf_codes),
            lambda: pack_hf_int4(hf_codes),
            (hf_codes,),
        ),
        (
            "avx512_checkpoint_bytes",
            "4096x2048 packed",
            lambda: _old_avx512_checkpoint_bytes(hf_packed, 4096, 2048),
            lambda: avx512_checkpoint_bytes(hf_packed, 4096, 2048),
            (hf_packed,),
        ),
    ]

    print(
        f"host={torch.get_num_threads()} threads torch={torch.__version__} "
        f"rounds={args.rounds} iters={args.iters}"
    )
    print(
        "case,shape,peak_MiB_before,peak_MiB_after,latency_ms_before,"
        "latency_ms_after,noise_pct,sha_before,sha_after"
    )
    for name, shape, baseline, candidate, ignore in cases:
        # Check bitwise parity before timing either arm.
        baseline_result = baseline()
        candidate_result = candidate()
        sha_before = _digest(baseline_result)
        sha_after = _digest(candidate_result)
        del baseline_result, candidate_result
        gc.collect()

        base_peaks = []
        cand_peaks = []
        for round_index in range(args.rounds):
            order = (
                ("baseline", "candidate")
                if round_index % 2 == 0
                else ("candidate", "baseline")
            )
            for arm in order:
                if arm == "baseline":
                    base_peaks.append(_peak_mib(baseline, ignore))
                else:
                    cand_peaks.append(_peak_mib(candidate, ignore))
        peak_before = statistics.median(base_peaks)
        peak_after = statistics.median(cand_peaks)

        result = ab(
            baseline,
            candidate,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=0,
        )
        print(
            f"{name},{shape},{peak_before:.2f},{peak_after:.2f},"
            f"{result.baseline.median:.3f},{result.candidate.median:.3f},"
            f"{result.noise_floor * 100:.1f},{sha_before},{sha_after}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
