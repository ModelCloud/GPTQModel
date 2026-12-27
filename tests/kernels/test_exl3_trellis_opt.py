# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression, oracle, and portability tests for EXL3 SM120 Viterbi & LDLQ optimizations."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_q
from tests.kernels.test_exllamav3_quantize_tiles import _codebook


def test_quantize_cu_rocm_and_compact_guards_clean():
    """Verify quantize.cu guards CUDA-only PTX/intrinsics and retains 64 KiB compact K=2."""
    cu_path = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "exllamav3" / "quant" / "quantize.cu"
    text = cu_path.read_text(encoding="utf-8")

    # Compact 64 KiB LDS K=2 path must remain intact
    assert "quantize_tiles_compact_instances" in text
    assert "if constexpr (compact) __syncthreads();" in text

    # Track active preprocessor #if/#else/#endif stack and verify every
    # CUDA-only intrinsic/PTX mnemonic appears inside a HIP/ROCm exclusion guard.
    cuda_only_tokens = (
        "dp4a.u32.u32",
        "lop3.b32",
        "__hlt2_mask",
        "__hmin2",
        "cudaDevAttrMaxSharedMemoryPerBlockOptin",
    )
    found = dict.fromkeys(cuda_only_tokens, 0)
    guard_stack: list[str] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith("#if"):
            excludes_rocm = "!defined(__HIP_PLATFORM_AMD__)" in stripped and "!defined(USE_ROCM)" in stripped
            is_rocm_only = (
                "defined(__HIP_PLATFORM_AMD__)" in stripped and "!defined(__HIP_PLATFORM_AMD__)" not in stripped
            )
            if excludes_rocm:
                guard_stack.append("cuda_only")
            elif is_rocm_only:
                guard_stack.append("rocm_only")
            else:
                guard_stack.append("other")
        elif stripped.startswith("#else"):
            if guard_stack:
                top = guard_stack[-1]
                if top == "rocm_only":
                    guard_stack[-1] = "cuda_only"
                elif top == "cuda_only":
                    guard_stack[-1] = "rocm_only"
        elif stripped.startswith("#endif"):
            if guard_stack:
                guard_stack.pop()

        for tok in cuda_only_tokens:
            if tok in raw_line:
                found[tok] += 1
                assert "cuda_only" in guard_stack, (
                    f"CUDA-only {tok} at quantize.cu:{lineno} is not guarded against HIP/ROCm (stack={guard_stack})"
                )

    for tok, count in found.items():
        assert count > 0, f"expected {tok} in quantize.cu"


def test_quantize_cu_shared_stream_pair_and_poison_guards():
    """Verify CPU-side source contracts for shared-stream launch-pair isolation,
    launch-error flag cleanup, and full-tile failure-safe output poisoning."""
    cu_path = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "exllamav3" / "quant" / "quantize.cu"
    text = cu_path.read_text(encoding="utf-8")

    # Pointer-stable per-(device, stream) Entry holding its own launch_mtx
    assert "std::unique_ptr<Entry>" in text
    assert "std::mutex launch_mtx;" in text
    assert "std::lock_guard<std::mutex> stream_pair_lock(status_entry->launch_mtx);" in text

    # Launch pair must both sit inside the stream_pair_lock block with error cleanup
    lock_pos = text.index("std::lock_guard<std::mutex> stream_pair_lock(status_entry->launch_mtx);")
    fast_pos = text.index("quantize_tiles_kernel_fn<<<", lock_pos)
    rescaled_pos = text.index("quantize_tiles_rescaled_kernel<<<", fast_pos)
    post_rescaled = text[rescaled_pos : rescaled_pos + 900]
    assert "cudaGetLastError()" in text[fast_pos:rescaled_pos]
    assert "cudaMemsetAsync(status_entry->d_flag, 0, sizeof(int), stream)" in text[fast_pos:rescaled_pos]
    assert "cudaGetLastError()" in post_rescaled
    assert "cudaMemsetAsync(status_entry->d_flag, 0, sizeof(int), stream)" in post_rescaled

    # Failure-safe full-tile poisoning in fast kernel on both non-finite and saturated paths
    assert "atomicOr(status_flags, EXL3_STATUS_NONFINITE)" in text
    assert text.count("atomicOr(status_flags, EXL3_STATUS_SATURATED)") >= 2
    assert text.count("out_idx[ri] = 0;") >= 3


def test_stream_status_flag_uses_pytorch_caching_allocator_contract():
    """The per-(device, stream) status flag is an Entry-owned tensor from PyTorch's
    caching allocator on that stream, never a raw cudaMalloc/cudaFree."""
    repo_root = Path(__file__).resolve().parents[2]
    cu_text = (repo_root / "gptqmodel_ext" / "exllamav3" / "quant" / "quantize.cu").read_text(encoding="utf-8")
    cu_code = "\n".join(line.split("//", 1)[0] for line in cu_text.splitlines())
    assert "at::Tensor flag_tensor;" in cu_code
    assert "c10::cuda::CUDAStreamGuard stream_guard(cuda_stream);" in cu_code
    assert "at::empty(" in cu_code
    assert "cudaMalloc(" not in cu_code
    assert "cudaFree(" not in cu_code


def test_concurrent_hessian_finalize_contracts():
    """CPU-side source contracts for concurrent single_use Hessian finalization:
    1. DevCtx::get_num_sms reads a lock-free std::atomic<int> cache.
    2. prepare_capture_H / finalize_capture_H skip finalize_capture_H_mutex for single_use H_data.
    3. block_ldl runs the one-time CUDA linalg init inside its OOM try-block and its
       CPU OOM fallback does not call global free_mem()/gc.collect()/empty_cache().
    4. The Hadamard cache normalizes an indexless cuda device to current_device()."""
    repo_root = Path(__file__).resolve().parents[2]
    devctx_h = (repo_root / "gptqmodel_ext" / "exllamav3" / "quant" / "exl3_devctx.cuh").read_text(encoding="utf-8")
    devctx_cu = (repo_root / "gptqmodel_ext" / "exllamav3" / "quant" / "exl3_devctx.cu").read_text(encoding="utf-8")
    py_text = (repo_root / "gptqmodel" / "exllamav3" / "modules" / "quant" / "exl3_lib" / "quantize.py").read_text(
        encoding="utf-8"
    )

    assert "std::atomic<int> num_sms[MAX_DEVICES];" in devctx_h
    assert "num_sms[device].load(std::memory_order_acquire)" in devctx_cu
    assert "num_sms[device].store(count, std::memory_order_release)" in devctx_cu

    assert 'contextlib.nullcontext() if H_data.get("single_use") else finalize_capture_H_mutex' in py_text
    assert py_text.count("with _capture_H_lock(H_data):") == 2
    assert "_ensure_cuda_linalg_initialized(" in py_text

    block_ldl_start = py_text.index("def block_ldl(")
    block_ldl_end = py_text.index("def ldlq(", block_ldl_start)
    block_ldl_code = "\n".join(line.split("#", 1)[0] for line in py_text[block_ldl_start:block_ldl_end].splitlines())
    assert block_ldl_code.index("try:") < block_ldl_code.index("_ensure_cuda_linalg_initialized(")
    assert "free_mem(" not in block_ldl_code
    assert "gc.collect(" not in block_ldl_code
    assert "empty_cache(" not in block_ldl_code

    had_text = (repo_root / "gptqmodel" / "exllamav3" / "util" / "hadamard.py").read_text(encoding="utf-8")
    assert 'dev.type == "cuda" and dev.index is None' in had_text
    assert 'torch.device("cuda", torch.cuda.current_device())' in had_text


def test_edge_row_bytes_compact_sizing():
    assert exl3_q._edge_row_bytes(1) == 16384
    assert exl3_q._edge_row_bytes(2) == 8192
    assert exl3_q._edge_row_bytes(3) == 4096
    assert exl3_q._edge_row_bytes(4) == 2048
    assert exl3_q._edge_row_bytes(5) == 2048
    assert exl3_q._edge_row_bytes(6) == 1024
    assert exl3_q._edge_row_bytes(7) == 512
    assert exl3_q._edge_row_bytes(8) == 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("K", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
def test_compact_edges_and_persistent_wrap_match_legacy_exact(K: int, codebook: str):
    """Compact uint8 temp_edges and persistent multi-tile wrap-around must match
    legacy int16 single-wave execution bit-for-bit across all K=2..8 and codebooks."""
    from gptqmodel.exllamav3.ext import exllamav3_ext

    edges = 65536 >> K
    row_bytes = exl3_q._edge_row_bytes(K)
    mcg = codebook == "mcg"
    mul1 = codebook == "mul1"

    cb_id = {"3inst": 1, "mcg": 2, "mul1": 3}[codebook]
    gen = torch.Generator().manual_seed(9100 + K * 31 + cb_id)
    num_tiles = 7
    src = torch.randn((num_tiles, 256), generator=gen, dtype=torch.float32).cuda()

    # Reference: legacy int16 temp_edges with 1 slot per tile (no wrap-around)
    ref_out = torch.empty_like(src)
    ref_idx = torch.empty_like(src, dtype=torch.int16)
    ref_costs = torch.empty((num_tiles, 2, edges), device="cuda", dtype=torch.float16)
    ref_edges = torch.empty((num_tiles, 256, edges), device="cuda", dtype=torch.int16)
    exllamav3_ext.quantize_tiles(src, ref_out, ref_idx, ref_costs, ref_edges, K, mcg, mul1)

    # Candidate: compact uint8 temp_edges with persistent wrap-around (slots < num_tiles)
    for slots in (1, 2, 3):
        cand_out = torch.empty_like(src)
        cand_idx = torch.empty_like(src, dtype=torch.int16)
        cand_costs = torch.empty((slots, 2, edges), device="cuda", dtype=torch.float16)
        cand_edges = torch.empty((slots, 256, row_bytes), device="cuda", dtype=torch.uint8)
        exllamav3_ext.quantize_tiles(src, cand_out, cand_idx, cand_costs, cand_edges, K, mcg, mul1)
        torch.cuda.synchronize()
        assert torch.equal(cand_out, ref_out), f"output mismatch K={K} cb={codebook} slots={slots}"
        assert torch.equal(cand_idx, ref_idx), f"index mismatch K={K} cb={codebook} slots={slots}"


def _pure_torch_unpack_from_low_k_bits(idx_i16: torch.Tensor, K: int) -> torch.Tensor:
    """Independent pure-Torch circular EXL3 trellis pack + unpack from low K bits."""
    idx_u16 = idx_i16.detach().cpu().to(torch.int64) & 0xFFFF
    num_tiles, length = idx_u16.shape
    assert length == 256
    total_bits = 256 * K
    mask_k = (1 << K) - 1
    out = torch.empty((num_tiles, 256), dtype=torch.int64)
    for t in range(num_tiles):
        bits = []
        for i in range(256):
            v = int(idx_u16[t, i].item()) & mask_k
            for shift in range(K - 1, -1, -1):
                bits.append((v >> shift) & 1)
        for i in range(256):
            end = (i + 1) * K
            word = 0
            for offset in range(16):
                bit_pos = (end - 16 + offset) % total_bits
                word = (word << 1) | bits[bit_pos]
            out[t, i] = word
    return out


def _assert_tail_biting_and_packed_consistency(
    out: torch.Tensor,
    idx: torch.Tensor,
    K: int,
    codebook: str,
) -> None:
    """Verify shift-register closure, pure-Torch unpack, and native pack+reconstruct parity."""
    from gptqmodel.exllamav3.ext import exllamav3_ext

    assert torch.isfinite(out).all()
    idx_u16 = idx.detach().cpu().to(torch.int64) & 0xFFFF
    overlap_mask = (1 << (16 - K)) - 1

    # 1. Exact shift-register invariant at every step including wrap-around 255 -> 0
    next_idx = torch.roll(idx_u16, shifts=-1, dims=1)
    assert torch.equal(idx_u16 & overlap_mask, next_idx >> K), (
        f"Broken tail-biting shift-register transition for K={K}, cb={codebook}"
    )

    # 2. Independent pure-Torch bitstream pack + unpack + codebook decode parity
    pure_unpacked = _pure_torch_unpack_from_low_k_bits(idx, K)
    assert torch.equal(pure_unpacked, idx_u16), (
        f"Pure-Torch circular unpack diverged from output_indices for K={K}, cb={codebook}"
    )
    lut = _codebook(codebook)
    pure_decoded = lut[pure_unpacked]
    torch.testing.assert_close(out.detach().cpu(), pure_decoded, rtol=0, atol=0)

    # 3. Native pack_trellis -> unpack_trellis & reconstruct parity (requires multiples of 8 tiles)
    num_tiles = idx.shape[0]
    if num_tiles % 8 == 0:
        mcg = codebook == "mcg"
        mul1 = codebook == "mul1"
        idx_blk = idx.reshape(1, num_tiles, 256).contiguous()
        packed = exl3_q.pack_trellis(idx_blk, {"K": K})
        unpacked_native = torch.empty_like(idx_blk)
        exllamav3_ext.unpack_trellis(unpacked_native, packed, K)
        recon_fp16 = torch.empty((16, num_tiles * 16), device=idx.device, dtype=torch.float16)
        exllamav3_ext.reconstruct(recon_fp16, packed, K, mcg, mul1)
        torch.cuda.synchronize()

        assert torch.equal(unpacked_native, idx_blk), (
            f"Native unpack_trellis(pack_trellis(idx)) != idx for K={K}, cb={codebook}"
        )
        expected_recon = exl3_q.tile_core_permute_i(out, num_tiles, num_tiles * 16).half()
        assert torch.equal(recon_fp16, expected_recon), (
            f"Native reconstruct(pack_trellis(idx)) != output_tiles for K={K}, cb={codebook}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("K", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
def test_quantize_tiles_extreme_outliers_packed_and_tail_biting_consistent(K: int, codebook: str):
    """Extreme single-step and cumulative-saturation outlier tiles must stay finite,
    preserve exact tail-biting closure (including wrap-around 255 -> 0), match
    independent pure-Torch unpack and native pack_trellis/reconstruct bit-for-bit,
    and preserve normal-tile exactness when mixed in the same batch."""
    gen = torch.Generator().manual_seed(4242 + K * 17 + {"3inst": 0, "mcg": 1, "mul1": 2}[codebook])
    # 8 tiles = 16x128 block so native pack_trellis + reconstruct runs directly.
    src = torch.randn((8, 256), generator=gen, dtype=torch.float32).cuda()
    src[1] *= 15.0  # severe outlier (~50)
    src[2].fill_(25.0)  # cumulative 256-step saturation (256 * 625 = 160k > 65504)
    src[3, ::8] = 300.0  # single-step FP16 saturation including ri=0 (constrained i=0)
    src[4, 0] = -500.0  # single-step negative saturation at ri=0
    src[4, 128] = 500.0  # single-step positive saturation at ri=128 (Pass-1 start)
    src[4, 255] = -500.0  # single-step negative saturation at ri=255 (Pass-2 end)
    src[5].fill_(500.0)  # extreme all-positive saturation
    src[6].fill_(-500.0)  # extreme all-negative saturation
    src[7, 42] = 1.0e6  # beyond FP16 max (65504) input magnitude

    q_args = {"K": K}
    if codebook == "mcg":
        q_args["mcg"] = True
    elif codebook == "mul1":
        q_args["mul1"] = True

    out, idx = exl3_q.quantize_tiles(src, q_args)
    torch.cuda.synchronize()
    assert out.shape == src.shape
    assert idx.shape == src.shape

    _assert_tail_biting_and_packed_consistency(out, idx, K, codebook)

    # Normal tile 0 in a mixed batch must match standalone quantization bit-for-bit.
    solo_out, solo_idx = exl3_q.quantize_tiles(src[0:1], q_args)
    torch.cuda.synchronize()
    assert torch.equal(out[0:1], solo_out)
    assert torch.equal(idx[0:1], solo_idx)

    # Shifted-FP64 fallback must actually optimize extreme tiles (at K=2, max cyclic
    # codebook mean is ~1.68-1.95; at K>=4 it exceeds 2.2-3.4; an unoptimized walk is ~0.0).
    assert out[2].mean().item() > 1.5, f"expected high positive mean on +25 tile, got {out[2].mean().item()}"
    assert out[5].mean().item() > 1.5, f"expected high positive mean on +500 tile, got {out[5].mean().item()}"
    assert out[6].mean().item() < -1.5, f"expected high negative mean on -500 tile, got {out[6].mean().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("K", [2, 4, 6, 8])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_quantize_tiles_nonfinite_inputs_fail_closed_cleanly(K: int, bad_val: float):
    """NaN and +/-Inf inputs must fail closed with RuntimeError without poisoning
    subsequent valid launches or leaving sticky CUDA/status-pool state."""
    from gptqmodel.exllamav3.ext import exllamav3_ext

    gen = torch.Generator().manual_seed(5150 + K)
    src = torch.randn((3, 256), generator=gen, dtype=torch.float32).cuda()
    bad_src = src.clone()
    bad_src[1, 17] = bad_val

    with pytest.raises(RuntimeError, match="non-finite"):
        exl3_q.quantize_tiles(bad_src, {"K": K, "mul1": True})

    # Direct async C++ op boundary must fail closed by poisoning every non-finite
    # tile with all-qNaN weights and zeroed indices (never leaking pre-filled
    # sentinels or stale finite values) and clearing stream status cleanly.
    bad_mixed = bad_src.clone()
    edges = 65536 >> K
    out = torch.full_like(bad_mixed, 123.0)
    idx = torch.full_like(bad_mixed, -123, dtype=torch.int16)
    costs = torch.empty((3, 2, edges), device="cuda", dtype=torch.float16)
    hist = torch.empty((3, 256, exl3_q._edge_row_bytes(K)), device="cuda", dtype=torch.uint8)
    exllamav3_ext.quantize_tiles(bad_mixed, out, idx, costs, hist, K, False, True)
    torch.cuda.synchronize()
    assert torch.isnan(out[1]).all(), f"Expected all-NaN fail-closed output on bad tile K={K}"
    assert (idx[1] == 0).all(), f"Expected zeroed indices on bad tile K={K}"
    assert torch.isfinite(out[[0, 2]]).all(), f"Expected finite output on finite tiles in bad batch K={K}"

    # Subsequent valid launch in the same process must succeed cleanly.
    ok_out, ok_idx = exl3_q.quantize_tiles(src, {"K": K, "mul1": True})
    torch.cuda.synchronize()
    _assert_tail_biting_and_packed_consistency(ok_out, ok_idx, K, "mul1")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("K", [2, 4, 8])
@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("compact", [True, False], ids=["uint8_history", "int16_history"])
def test_quantize_tiles_nonfinite_and_saturated_tiles_in_one_launch(K: int, codebook: str, compact: bool):
    """A launch that holds both a non-finite tile and a finite tile whose FP16
    costs saturate must still re-solve the saturated tile with the rescaled
    fallback, exactly as a launch without the non-finite tile would. Only the
    non-finite tile is poisoned, and the Python wrapper still raises."""
    from gptqmodel.exllamav3.ext import exllamav3_ext

    edges = 65536 >> K

    def launch(src: torch.Tensor):
        out = torch.full_like(src, 123.0)
        idx = torch.full_like(src, -123, dtype=torch.int16)
        costs = torch.empty((2, 2, edges), device="cuda", dtype=torch.float16)
        if compact:
            hist = torch.empty((2, 256, exl3_q._edge_row_bytes(K)), device="cuda", dtype=torch.uint8)
        else:
            hist = torch.empty((2, 256, edges), device="cuda", dtype=torch.int16)
        exllamav3_ext.quantize_tiles(src, out, idx, costs, hist, K, codebook == "mcg", codebook == "mul1")
        torch.cuda.synchronize()
        return out, idx

    gen = torch.Generator().manual_seed(1210 + K)
    clean = torch.randn((5, 256), generator=gen, dtype=torch.float32).cuda()
    clean[3, 17] = 3.0e4  # one step far past the FP16 cost range
    mixed = clean.clone()
    mixed[4, 9] = float("nan")

    ref_out, ref_idx = launch(clean)
    assert torch.isfinite(ref_out).all(), f"outlier-only launch must re-solve every tile K={K}"

    out, idx = launch(mixed)
    assert torch.isnan(out[4]).all(), f"non-finite tile must be all qNaN K={K}"
    assert (idx[4] == 0).all(), f"non-finite tile must have zeroed indices K={K}"
    assert torch.isfinite(out[:4]).all(), f"finite tiles must be re-solved next to a non-finite tile K={K}"
    assert torch.equal(out[:4], ref_out[:4])
    assert torch.equal(idx[:4], ref_idx[:4])
    _assert_tail_biting_and_packed_consistency(out[:4], idx[:4], K, codebook)

    q_args = {"K": K}
    if codebook == "mcg":
        q_args["mcg"] = True
    elif codebook == "mul1":
        q_args["mul1"] = True
    with pytest.raises(RuntimeError, match="non-finite"):
        exl3_q.quantize_tiles(mixed, q_args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_ldlq_nonfinite_weight_fails_closed():
    """Single-GPU ldlq must fail closed cleanly if non-finite weights reach quantization."""
    k, n = 128, 128
    W = torch.randn((k, n), device="cuda", dtype=torch.float32) * 0.5
    W[3, 7] = float("nan")
    L = torch.zeros((k, k), device="cuda", dtype=torch.float32)
    quant_args = {"K": 4, "mul1": True, "devices": [torch.device("cuda:0")], "buf_size_k": 128}
    with pytest.raises(RuntimeError, match="non-finite"):
        exl3_q.ldlq(W, L, quant_args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_quantize_tiles_concurrent_first_use_launch_cache():
    """Concurrent first-use across 8 threads in fresh processes (with PYTHON_GIL=0 set)
    must safely initialize QuantizeLaunchCache (including K=2 shmem > 48 KiB
    cudaFuncSetAttribute) and QuantizeStatusPool with bit-exact results."""
    worker_script = """
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import torch
from gptqmodel.exllamav3.ext import prewarm_exllamav3_extension
from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_q

# Load the compiled extension on the main thread while keeping QuantizeLaunchCache
# and QuantizeStatusPool completely cold until all threads hit the barrier.
assert prewarm_exllamav3_extension()
configs = [
    (2, "3inst"),
    (2, "mcg"),
    (2, "mul1"),
    (3, "mul1"),
    (4, "mul1"),
    (5, "mcg"),
    (6, "mul1"),
    (8, "3inst"),
]
inputs = []
for i, (K, cb) in enumerate(configs):
    gen = torch.Generator().manual_seed(8800 + i * 37 + K)
    inputs.append(torch.randn((4, 256), generator=gen, dtype=torch.float32).cuda())
torch.cuda.synchronize()

barrier = threading.Barrier(len(configs))
results = [None] * len(configs)

def worker(idx):
    torch.cuda.set_device(0)
    K, cb = configs[idx]
    q_args = {"K": K}
    if cb == "mcg":
        q_args["mcg"] = True
    elif cb == "mul1":
        q_args["mul1"] = True
    stream = torch.cuda.Stream(device=0)
    barrier.wait()
    with torch.cuda.stream(stream):
        first_out, first_idx = exl3_q.quantize_tiles(inputs[idx], q_args)
        for _ in range(3):
            out, qi = exl3_q.quantize_tiles(inputs[idx], q_args)
            stream.synchronize()
            assert torch.equal(out, first_out), f"iter out mismatch thread={idx} K={K} cb={cb}"
            assert torch.equal(qi, first_idx), f"iter idx mismatch thread={idx} K={K} cb={cb}"
        results[idx] = (first_out.cpu(), first_idx.cpu())

with ThreadPoolExecutor(max_workers=len(configs)) as pool:
    list(pool.map(worker, range(len(configs))))

# Compare against sequential single-threaded reference.
for idx, (K, cb) in enumerate(configs):
    q_args = {"K": K}
    if cb == "mcg":
        q_args["mcg"] = True
    elif cb == "mul1":
        q_args["mul1"] = True
    ref_out, ref_idx = exl3_q.quantize_tiles(inputs[idx], q_args)
    torch.cuda.synchronize()
    assert torch.equal(results[idx][0], ref_out.cpu()), f"ref out mismatch thread={idx} K={K} cb={cb}"
    assert torch.equal(results[idx][1], ref_idx.cpu()), f"ref idx mismatch thread={idx} K={K} cb={cb}"
"""
    env = os.environ.copy()
    env["PYTHON_GIL"] = "0"
    repo_root = Path(__file__).resolve().parents[2]
    for trial in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", worker_script],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"trial={trial} failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_quantize_tiles_shared_stream_concurrent_status_isolation():
    """Concurrent threads sharing the EXACT SAME CUDA stream (both default stream
    and an explicit shared torch.cuda.Stream) with PYTHON_GIL=0 must serialize
    [fast, rescaled] enqueue pairs so normal, extreme-outlier (rescaled fallback),
    and NaN/Inf fail-closed calls never steal or corrupt each other's status flag."""
    worker_script = """
import threading
from concurrent.futures import ThreadPoolExecutor
import torch
from gptqmodel.exllamav3.ext import exllamav3_ext, prewarm_exllamav3_extension
from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_q

assert prewarm_exllamav3_extension()

def make_q_args(K, cb):
    q = {"K": K}
    if cb == "mcg":
        q["mcg"] = True
    elif cb == "mul1":
        q["mul1"] = True
    return q

def check_packed_tail_biting(out_gpu, idx_gpu, K, cb):
    assert torch.isfinite(out_gpu).all(), f"non-finite outlier output K={K} cb={cb}"
    idx_u16 = idx_gpu.detach().cpu().to(torch.int64) & 0xFFFF
    overlap_mask = (1 << (16 - K)) - 1
    next_idx = torch.roll(idx_u16, shifts=-1, dims=1)
    assert torch.equal(idx_u16 & overlap_mask, next_idx >> K), f"broken closure K={K} cb={cb}"
    num_tiles = idx_gpu.shape[0]
    assert num_tiles % 8 == 0
    idx_blk = idx_gpu.reshape(1, num_tiles, 256).contiguous()
    packed = exl3_q.pack_trellis(idx_blk, {"K": K})
    unpacked = torch.empty_like(idx_blk)
    exllamav3_ext.unpack_trellis(unpacked, packed, K)
    recon = torch.empty((16, num_tiles * 16), device=idx_gpu.device, dtype=torch.float16)
    exllamav3_ext.reconstruct(recon, packed, K, cb == "mcg", cb == "mul1")
    torch.cuda.synchronize()
    assert torch.equal(unpacked, idx_blk), f"unpack mismatch K={K} cb={cb}"
    expected_recon = exl3_q.tile_core_permute_i(out_gpu, num_tiles, num_tiles * 16).half()
    assert torch.equal(recon, expected_recon), f"reconstruct mismatch K={K} cb={cb}"

# Build deterministic normal, extreme-outlier (|w|=500 -> rescaled path), and NaN/Inf batches
norm0_cfg = (4, "mul1")
norm1_cfg = (6, "mul1")
norm0 = torch.randn((4, 256), generator=torch.Generator().manual_seed(7101), dtype=torch.float32).cuda()
norm1 = torch.randn((4, 256), generator=torch.Generator().manual_seed(7102), dtype=torch.float32).cuda()

outlier_cfgs = [(2, "mul1"), (4, "mcg"), (8, "3inst")]
outliers = []
for idx_o, (K, cb) in enumerate(outlier_cfgs):
    t = torch.randn((8, 256), generator=torch.Generator().manual_seed(7200 + idx_o), dtype=torch.float32).cuda()
    t[1].fill_(25.0)
    t[2, 0] = 500.0
    t[2, 128] = -500.0
    t[3].fill_(500.0)
    t[4].fill_(-500.0)
    t[5, 7] = 1.0e6
    outliers.append(t)

nan_batch = norm0.clone()
nan_batch[1, 13] = float("nan")
nan_batch[2].fill_(500.0)

inf_batch = norm1.clone()
inf_batch[0, 4] = float("inf")
inf_batch[3, 99] = float("-inf")

direct_outlier = outliers[1][:4].clone()
direct_outlier_cfg = (4, "mul1")
direct_mixed = norm0[:3].clone()
direct_mixed[1, 19] = float("nan")
direct_mixed[2].fill_(500.0)

# Precompute sequential ground-truth references on an isolated setup stream so
# the shared default & explicit streams under test start completely cold.
setup_stream = torch.cuda.Stream(device=0)
with torch.cuda.stream(setup_stream):
    ref_norm0 = tuple(x.cpu() for x in exl3_q.quantize_tiles(norm0, make_q_args(*norm0_cfg)))
    ref_norm1 = tuple(x.cpu() for x in exl3_q.quantize_tiles(norm1, make_q_args(*norm1_cfg)))
    ref_outliers = [
        tuple(x.cpu() for x in exl3_q.quantize_tiles(t, make_q_args(K, cb)))
        for t, (K, cb) in zip(outliers, outlier_cfgs)
    ]
    ref_direct_outlier = tuple(x.cpu() for x in exl3_q.quantize_tiles(direct_outlier, make_q_args(*direct_outlier_cfg)))
    ref_direct_tile0 = tuple(x.cpu() for x in exl3_q.quantize_tiles(direct_mixed[0:1], make_q_args(*direct_outlier_cfg)))
    ref_direct_tile2 = tuple(x.cpu() for x in exl3_q.quantize_tiles(direct_mixed[2:3], make_q_args(*direct_outlier_cfg)))
setup_stream.synchronize()

for mode in ("default_stream", "explicit_shared_stream"):
    shared_stream = (
        torch.cuda.default_stream(0)
        if mode == "default_stream"
        else torch.cuda.Stream(device=0)
    )
    barrier = threading.Barrier(8)
    captured_outliers = [None] * len(outlier_cfgs)
    errors = []

    def worker(tid):
        try:
            torch.cuda.set_device(0)
            with torch.cuda.stream(shared_stream):
                for it in range(12):
                    # Align all 8 threads on every iteration to maximize simultaneous
                    # contention on the shared stream's [fast, rescaled] launch pair.
                    barrier.wait()
                    if tid == 0:
                        out, qi = exl3_q.quantize_tiles(norm0, make_q_args(*norm0_cfg))
                        shared_stream.synchronize()
                        assert torch.equal(out.cpu(), ref_norm0[0]), f"{mode} t0 out mismatch it={it}"
                        assert torch.equal(qi.cpu(), ref_norm0[1]), f"{mode} t0 idx mismatch it={it}"
                    elif tid == 1:
                        out, qi = exl3_q.quantize_tiles(norm1, make_q_args(*norm1_cfg))
                        shared_stream.synchronize()
                        assert torch.equal(out.cpu(), ref_norm1[0]), f"{mode} t1 out mismatch it={it}"
                        assert torch.equal(qi.cpu(), ref_norm1[1]), f"{mode} t1 idx mismatch it={it}"
                    elif tid in (2, 3, 4):
                        oidx = tid - 2
                        K, cb = outlier_cfgs[oidx]
                        out, qi = exl3_q.quantize_tiles(outliers[oidx], make_q_args(K, cb))
                        shared_stream.synchronize()
                        assert torch.isfinite(out).all(), f"{mode} t{tid} non-finite outlier it={it}"
                        assert torch.equal(out.cpu(), ref_outliers[oidx][0]), f"{mode} t{tid} out mismatch it={it}"
                        assert torch.equal(qi.cpu(), ref_outliers[oidx][1]), f"{mode} t{tid} idx mismatch it={it}"
                        if it == 11:
                            captured_outliers[oidx] = (out.clone(), qi.clone())
                    elif tid == 5:
                        raised = False
                        try:
                            exl3_q.quantize_tiles(nan_batch, make_q_args(*norm0_cfg))
                        except RuntimeError as exc:
                            assert "non-finite" in str(exc), f"{mode} unexpected error: {exc}"
                            raised = True
                        assert raised, f"{mode} t5 NaN batch did not fail closed it={it}"
                    elif tid == 6:
                        raised = False
                        try:
                            exl3_q.quantize_tiles(inf_batch, make_q_args(*norm1_cfg))
                        except RuntimeError as exc:
                            assert "non-finite" in str(exc), f"{mode} unexpected error: {exc}"
                            raised = True
                        assert raised, f"{mode} t6 Inf batch did not fail closed it={it}"
                    else:
                        # Direct C++ op boundary with pre-filled non-NaN sentinels,
                        # issuing outlier + mixed-NaN launches back-to-back async.
                        K, cb = direct_outlier_cfg
                        edges = 65536 >> K
                        row_bytes = exl3_q._edge_row_bytes(K)
                        out_o = torch.full_like(direct_outlier, 123.0)
                        qi_o = torch.full_like(direct_outlier, -123, dtype=torch.int16)
                        costs = torch.empty((4, 2, edges), device="cuda", dtype=torch.float16)
                        hist = torch.empty((4, 256, row_bytes), device="cuda", dtype=torch.uint8)
                        exllamav3_ext.quantize_tiles(direct_outlier, out_o, qi_o, costs, hist, K, False, True)

                        out_m = torch.full_like(direct_mixed, 123.0)
                        qi_m = torch.full_like(direct_mixed, -123, dtype=torch.int16)
                        exllamav3_ext.quantize_tiles(direct_mixed, out_m, qi_m, costs, hist, K, False, True)
                        shared_stream.synchronize()

                        assert torch.isfinite(out_o).all(), f"{mode} t7 direct outlier non-finite it={it}"
                        assert torch.equal(out_o.cpu(), ref_direct_outlier[0]), f"{mode} t7 direct out mismatch it={it}"
                        assert torch.equal(qi_o.cpu(), ref_direct_outlier[1]), f"{mode} t7 direct idx mismatch it={it}"
                        assert torch.equal(out_m[0:1].cpu(), ref_direct_tile0[0]), f"{mode} t7 mixed tile0 out mismatch"
                        assert torch.equal(qi_m[0:1].cpu(), ref_direct_tile0[1]), f"{mode} t7 mixed tile0 idx mismatch"
                        assert torch.isnan(out_m[1]).all(), f"{mode} t7 mixed NaN tile not poisoned"
                        assert (qi_m[1] == 0).all(), f"{mode} t7 mixed NaN indices not zeroed"
                        assert torch.equal(out_m[2:3].cpu(), ref_direct_tile2[0]), f"{mode} t7 mixed sat tile out mismatch"
                        assert torch.equal(qi_m[2:3].cpu(), ref_direct_tile2[1]), f"{mode} t7 mixed sat tile idx mismatch"
        except BaseException as exc:
            errors.append((mode, tid, repr(exc)))
            barrier.abort()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    assert not errors, f"shared-stream errors ({mode}): {errors}"

    for oidx, (K, cb) in enumerate(outlier_cfgs):
        assert captured_outliers[oidx] is not None
        check_packed_tail_biting(captured_outliers[oidx][0], captured_outliers[oidx][1], K, cb)
"""
    env = os.environ.copy()
    env["PYTHON_GIL"] = "0"
    repo_root = Path(__file__).resolve().parents[2]
    for trial in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", worker_script],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, f"trial={trial} failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_vectorized_block_ldl_matches_reference_loop():
    """Batched block_ldl must match the reference per-block-column loop within FP32 tol."""
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device="cuda").manual_seed(777)
    n, b = 512, 16
    A = torch.randn((n, n), device="cuda", generator=gen, dtype=torch.float32)
    H = (A @ A.T) / n + 0.05 * torch.eye(n, device="cuda", dtype=torch.float32)
    H = (H + H.T) * 0.5

    # Reference implementation (original Python loop)
    L_ref = torch.linalg.cholesky(H.clone())
    m = n // b
    DL = torch.diagonal(L_ref.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
    DL = torch.linalg.inv(DL)
    L_ref = L_ref.view(n, m, b)
    for i in range(m):
        L_ref[:, i, :] = L_ref[:, i, :] @ DL[i, :, :]
    L_ref = L_ref.reshape(n, n).contiguous()
    L_blk = L_ref.view(m, b, m, b).permute(0, 2, 1, 3)
    dr = torch.arange(m, device="cuda")
    L_blk[dr, dr] = torch.stack([torch.eye(b, device="cuda", dtype=torch.float32)] * m)

    L_opt, H_cpu = exl3_q.block_ldl(H.clone(), b, verbose=False)
    torch.cuda.synchronize()

    rel_err = (L_opt - L_ref).norm().item() / L_ref.norm().item()
    max_abs = (L_opt - L_ref).abs().max().item()
    assert rel_err < 1e-6, f"block_ldl rel_err={rel_err}"
    assert max_abs < 1e-6, f"block_ldl max_abs={max_abs}"
    assert H_cpu.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_optimized_ldlq_matches_reference_prod_cache():
    """Single-GPU zero-copy ldlq + sliced prod_cache[:i] must match full prod_cache."""
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device="cuda").manual_seed(2026)
    k, n = 512, 256
    W = torch.randn((k, n), device="cuda", generator=gen, dtype=torch.float32) * 0.5
    A = torch.randn((k, k), device="cuda", generator=gen, dtype=torch.float32)
    H = (A @ A.T) / k + 0.05 * torch.eye(k, device="cuda", dtype=torch.float32)
    H = (H + H.T) * 0.5
    L, _ = exl3_q.block_ldl(H, 16, verbose=False)
    L.diagonal().zero_()

    quant_args = {"K": 4, "mul1": True, "devices": [torch.device("cuda:0")], "buf_size_k": 128}
    wq_opt, enc_opt = exl3_q.ldlq(W.clone(), L.clone(), quant_args)

    # Independent reference LDLQ using full prod_cache and unshared buffers
    prod = torch.zeros((k, n), dtype=torch.float32, device="cuda")
    wq_ref = torch.empty((k, n), dtype=torch.float32, device="cuda")
    enc_ref = torch.empty((k // 16, n // 16, 256), dtype=torch.int16, device="cuda")
    for j in range(k, 0, -128):
        i = j - 128
        bw = W[i:j]
        bwq = wq_ref[i:j]
        benc = enc_ref[i // 16 : j // 16]
        bp = prod[i:j]
        bL = L[i:j]
        for bj in range(128, 0, -16):
            bi = bj - 16
            bb_err = bw[bj:] - bwq[bj:]
            bb_L = bL[bj:, i + bi : i + bj]
            comp = bp[bi:bj]
            comp.addmm_(bb_L.T, bb_err, alpha=1.0, beta=1.0)
            rows = bw[bi:bj] + comp
            tiles = exl3_q.tile_core_permute(rows, n // 16)
            qw, qi = exl3_q.quantize_tiles(tiles, quant_args)
            bwq[bi:bj] = exl3_q.tile_core_permute_i(qw, n // 16, n)
            benc[bi // 16 : bj // 16] = qi.unsqueeze(0)
        prod.addmm_(bL.T, bw - bwq, alpha=1.0, beta=1.0)

    torch.cuda.synchronize()
    assert torch.equal(wq_opt, wq_ref)
    assert torch.equal(enc_opt, enc_ref)


@pytest.mark.parametrize("tiles_n", [1, 8, 24])
def test_ldlq_inplace_tile_permutation_matches_tile_core_permute(tiles_n: int):
    """The single-GPU LDLQ path permutes rows straight into a reusable tile buffer;
    it must equal tile_core_permute and its inverse exactly."""
    gen = torch.Generator().manual_seed(4410 + tiles_n)
    rows = torch.randn((16, tiles_n * 16), generator=gen, dtype=torch.float32)

    tiles_buf = torch.empty((tiles_n, 256), dtype=torch.float32)
    tiles_buf.view(tiles_n, 8, 4, 2, 2, 2).copy_(rows.view(2, 4, 2, tiles_n, 2, 8).permute(3, 5, 1, 4, 0, 2))
    assert torch.equal(tiles_buf, exl3_q.tile_core_permute(rows, tiles_n))

    restored = torch.empty_like(rows)
    restored.view(2, 4, 2, tiles_n, 2, 8).copy_(tiles_buf.view(tiles_n, 8, 4, 2, 2, 2).permute(4, 2, 5, 0, 3, 1))
    assert torch.equal(restored, exl3_q.tile_core_permute_i(tiles_buf, tiles_n, tiles_n * 16))
    assert torch.equal(restored, rows)


def test_compact_edge_scratch_is_keyed_apart_from_half_rate_scratch():
    """The integer-rate kernel takes compact uint8 histories; the half-rate kernel
    still requires int16 histories, so the two must never share a cached buffer."""
    stream = object()
    exl3_q.clear_tile_workspace()
    try:
        _, compact = exl3_q._stream_temp_buffers("cpu", 4, stream, 2, compact_edges=True)
        _, legacy = exl3_q._stream_temp_buffers("cpu", 4, stream, 2)
    finally:
        exl3_q.clear_tile_workspace()
    assert compact.dtype == torch.uint8
    assert tuple(compact.shape) == (2, 256, exl3_q._edge_row_bytes(4))
    assert legacy.dtype == torch.int16
    assert tuple(legacy.shape) == (2, 256, 65536 >> 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("alloc_conf", ["expandable_segments:False", "expandable_segments:True"])
def test_stream_status_cache_zero_free_vram_uses_pytorch_allocator(alloc_conf: str):
    """When CUDA driver free VRAM is exhausted (cuda_free == 0) while PyTorch's caching
    allocator holds cached-free blocks, StreamStatusCache::get_entry on a brand-new
    CUDA stream must succeed via PyTorch's allocator instead of failing raw cudaMalloc."""
    if getattr(torch.cuda.get_device_properties(0), "is_integrated", False):
        pytest.skip("integrated GPU shares host RAM: draining free device memory to 0 would drain the host")
    worker_script = """
import torch
from gptqmodel.exllamav3.ext import exllamav3_ext, prewarm_exllamav3_extension
from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_q

assert prewarm_exllamav3_extension()
torch.cuda.set_device(0)

K = 4
edges = 65536 >> K
row_bytes = exl3_q._edge_row_bytes(K)
src = torch.randn((4, 256), generator=torch.Generator().manual_seed(30501), dtype=torch.float32).cuda()
ref_out, ref_idx = exl3_q.quantize_tiles(src, {"K": K, "mul1": True})
torch.cuda.synchronize()

# Preallocate Sub-test 1 tensors on stream S2 (with a cached small-pool block on S2)
s2 = torch.cuda.Stream(device=0)
with torch.cuda.stream(s2):
    out2 = torch.empty_like(src)
    idx2 = torch.empty_like(src, dtype=torch.int16)
    costs2 = torch.empty((4, 2, edges), device="cuda:0", dtype=torch.float16)
    hist2 = torch.empty((4, 256, row_bytes), device="cuda:0", dtype=torch.uint8)
    s2_cached = torch.empty((1024 * 1024,), device="cuda:0", dtype=torch.uint8)

# Preallocate Sub-test 2 tensors on DEFAULT stream so brand-new stream S3 starts with
# a completely empty PyTorch per-stream allocator pool!
out3 = torch.empty_like(src)
idx3 = torch.empty_like(src, dtype=torch.int16)
costs3 = torch.empty((4, 2, edges), device="cuda:0", dtype=torch.float16)
hist3 = torch.empty((4, 256, row_bytes), device="cuda:0", dtype=torch.uint8)
torch.cuda.synchronize()

# Sub-test 1: Same-stream cached small-pool reuse (proves flag_tensor is tracked by
# PyTorch's caching allocator with 0 new reserved driver memory).
del s2_cached
s2_alloc_before = torch.cuda.memory_allocated(0)
s2_res_before = torch.cuda.memory_reserved(0)
with torch.cuda.stream(s2):
    exllamav3_ext.quantize_tiles(src, out2, idx2, costs2, hist2, K, False, True)
s2.synchronize()
s2_alloc_after = torch.cuda.memory_allocated(0)
s2_res_after = torch.cuda.memory_reserved(0)
s2_flag_alloc_delta = s2_alloc_after - s2_alloc_before
assert s2_flag_alloc_delta > 0, (
    f"Expected StreamStatusCache::Entry::flag_tensor in PyTorch memory_allocated "
    f"(before={s2_alloc_before}, after={s2_alloc_after})"
)
assert s2_res_after == s2_res_before, (
    f"Expected zero driver reservation growth when stream pool has cached block "
    f"(before={s2_res_before}, after={s2_res_after})"
)
assert torch.equal(out2, ref_out)
assert torch.equal(idx2, ref_idx)

# Sub-test 2: Drain CUDA driver free VRAM to 0 while holding a 64 MiB cached-free
# block in PyTorch's caching allocator on the default stream, then instantiate a
# brand-new stream S3 (empty per-stream allocator pool) and run quantize_tiles on S3.
# Raw cudaMalloc would OOM; PyTorch's caching allocator reclaims cached VRAM and succeeds.
reclaimable = torch.empty((64 * 1024 * 1024,), device="cuda:0", dtype=torch.uint8)
pinned = []
for chunk_mb in (2048, 512, 128, 32, 8, 2, 1):
    chunk_bytes = chunk_mb * 1024 * 1024
    while True:
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b < chunk_bytes:
            break
        try:
            pinned.append(torch.empty((chunk_bytes,), device="cuda:0", dtype=torch.uint8))
        except torch.OutOfMemoryError:
            break
for chunk_kb in (512, 256, 64, 16, 4):
    chunk_bytes = chunk_kb * 1024
    while True:
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b == 0:
            break
        try:
            pinned.append(torch.empty((chunk_bytes,), device="cuda:0", dtype=torch.uint8))
        except torch.OutOfMemoryError:
            break

# Release the 64 MiB block back into PyTorch's caching allocator ONLY (do not empty_cache)
del reclaimable
free_before_s3, total_b = torch.cuda.mem_get_info(0)
cached_free_b = torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0)
assert cached_free_b >= 64 * 1024 * 1024, f"expected >= 64 MiB cached in PyTorch, got {cached_free_b}"
if free_before_s3 != 0:
    print(
        f"ZERO_VRAM_SKIP free_before_s3={free_before_s3} total={total_b} "
        f"cached_free_mib={cached_free_b / (1024**2):.1f}"
    )
    raise SystemExit(77)

assert free_before_s3 == 0, f"expected free_before_s3 == 0, got {free_before_s3}"
s3_alloc_before = torch.cuda.memory_allocated(0)
s3_res_before = torch.cuda.memory_reserved(0)
# Cap PyTorch's caching allocator at its current reservation so drivers with
# host-memory oversubscription (e.g., WSL2/WDDM) cannot mask allocator reclaim
# by spilling a fresh 2 MiB segment past dedicated VRAM.
if 0 < s3_res_before < total_b:
    torch.cuda.set_per_process_memory_fraction(s3_res_before / total_b, 0)
s3 = torch.cuda.Stream(device=0)
with torch.cuda.stream(s3):
    exllamav3_ext.quantize_tiles(src, out3, idx3, costs3, hist3, K, False, True)
s3.synchronize()
s3_alloc_after = torch.cuda.memory_allocated(0)
s3_res_after = torch.cuda.memory_reserved(0)
s3_alloc_delta = s3_alloc_after - s3_alloc_before
s3_reserved_delta = s3_res_after - s3_res_before
assert s3_alloc_delta > 0, (
    f"Expected s3 StreamStatusCache::Entry::flag_tensor in PyTorch memory_allocated "
    f"(before={s3_alloc_before}, after={s3_alloc_after})"
)
assert s3_reserved_delta <= 0, (
    f"Expected s3 at cuda_free == 0 to reuse/reclaim cached PyTorch blocks without growing "
    f"driver reservation (before={s3_res_before}, after={s3_res_after})"
)
assert torch.equal(out3, ref_out)
assert torch.equal(idx3, ref_idx)
print(
    f"ZERO_VRAM_OK free_before_s3={free_before_s3} total={total_b} "
    f"cached_free_mib={cached_free_b / (1024**2):.1f} "
    f"s2_flag_alloc_delta={s2_flag_alloc_delta} "
    f"s3_alloc_delta={s3_alloc_delta} "
    f"s3_reserved_delta={s3_reserved_delta}"
)
"""
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    env["PYTORCH_ALLOC_CONF"] = alloc_conf
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-c", worker_script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode == 77 and "ZERO_VRAM_SKIP" in proc.stdout:
        skip_line = next(
            (line for line in proc.stdout.splitlines() if "ZERO_VRAM_SKIP" in line),
            "unable to exhaust CUDA driver free VRAM to exact 0 bytes",
        )
        pytest.skip(f"[{alloc_conf}] {skip_line}")
    assert proc.returncode == 0, f"zero-free-VRAM test ({alloc_conf}) failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ZERO_VRAM_OK" in proc.stdout, f"missing ZERO_VRAM_OK ({alloc_conf}):\n{proc.stdout}\n{proc.stderr}"
    assert "free_before_s3=0 " in proc.stdout, (
        f"expected free_before_s3=0 ({alloc_conf}):\n{proc.stdout}\n{proc.stderr}"
    )
    for line in proc.stdout.splitlines():
        if "ZERO_VRAM_OK" in line:
            print(f"[{alloc_conf}] {line}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_block_ldl_cpu_oom_fallback_avoids_free_mem(monkeypatch):
    """block_ldl CPU OOM fallback must match GPU block_ldl without calling gc.collect or empty_cache."""
    import gc

    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device="cuda").manual_seed(778)
    n, b = 512, 16
    A = torch.randn((n, n), device="cuda", generator=gen, dtype=torch.float32)
    H = (A @ A.T) / n + 0.05 * torch.eye(n, device="cuda", dtype=torch.float32)
    H = (H + H.T) * 0.5

    L_gpu, H_gpu_cpu = exl3_q.block_ldl(H.clone(), b, verbose=False)
    torch.cuda.synchronize()

    real_dispatch = exl3_q.linalg_dispatch
    state = {"failed": False}
    gc_calls = []
    empty_cache_calls = []

    def fail_cuda_cholesky(name, *args, **kwargs):
        if (
            name == "cholesky"
            and args
            and args[0].is_cuda
            and not state["failed"]
        ):
            state["failed"] = True
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return real_dispatch(name, *args, **kwargs)

    monkeypatch.setattr(exl3_q, "linalg_dispatch", fail_cuda_cholesky)
    monkeypatch.setattr(gc, "collect", lambda *args, **kwargs: gc_calls.append(1) or 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))

    L_fb, H_fb_cpu = exl3_q.block_ldl(H.clone(), b, verbose=False)
    torch.cuda.synchronize()

    assert state["failed"] is True
    assert not gc_calls, "block_ldl OOM fallback must not call gc.collect()"
    assert not empty_cache_calls, "block_ldl OOM fallback must not call torch.cuda.empty_cache()"
    assert H_fb_cpu.device.type == "cpu"
    assert torch.equal(H_fb_cpu, H_gpu_cpu)
    rel_err = (L_fb - L_gpu).norm().item() / L_gpu.norm().item()
    max_abs = (L_fb - L_gpu).abs().max().item()
    assert rel_err < 1e-6, f"fallback block_ldl rel_err={rel_err}"
    assert max_abs < 1e-6, f"fallback block_ldl max_abs={max_abs}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("fail_op", ["cholesky_ex", "inv_ex"])
def test_block_ldl_cold_linalg_init_oom_fallback(monkeypatch, fail_op: str):
    """Injecting OOM inside cold _ensure_cuda_linalg_initialized must fall back to CPU
    cleanly and leave _cuda_linalg_initialized False until a subsequent init succeeds."""
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device="cuda").manual_seed(779)
    n, b = 512, 16
    A = torch.randn((n, n), device="cuda", generator=gen, dtype=torch.float32)
    H = (A @ A.T) / n + 0.05 * torch.eye(n, device="cuda", dtype=torch.float32)
    H = (H + H.T) * 0.5

    L_gpu, H_gpu_cpu = exl3_q.block_ldl(H.clone(), b, verbose=False)
    torch.cuda.synchronize()

    # Simulate a cold process where _ensure_cuda_linalg_initialized OOMs on fail_op
    monkeypatch.setattr(exl3_q, "_cuda_linalg_initialized", False)
    real_fail_op = getattr(torch.linalg, fail_op)
    real_cholesky = torch.linalg.cholesky
    real_inv = torch.linalg.inv
    should_oom = [True]
    probe_oom_calls = []
    cuda_linalg_calls = []

    def fail_probe_once(tensor, *args, **kwargs):
        if should_oom[0] and tensor.is_cuda:
            probe_oom_calls.append(fail_op)
            raise torch.cuda.OutOfMemoryError(f"CUDA out of memory (simulated in {fail_op})")
        return real_fail_op(tensor, *args, **kwargs)

    def guarded_cholesky(tensor, *args, **kwargs):
        if should_oom[0] and tensor.is_cuda:
            cuda_linalg_calls.append("cholesky")
        return real_cholesky(tensor, *args, **kwargs)

    def guarded_inv(tensor, *args, **kwargs):
        if should_oom[0] and tensor.is_cuda:
            cuda_linalg_calls.append("inv")
        return real_inv(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, fail_op, fail_probe_once)
    monkeypatch.setattr(torch.linalg, "cholesky", guarded_cholesky)
    monkeypatch.setattr(torch.linalg, "inv", guarded_inv)

    L_fb, H_fb_cpu = exl3_q.block_ldl(H.clone(), b, verbose=False)
    torch.cuda.synchronize()

    assert probe_oom_calls == [fail_op], f"expected OOM inside cold {fail_op} probe, got {probe_oom_calls}"
    assert not cuda_linalg_calls, f"CPU fallback must not invoke CUDA linalg after probe OOM: {cuda_linalg_calls}"
    assert exl3_q._cuda_linalg_initialized is False, f"_cuda_linalg_initialized must remain False when {fail_op} OOMs"
    assert H_fb_cpu.device.type == "cpu"
    assert torch.equal(H_fb_cpu, H_gpu_cpu)
    rel_err = (L_fb - L_gpu).norm().item() / L_gpu.norm().item()
    max_abs = (L_fb - L_gpu).abs().max().item()
    assert rel_err < 1e-6, f"cold probe-OOM fallback block_ldl rel_err={rel_err}"
    assert max_abs < 1e-6, f"cold probe-OOM fallback block_ldl max_abs={max_abs}"

    # Once VRAM pressure clears, the next call retries init and marks it initialized
    should_oom[0] = False
    L_recovered, H_rec_cpu = exl3_q.block_ldl(H.clone(), b, verbose=False)
    torch.cuda.synchronize()
    assert exl3_q._cuda_linalg_initialized is True
    assert torch.equal(H_rec_cpu, H_gpu_cpu)
    assert torch.equal(L_recovered, L_gpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_hadamard_dt_cache_normalizes_generic_cuda_device():
    """Generic torch.device('cuda') must normalize to current_device() so 'cuda'
    and 'cuda:<cur>' share one cache entry without duplicate allocations."""
    from gptqmodel.exllamav3.util import hadamard as exl3_had

    cur = torch.cuda.current_device()
    scale = 0.25
    h_str = exl3_had.get_hadamard_dt(16, "cuda", torch.float32, scale)
    h_dev = exl3_had.get_hadamard_dt(16, torch.device("cuda"), torch.float32, scale)
    h_idx_str = exl3_had.get_hadamard_dt(16, f"cuda:{cur}", torch.float32, scale)
    h_idx_dev = exl3_had.get_hadamard_dt(16, torch.device("cuda", cur), torch.float32, scale)

    assert h_str is h_dev is h_idx_str is h_idx_dev
    assert h_str.device == torch.device("cuda", cur)
    assert (16, torch.device("cuda"), torch.float32, float(scale)) not in exl3_had._hadamard_dt_cache
    assert (16, torch.device("cuda", cur), torch.float32, float(scale)) in exl3_had._hadamard_dt_cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
def test_finalize_capture_H_single_use_concurrent_and_shared_serialization():
    """Verify 4-thread concurrent prepare/finalize_capture_H(single_use=True) on cold
    Hadamard cache matches sequential bit-for-bit, while shared H_data (single_use=False)
    remains safely serialized under finalize_capture_H_mutex."""
    worker_script = """
import threading
from concurrent.futures import ThreadPoolExecutor
import torch
from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_q

torch.backends.cuda.matmul.allow_tf32 = False
n = 512
num_threads = 4

def make_H(seed):
    gen = torch.Generator(device="cuda:0").manual_seed(seed)
    A = torch.randn((n, 128), device="cuda:0", generator=gen, dtype=torch.float32)
    H = (A @ A.T) / 128.0
    H.diagonal().add_(0.025 * H.diagonal().mean())
    return ((H + H.T) * 0.5 * 32.0).contiguous()

raw_H = [make_H(9000 + i * 29) for i in range(num_threads)]
su_scales = []
for i in range(num_threads):
    g = torch.Generator(device="cuda:0").manual_seed(9500 + i)
    signs = (torch.randn((n, 1), device="cuda:0", generator=g).sign() + 1e-5).sign()
    mags = 0.5 + torch.rand((n, 1), device="cuda:0", generator=g)
    su_scales.append((signs * mags).to(torch.float32))
init_event = torch.cuda.Event()
init_event.record(torch.cuda.current_stream(0))
torch.cuda.current_stream(0).synchronize()

# 1. Cold-cache 4-thread concurrent single_use=True (do NOT prewarm hadamard cache)
streams = [torch.cuda.Stream(device=0) for _ in range(num_threads)]
barrier = threading.Barrier(num_threads)
par_results = [None] * num_threads
errors = []

def worker_single_use(tid):
    try:
        torch.cuda.set_device(0)
        q_args = {"sigma_reg": 0.025}
        gen = torch.Generator(device="cuda:0").manual_seed(9900 + tid)
        s = streams[tid]
        s.wait_event(init_event)
        with torch.cuda.stream(s):
            # Clone per-worker inputs on the consuming stream to preserve stream ordering.
            h_data = {"H": raw_H[tid].clone(), "count": 32, "finalized": False, "single_use": True}
            su_scale_local = su_scales[tid].clone()
        barrier.wait()
        with torch.cuda.stream(s):
            exl3_q.prepare_capture_H(h_data, q_args, verbose=False, generator=gen)
            qf, H_cpu, L, su, diag = exl3_q.finalize_capture_H(
                h_data, q_args, verbose=False, generator=gen, su_scale=su_scale_local
            )
            L_cpu = L.cpu()
            su_cpu = su.cpu()
            diag_cpu = diag.cpu()
        s.synchronize()
        par_results[tid] = (qf, H_cpu.clone(), L_cpu, su_cpu, diag_cpu)
    except BaseException as exc:
        errors.append(("single_use", tid, repr(exc)))
        barrier.abort()

with ThreadPoolExecutor(max_workers=num_threads) as pool:
    list(pool.map(worker_single_use, range(num_threads)))
assert not errors, f"concurrent single_use errors: {errors}"

# Compare bit-identically against sequential single-threaded reference
for tid in range(num_threads):
    h_data = {"H": raw_H[tid].clone(), "count": 32, "finalized": False, "single_use": True}
    q_args = {"sigma_reg": 0.025}
    gen = torch.Generator(device="cuda:0").manual_seed(9900 + tid)
    exl3_q.prepare_capture_H(h_data, q_args, verbose=False, generator=gen)
    rqf, rH, rL, rsu, rdiag = exl3_q.finalize_capture_H(
        h_data, q_args, verbose=False, generator=gen, su_scale=su_scales[tid]
    )
    torch.cuda.current_stream(0).synchronize()
    qf, H_cpu, L_cpu, su_cpu, diag_cpu = par_results[tid]
    assert qf == rqf
    assert torch.equal(H_cpu, rH), f"single_use H mismatch tid={tid}"
    assert torch.equal(L_cpu, rL.cpu()), f"single_use L mismatch tid={tid}"
    assert torch.equal(su_cpu, rsu.cpu()), f"single_use su mismatch tid={tid}"
    assert torch.equal(diag_cpu, rdiag.cpu()), f"single_use diag mismatch tid={tid}"

# 2. Shared H_data (single_use=False) across 4 concurrent threads stays serialized & consistent
shared_H = {"H": raw_H[0].clone(), "count": 32, "finalized": False}
shared_init_event = torch.cuda.Event()
shared_init_event.record(torch.cuda.current_stream(0))
torch.cuda.current_stream(0).synchronize()
shared_barrier = threading.Barrier(num_threads)
shared_results = [None] * num_threads

def worker_shared(tid):
    try:
        torch.cuda.set_device(0)
        q_args = {"sigma_reg": 0.025}
        gen = torch.Generator(device="cuda:0").manual_seed(9950)
        s = streams[tid]
        s.wait_event(shared_init_event)
        with torch.cuda.stream(s):
            su_scale_local = su_scales[0].clone()
        shared_barrier.wait()
        with torch.cuda.stream(s):
            exl3_q.prepare_capture_H(shared_H, q_args, verbose=False, generator=gen)
            qf, H_cpu, L, su, diag = exl3_q.finalize_capture_H(
                shared_H, q_args, verbose=False, generator=gen, su_scale=su_scale_local
            )
            L_cpu = L.cpu()
            su_cpu = su.cpu()
            diag_cpu = diag.cpu()
        s.synchronize()
        shared_results[tid] = (qf, H_cpu.clone(), L_cpu, su_cpu, diag_cpu)
    except BaseException as exc:
        errors.append(("shared", tid, repr(exc)))
        shared_barrier.abort()

with ThreadPoolExecutor(max_workers=num_threads) as pool:
    list(pool.map(worker_shared, range(num_threads)))
assert not errors, f"concurrent shared errors: {errors}"
for tid in range(1, num_threads):
    assert shared_results[tid][0] == shared_results[0][0]
    for a, b in zip(shared_results[tid][1:], shared_results[0][1:]):
        assert torch.equal(a, b), f"shared H_data mismatch between tid=0 and tid={tid}"
"""
    env = os.environ.copy()
    env["PYTHON_GIL"] = "0"
    repo_root = Path(__file__).resolve().parents[2]
    for trial in range(2):
        proc = subprocess.run(
            [sys.executable, "-c", worker_script],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"trial={trial} failed:\n{proc.stdout}\n{proc.stderr}"
