<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# PyTorch GIL=0 (free-threaded) compatibility ledger

GPT-QModel runs multi-GPU quantization and inference with `PYTHON_GIL=0` on
free-threaded CPython so worker threads really run in parallel. **Use 3.14t.**
The package requires `torch>=2.15.0` since #3837, and torch 2.15 publishes
`cp314t`/`cp315t` wheels but no `cp313t` wheel on PyPI or on any PyTorch index
(cpu, cu126, cu128, cu130, cu132). A 3.13t environment therefore cannot
install the current release — an unpinned `pip install gptqmodel` silently
backtracks to an old version instead.

A `3.14t` wheel only proves the extension *can* run without the GIL. It does
not prove that an entry point is safe to call from several threads. This file
records every PyTorch API we have encountered, what we measured, and how to
work around the ones that are unsafe.

Treat anything not listed here as **UNVERIFIED**. Add a probe before relying on
it from a thread.

## Regenerating the tables

```bash
PYTHON_GIL=0 python scripts/gil0_api_probe.py --all --json /tmp/gil0.json
python scripts/gil0_api_probe.py --only torch.cuda.mem_get_info   # one API
```

Each probe runs 8 threads x 4 iterations in its own subprocess with a 90 s
timeout, so a hang is recorded instead of wedging the run. Do not hand-edit the
result column: add a probe to `scripts/gil0_api_probe.py`, then update the row.
Manual findings that a probe cannot express go in
[Manual findings](#manual-findings).

## Rules for GPT-QModel code

1. **Never call `torch.cuda.comm.*` from worker threads.** `broadcast_coalesced`
   has hung and returned torn copies; `reduce_add` has hung inside NCCL and
   segfaulted. Use
   `gptqmodel.utils.p2p.peer_copy_batch`, which calls
   `cudaMemcpyPeerAsync`/`hipMemcpyPeerAsync` through `ctypes` and releases the
   GIL for the enqueue when the allocator permits raw copies. Native
   allocators on CUDA and ROCm instead return `False` so movers use PyTorch's
   direct `Tensor.copy_`/`Tensor.to` path and its allocator-managed mappings.
2. **`torch.cuda.set_device` is thread-local.** Set it at the top of every
   worker. Never inherit the device of the thread that spawned it.
3. **Join with events and per-thread streams.** `torch.cuda.synchronize()`
   waits for the whole device and serializes unrelated workers; wait on the
   destination stream instead.
4. **Drain sticky runtime errors.** After a failed runtime call, call
   `cudaGetLastError`/`hipGetLastError`
   (`gptqmodel.utils.p2p._clear_last_error_for_backend`). HIP otherwise leaves
   error 704 behind and the *next* unrelated PyTorch call raises it.
5. **Every fast path needs a correct fallback.** Test the fallback, not just
   the fast path.
6. **A single passing run proves nothing.** Hangs and torn copies are
   intermittent. Repeat a concurrency test several times, under a timeout.

## Environment the table was produced on

| Item | Value |
|---|---|
| Python | 3.14.10 free-threading build, `PYTHON_GIL=0`, `sys._is_gil_enabled() is False` |
| Torch | 2.16.0.dev20261025+rocm10.1 (ROCm 7.16) for the ROCm rows; 2.16.0.dev+cu130 for the NVIDIA GIL=0 broadcast check |
| GPUs | 4x AMD Radeon AI PRO R9700, 12/12 ordered pairs P2P enabled; 2x RTX 4090 |
| Kernel | Linux 7.2.13, glibc 2.43 |
| Probed on | 2026-11-02 |

The CUDA host used for the rest of the P2P work (2x RTX 4090, torch
2.15.0+cu132) runs a GIL build, so its probes cannot detect GIL=0 races. The
`broadcast_coalesced` corruption above was reproduced separately on the
free-threaded NVIDIA wheel (torch `2.16.0.dev+cu130`, Python 3.14.10t). Re-run
`scripts/gil0_api_probe.py` on any new free-threaded wheel before trusting the
results below for that build.

## Status legend

| Result | Meaning |
|---|---|
| SAFE (concurrent) | 8 threads x 4 iterations completed with correct results |
| SAFE (serialized) | correct because concurrent callers wait on, or share, a process-wide lock or reference-counted guard |
| SAFE (single-thread only) | correct as a one-off / main-thread call; do not parallelize |
| UNSAFE (hangs) | a concurrent call never returned and had to be killed |
| UNSAFE (crash) | the process died (SIGSEGV) |
| UNSAFE (torn data) | a concurrent call returned corrupted data |
| CAUTION | passed once, but shares a known-unsafe path or was not repeated |
| UNVERIFIED | not probed on a free-threaded build |

## Device, stream, and memory runtime

| API | Result | Where we use it | Notes / workaround |
|---|---|---|---|
| `torch.cuda.is_available` | SAFE (concurrent) | everywhere | Cheap; safe to call from workers. |
| `torch.cuda.device_count` | SAFE (concurrent) | device pool setup | Cache it; the value cannot change at runtime. |
| `torch.cuda.get_device_name` | SAFE (concurrent) | logs, telemetry | Pure metadata query. |
| `torch.cuda.get_device_capability` | SAFE (concurrent) | kernel dispatch | Pure metadata query. |
| `torch.cuda.get_device_properties` | SAFE (concurrent) | VRAM planning | Pure metadata query. |
| `torch.cuda.current_device` | SAFE (concurrent) | device bookkeeping | Thread-local, no lock contention. Never cache a capability or support result under an indexless `cuda` device; resolve the calling thread's ordinal first, or two threads on different GPUs share one entry (#9608). |
| `torch.cuda.set_device` | SAFE (concurrent) | worker entry points, backend cache release | Thread-local. Set it explicitly in every worker; the probe asserts isolation. A helper that switches device for a side effect must restore the caller's device in a `finally`; `MemTracker`'s auto-GC used to leave the releasing thread pinned to the GC'd GPU (#9609). |
| `torch.cuda.current_stream` | SAFE (concurrent), thread-local | copies, events | Returns the calling thread's stream. Never cache another thread's stream. |
| `torch.cuda.Stream` | SAFE (concurrent), per-thread | forward workers | Create one stream per worker; do not share a stream across threads. |
| `torch.cuda.stream` (context manager) | SAFE (concurrent), per-thread | scoped work | Only affects the calling thread. |
| `torch.cuda.device` (context manager) | SAFE (concurrent), thread-local | P2P peer copies | Sets the calling thread's current device and restores it on exit. **Required** around a HIP peer copy: see manual finding 5. |
| `torch.cuda.Event` (record / wait / synchronize) | SAFE (concurrent), per-thread | P2P copy ordering, Hessian readiness | Record on the producing stream, `wait_event` on the consuming one. Do not synchronize an event from a thread that did not record it. |
| `torch.cuda.synchronize` | SAFE (concurrent) | tests, diagnostics | Safe but waits for the whole device. Use a stream sync in hot paths. |
| `torch.cuda.empty_cache` | SAFE (concurrent) | VRAM pressure handling | Takes the allocator lock; safe, but it serializes workers. Call it from one place, not per worker. |
| `torch.cuda.mem_get_info` | SAFE (concurrent) | Hessian staging budget, VRAM checks | Was suspected in an early hang; the traceback proved the hang was in `broadcast_coalesced`. Keep it out of tight loops. |
| `torch.cuda.memory_allocated` | SAFE (concurrent) | telemetry | Cheap allocator query. |
| `torch.cuda.max_memory_allocated` | SAFE (concurrent) | telemetry | Cheap allocator query. |
| `torch.cuda.reset_peak_memory_stats` | SAFE (concurrent) | per-layer telemetry | Resets process-wide peaks; do not use it to measure a single worker. |
| `torch.cuda.memory_stats` | SAFE (concurrent) | telemetry | Builds a dict; slower than the scalar queries. |
| `torch.cuda.set_per_process_memory_fraction` | SAFE (concurrent), process-wide | VRAM budgeting | Global setting; call once during setup, never from workers. |
| `torch.cuda.get_rng_state_all` | SAFE (concurrent), process-wide | determinism / tests | Serializes RNG state; slow and global. |
| `torch.cuda.set_rng_state_all` | SAFE (concurrent), process-wide | determinism / tests | Restores global RNG; do not use to give workers independent streams. Use `torch.Generator` per worker instead. |
| `torch.cuda.can_device_access_peer` | SAFE (concurrent), needs 2 GPUs | `gptqmodel.utils.p2p` | Only reports capability; it does not enable access. |
| `torch.cuda.is_initialized` | SAFE (concurrent) | startup checks | Avoid calling before you want CUDA initialized. |
| `torch._C._cuda_hasPrimaryContext` | SAFE (concurrent) | `gptqmodel.utils.torch.cuda_primary_context_claimed` | Reads the driver's primary-context state without creating it, so `torch_sync()` and the janitor can skip a device this process never touched (issue #4653). `scripts/gil0_api_probe.py --only torch._C._cuda_hasPrimaryContext` passed 8 threads x 4 iterations on Python 3.14.7 with `PYTHON_GIL=0` and two RTX 4090s (torch 2.15.0+cu132, 2026-11-17). It is a pure driver-state query like `memory_allocated`; `None` on builds without it keeps the historical synchronize/invalidate behavior. HIP answers conservatively (every device reads active once any allocation happened), so ROCm workers still synchronize all devices and the skip only helps NVIDIA builds. |
| `torch.cuda.is_current_stream_capturing` | SAFE (concurrent) | graph guards | Thread-local. |
| `torch.cuda.get_arch_list` | SAFE (concurrent) | diagnostics | Pure metadata query. |
| `Tensor.record_stream` | SAFE (concurrent), shared immutable storage | QQQ packed GPU cache, Torch streaming dequant, P2P raw copies, activation staging and kernel scratch | `scripts/gil0_api_probe.py --only Tensor.record_stream` passed three processes per backend on CUDA and ROCm with `PYTHON_GIL=0`. In each run eight workers record their own streams against two shared inputs, release the inputs before draining the consumers, and verify the outputs under allocator pressure. Use an event for producer ordering. The probe covers the storage lifetime API independently of the cache publication logic. In the opt-in Torch streaming path, use per-thread streams and avoid sharing one tensor across concurrent streaming forwards. Its module-level stream cache still uses an unlocked check and insertion. |
| `Stream.wait_stream` | UNVERIFIED under GIL=0, except the shared EXL3 quantization stream (measured) | Torch streaming dequant `gptqmodel/nn_modules/qlinear/torch.py:704`, `:728`; host streaming `gptqmodel/utils/stream.py:268`; activation staging `gptqmodel/utils/cuda_activation_buffer.py:113`; Paro stage capture `gptqmodel/quantization/paro/optimization.py:1942`, `:1957`; EXL3 quantize `gptqmodel/exllamav3/modules/quant/exl3_lib/quantize.py:561`, `:646`, `:683`, `:747`, `:1052`, `:1096`, `:1443` | Not probed on a free-threaded build. It inserts an event dependency between two streams and changes stream ordering, not tensor data; the caller/device wait pairs share the per-device EXL3 stream returned by `get_quant_stream`, which is deliberately shared by every worker on that device (`quantize.py:247-285`, issue #4586). The EXL3 caller/device waits are same-stream no-ops once workers share that stream, and the tile scratch is keyed by that same stream, so no two workers can write one buffer. `tests/test_exl3_workspace.py::test_concurrent_quantize_shares_one_stream_and_scratch_per_device` measured this on 2026-11-17 on both accelerators, each with `PYTHON_GIL=0` and `sys._is_gil_enabled() is False`. Four threads quantize four projections concurrently on one shared stream per device; every packed tensor matched an isolated run exactly, one stream and one scratch pair were created per device, and each call's Hessian-weighted error stayed below 0.05. Stream sharing at the other `get_quant_stream` call sites (multi-GPU tile split, the standalone core quantizers) is exercised only through the same single-device entry point and remains unprobed concurrently. `gptqmodel/utils/stream.py` caches its copy stream under `_STREAM_CACHE_LOCK` (`stream.py:74`, `:103-114`), while the TorchLinear dequant-stream cache (`qlinear/torch.py:856-862`) is unlocked. |
| `torch.cuda.CUDAGraph` + `torch.cuda.graph` | SAFE (single-thread only); UNVERIFIED under GIL=0 | Paro stage optimizer: `gptqmodel/quantization/paro/optimization.py:1960-1962` (`_run_stage_gptqmodel_cudagraph`) | Graph capture is process-global. Capture is reached only on a CUDA tensor stage with `fused_rotation` set, `inputs_train.shape[0] >= batch_size`, and `stage_cudagraph` not False (`optimization.py:1877-1889`); ROCm is excluded (`optimization.py:1881`). The looper disables it for the default `opt_scope="module"` (`gptqmodel/looper/paro_processor.py:673-683`, `gptqmodel/quantization/config.py:5764`), but `opt_scope` of `compute_block`/`layer` and the public `optimize_paro_linear(..., stage_cudagraph=None)` default (`optimization.py:1877-1878`) reach the capture. Capture on the thread that owns the model and replay from that thread's stream; do not capture or replay concurrently. The probe is single-shot (`scripts/gil0_api_probe.py:45`, `:123-124`) and was not run in this change. |

## Cross-device collective copies

| API | Result | Where we use it | Notes / workaround |
|---|---|---|---|
| `torch.cuda.comm.broadcast_coalesced` | UNSAFE (hangs / torn data) on **both** ROCm and CUDA; payload-dependent | was `gptqmodel/utils/p2p.py`; removed | Confirmed broken on both backends under `PYTHON_GIL=0`. ROCm 4x R9700 (torch `2.16.0.dev20261025+rocm10.1`, Python 3.14.10t): 6/6 realistic trials failed, 4 hangs inside `torch._C._broadcast_coalesced` and 2 torn copies; a 4-trial rerun gave 2 torn + 1 SIGSEGV. NVIDIA 2x RTX 4090 (torch `2.16.0.dev+cu130`, Python 3.14.10t): 6/6 trials torn, and a 10-trial rerun gave 8 torn + 2 hangs. Nuance: small payloads (two 8192-element tensors) passed 8/8; 1024x1024 (4 MiB) payloads tear ~80% of the time. Treat any size as unsafe. Replaced by `gptqmodel.utils.p2p.peer_copy_batch`. |
| `torch.cuda.comm.broadcast` | CAUTION | not used | Same `torch._C._broadcast` family. One probe run passed; do not call it from workers. |
| `torch.cuda.comm.reduce_add` | UNSAFE (hang / crash) | not used | Segfaults (SIGSEGV, exit -11) under concurrent use, and on NVIDIA hung 2/3 trials inside `torch/nn/parallel/comm.py:111` -> `torch/cuda/nccl.py:121` (`nccl.reduce`); a 2-thread x 2-task control hung the same way. Reduce Hessian partials with `add_` on explicit streams instead. |
| `torch.cuda.comm.gather` | CAUTION | not used | One probe run passed; not repeated. Prefer explicit `peer_copy_batch` into preallocated buffers. |
| `torch.cuda.comm.scatter` | CAUTION | not used | One probe run passed; not repeated. Same caution as `gather`. |
| `torch.nn.parallel.replicate` | CAUTION (serialized), skipped when GIL=0 | `gptqmodel/utils/looper_helpers.py` replica fast path | Internally calls `broadcast_coalesced`, so it inherits the failure above. It is called through `_THREAD_SAFE_PARALLEL` (a module-wide lock), and `clone_module_for_devices` now skips it entirely when `has_gil_disabled()`; the deepcopy path uses `move_module_to_device`/`peer_copy_batch`. `use_torch_replicate` is off by default; enable it only after qualifying replicate for the target build. |
| `gptqmodel.utils.p2p.peer_copy_batch` (ours) | SAFE (concurrent) | module moves, calibration input staging, Hessian copies | `ctypes` call into `cudaMemcpyPeerAsync`/`hipMemcpyPeerAsync`; the GIL is released for the call. The enqueue runs with the **destination device current**, which HIP requires (manual finding 5). Returns `False` when the group is not a simple two-device batch so callers can fall back to `Tensor.to`. |

## Vendored NF12 operators

| API | Result | Where we use it | Evidence and limit |
|---|---|---|---|
| `gptqmodel_nfx.nf12` encode/decode/decode_fp32/sub_fp32/linear/linear_fp32/linear_bf16_fp32/embedding/rowmajor_pack/rowmajor_embedding | SAFE (concurrent), NVIDIA CUDA | online BF16 weight preparation, fused `w - wq` diff, and inference | `scripts/gil0_api_probe.py --only gptqmodel_nfx.nf12.ops` covers canonical and row-major embedding, including the one-ID persistent-CTA row-major launch, the FP32 widening store, and the fused widening-subtract store. The canonical row passed four separate processes, each 8 threads × 4 iterations, on 2026-11-10 with Python 3.14.7 GIL disabled, PyTorch 2.15.0+cu132 and two NVIDIA PG506-230 SM80 GPUs; the `decode_fp32` row was re-run on 2026-11-14 with Python 3.14.10, PyTorch 2.16.0.dev20261102+cu130 and two RTX 4090s, and the `sub_fp32` check was added to the same probe. The probe prewarms JIT compilation, assigns worker devices explicitly, checks exact decoded/embedded values, `decode_fp32` versus `decode().float()` bit equality, `sub_fp32` versus `decode_fp32` with a zero `wq`, BF16/FP32 linear results, FP32 Tensor Core scores, and exact row-major versus canonical gather bits for one and multiple IDs, then synchronizes each worker stream. ROCm is explicitly unsupported by this CUDA package; GPT-QModel's separate HIP runtime remains its path. |
| `gptqmodel.utils.nf12_hip.embedding` / `linear` / `decode_fp32` / `sub_fp32` / `rowmajor_pack` / `rowmajor_embedding` | SAFE (concurrent), ROCm RDNA4 | canonical and production row-major BF16 embedding lookup, FP32 widening decode, fused `w - wq` diff, plus M16 linear inference | `scripts/gil0_api_probe.py --only gptqmodel_nf12_hip.embedding` passes canonical lookup, row-major lookup, `decode_fp32` bit equality against `decode().float()`, `sub_fp32` bit equality against `decode_fp32` with a zero `wq`, and cached-dispatcher M16 linear on two Radeon AI PRO R9700 GPUs with Python 3.14.10, PyTorch 2.16.0.dev20261025+rocm10.1 and `PYTHON_GIL=0`. JIT and both devices are prewarmed under a lock; workers select their device explicitly, use separate streams, and compare exact BF16 embedding bits including signed zero and invalid-ID rows against a dense Torch gather. The linear output is checked bit-exactly against the first decoded weight column with a one-hot activation. The probe covers read-only packed inputs, not simultaneous mutation, and does not qualify gfx1250 hardware. |
| `gptqmodel.utils.macaq_triton.mxfp4_w4a4_linear` | SAFE (concurrent) with cold JIT serialized, ROCm gfx1201 | MACaQ packed W4A4 inference | `scripts/gil0_api_probe.py --only 'MACaQ Triton W4A4'` passed three separate child processes on two Radeon AI PRO R9700 GPUs with Python 3.14.10t, PyTorch 2.16.0.dev20261025+rocm10.1, Triton 3.9, and `PYTHON_GIL=0`. Each process used eight threads × four calls, thread-local device selection and streams, and compared complete BF16 outputs exactly with serial prewarmed outputs. The probe covers read-only packed weights, the fused activation transform, activation packing and GEMM. Cold concurrent compilation is covered by the process-wide `_TRITON_COMPILE_LOCK` in `gptqmodel.utils.triton_jit` (manual finding 10); the probe still prewarms, and shared-weight mutation is out of scope. |
| `awq_gemm_kernel` (`gptqmodel.quantization.awq.modules.triton.gemm`) | SAFE (concurrent) with cold JIT serialized, ROCm gfx1201 | AWQ 4-bit GEMM inference | Issue #4094: `PYTHON_GIL=0`, empty `TRITON_CACHE_DIR`, 24 threads calling `generate()` on `AWQ-Llama-3.2-1B-g128-gemm` aborted 4/4 runs with `Critical nanobind error: inst_dealloc("triton._C.libtriton.ir.type")` and exit code 134. With `_TRITON_COMPILE_LOCK`, the same 24-thread cold run exits 0 in 4/4 runs (`tests/test_awq_triton_cold_jit.py` repeats it twice). Warm-cache runs were already safe. |
| GPTQ Triton GEMM during two-GPU embedding requantization | CAUTION on cold JIT, NVIDIA Ada | Decoder replay before final-norm calibration | [#9300](https://github.com/ModelCloud/GPTQModel/issues/9300) records a cold compile abort on two RTX 4090s with CPython 3.14.10t, Torch 2.15.0+cu132, and Triton 3.9. All five selected endpoint tests passed after warming the cache with the same runtime and the GIL disabled. The warm run qualifies those cached specializations. |
| `gptqmodel_nfx.nf12.prepare_fp32_gate` and packed FP32 B1 router | SAFE after JIT prewarm; CAUTION on cold Triton compilation | lossless compressed router preparation and staged verifier projection | The original probe passed 3/3 child processes on 2026-11-11, each 8 threads × 4 iterations, Python 3.14.7 GIL disabled, PyTorch 2.15.0+cu132 and two NVIDIA PG506 SM80 GPUs. On 2026-11-12, source-replacement checks passed 13/14 child processes with Python 3.14.10 GIL disabled, PyTorch 2.16.0.dev20261102+cu130 and two RTX 4090s. Three later unprewarmed children crashed with a Triton nanobind deallocation error during the replacement fallback; after the probe prewarmed that kernel on each GPU under its initialization lock, 3/3 children passed. The specific cold-compilation root cause is not proven. Preparation serializes cache publication and Torch indexing under `_gate_lock`; source revisions are checked at lookup. Mutating through `.data` or an inference tensor requires an explicit reprepare. ROCm is unsupported by this CUDA package. |
| Tensor `_version`, `data_ptr`, `device`, `dtype`, `shape`, `is_inference` | SAFE (concurrent), NVIDIA CUDA in measured build | NF12 prepared-view revision key | `scripts/gil0_api_probe.py --only 'Tensor cache revision metadata'` passed three child processes on 2026-11-12, each 8 threads × 4 iterations, on the same free-threaded Python 3.14.10, PyTorch 2.16.0.dev20261102+cu130, two RTX 4090s. The probe checks that ordinary `copy_` increments `_version` while identity/metadata stay stable, and that inference tensors report no version counter. It does not test concurrent mutation of one shared source tensor. |
| `gptqmodel_nfx.nf12.linear_fp32` Ampere prefill gate | SAFE (concurrent), NVIDIA CUDA | 384x5120 FP32 router prefill from NF12 weights | `scripts/gil0_api_probe.py --only gptqmodel_nfx.nf12.prefill_gate` passed three separate processes on 2026-11-11, each 8 threads × 4 iterations on two NVIDIA PG506 SM80 GPUs with Python 3.14.7 GIL disabled and PyTorch 2.15.0+cu132. The probe prewarms the Triton kernel, gives each worker a device and input, checks the FP32 output and bias, and synchronizes its stream. It covers `torch.cuda.get_device_capability`, call-local `nf12.decode`, `torch.empty`, and the Triton launch. ROCm takes the existing fallback. |

## CPTC native operators

| API | Result | Where we use it | Evidence and limit |
|---|---|---|---|
| `gptqmodel_cptc.encode`, `decode`, `mma` | SAFE (concurrent) on CUDA and ROCm RDNA4 | CPTC weight-only finalize and inference | `scripts/gil0_api_probe.py --only 'CPTC native ops'` passed three processes on each backend with Python 3.14.10t and `PYTHON_GIL=0`. Each process used eight threads and four calls per thread across two RTX 4090s with PyTorch `2.16.0.dev20261102+cu130` or two Radeon AI PRO R9700s with `2.16.0.dev20261025+rocm10.1`. Workers select their own device and stream. The test compares packed bytes and scales with the serial run and compares native decoding and a one-hot BF16 forward with Torch decoding. Inputs and scratch are worker-owned. |

| CPU `Tensor.is_shared` and `Tensor.to(copy=True)` | SAFE (concurrent) | CPTC worker payload installation | The `CPTC private CPU pack storage` probe passed three child processes, each with eight threads and four calls per thread, on free-threaded Python 3.14.10 with `PYTHON_GIL=0` and Torch 2.16.0.dev20261102+cu130. Each call distinguishes process-shared CPU storage from private storage and checks the private copy against the original bytes. Buffers are worker-owned. |

## MACaQ compiled quantization

| API | Result | Where we use it | Evidence and limit |
|---|---|---|---|
| `torch.compile` / `_compiled_flip_sweep` | SAFE when serialized, ROCm `gfx1201` | MACaQ default flip refinement | `scripts/gil0_api_probe.py --only 'MACaQ compiled flips ROCm'` passed three separate processes on two Radeon AI PRO R9700 GPUs with Python 3.14.10t, PyTorch 2.16.0.dev20261025+rocm10.1, and `PYTHON_GIL=0`. Each process used eight threads × four calls, including first-use compilation, thread-local devices and streams, and exact packed-code comparison to eager sweeps. The probe asserts that compilation actually occurred. On free-threaded builds `_COMPILED_FLIP_LOCK` serializes compiler creation and all compiled calls; on GIL builds it serializes only the first call. This does not qualify unsynchronized compiler calls or other ROCm architectures. Free-threaded NVIDIA builds reject the compiled path and use the eager sweep. |

## Tensor creation and elementwise ops

| API | Result | Where we use it | Notes / workaround |
|---|---|---|---|
| `torch.empty` | SAFE (concurrent) | staging buffers; QQQ per-call reduce scratch `gptqmodel/nn_modules/qlinear/qqq.py:53` | Allocator is internally locked; contention only, no correctness risk. QQQ allocates its `qqq_gemm` `C` scratch per call (#4621), so concurrent forwards on their own streams get independent blocks instead of racing a process-wide cache. |
| `torch.zeros` | SAFE (concurrent) | buffers, masks | Fills on the current stream. |
| `torch.ones` | SAFE (concurrent) | tests, probes | - |
| `torch.full` | SAFE (concurrent) | constant buffers | - |
| `torch.randn` | SAFE (concurrent) | calibration data, tests | Uses the per-device RNG; pass a `torch.Generator` for reproducibility per worker. |
| `torch.rand` | SAFE (concurrent) | tests | Same RNG caveat as `randn`. |
| `torch.arange` | SAFE (concurrent) | position ids, index buffers | - |
| `torch.eye` | SAFE (concurrent) | tests | - |
| `torch.tensor` | SAFE (concurrent) | constants | Copies host data; prefer `as_tensor` when the input is already a tensor. |
| `torch.as_tensor` | SAFE (concurrent) | constants | No copy when dtype/device already match. |
| `torch.as_tensor` over a `__cuda_array_interface__` exporter | SAFE (concurrent), NVIDIA CUDA | `_GGMLSharedWeight.as_tensor`: `GGUFCudaKernel.qweight` as a zero-copy view of the ggml weight buffer (#4387) | `scripts/gil0_api_probe.py --only 'torch.as_tensor (__cuda_array_interface__ view)'` passed three separate processes on 2026-11-17, each 8 threads × 4 iterations, with Python 3.14.10 GIL disabled, PyTorch 2.16.0.dev20261102+cu130 and one RTX 4090. The probe checks that the view aliases the exporter's pointer, is not an inference tensor under `inference_mode(False)`, and reads the same bytes. The view keeps the exporter alive. In GPT-QModel the call also runs under `_GGMLBridge.cuda_backend_lock`. |
| `torch.from_numpy` | SAFE (concurrent) | host-side data | CPU only; shares memory with the array. Do not resize the source. |
| `torch.zeros_like` | SAFE (concurrent) | accumulators | - |
| `torch.ones_like` | SAFE (concurrent) | masks | - |
| `torch.empty_like` | SAFE (concurrent) | Hessian staging | Used for the single P2P staging buffer in `quantization/gptq.py`. |
| `torch.full_like` | SAFE (concurrent) | tests | - |
| `torch.cat` | SAFE (concurrent) | batching, packing, and calibration row norm chunks | - |
| `torch.stack` | SAFE (concurrent) | batching | - |
| `torch.split` | SAFE (concurrent) | sharding | - |
| `torch.unsqueeze` | SAFE (concurrent) | shape plumbing | - |
| `torch.diagonal` | SAFE (concurrent) | math kernels | - |
| `torch.matmul` | SAFE (concurrent) | calibration, Hessian | cuBLAS/hipBLAS handle per stream; safe. |
| `torch.compile` / compiled MACaQ flip sweep | SAFE when serialized on ROCm `gfx1201`; rejected on free-threaded NVIDIA | optional MACaQ quantization speed path | NVIDIA free-threaded builds use the eager sweep even when importing a native extension re-enables the GIL at runtime; `sys._is_gil_enabled()` alone is not a safe gate. ROCm `gfx1201` keeps the per-call lock described above. |
| `torch.compile` / per-layer TorchLinear decoder | UNSAFE under free-threading; skipped to eager | `TorchLinear` 2/4/8-bit packed decode | Every TorchLinear layer shares the `_decode_248_weight` code object, and dynamo's per-code-object cache is not free-thread safe. A CPU paged-dispatch sequence exited 139 in `dynamo_eval_custom_code` on a free-threaded 3.14 build with Torch 2.15. `TorchLinear.optimize()` now skips its per-layer compile while `has_gil_disabled()`; GIL builds keep the compiled path. Regression: `tests/test_torchlinear_free_threaded_compile_12037.py` and the paged-dispatch sequence in `tests/test_checkpoint_interop_4053.py`. |
| `torch.einsum` | SAFE (concurrent) | math kernels | - |
| `torch.where` | SAFE (concurrent) | masking | - |
| `torch.maximum` | SAFE (concurrent) | clamping | - |
| `torch.clamp` | SAFE (concurrent) | quantization bounds | - |
| `torch.round` | SAFE (concurrent) | rounding | - |
| `torch.rsqrt` | SAFE (concurrent) | normalization | - |
| `torch.topk` | SAFE (concurrent) | act-order selection | - |
| `torch.argsort` | SAFE (concurrent) | act-order selection | - |
| Native CUDA/HIP Jacobi `svd` and `pinv`, `c10::cuda::memcpy_and_sync` | SAFE (concurrent) on RTX 4090, RTX 5090, and Radeon AI PRO R9700 | Standalone linalg for EoRA, LeapQuant, and block-float calibration | `scripts/gil0_api_probe.py --only 'Native GPU SVD and pinv'` passed three mixed RTX 4090 and RTX 5090 runs and three runs with two R9700s on CPython 3.14.10t with `PYTHON_GIL=0`. Torch was `2.16.0.dev20261102+cu130` or `2.16.0.dev20261025+rocm10.1`. Eight threads used private streams and checked FP64 reconstruction and CPU FP64 pseudoinverses for batches of 8×8, 64×64, and 16×224 matrices, plus an FP64-input 8×64×32 SVD and pseudoinverse against a CPU FP64 oracle. |
| VQRound vector codebook | SAFE (concurrent), CUDA and ROCm | VQRound Lloyd assignment, centroid update and reconstruction | The codebook probe passed three independent processes per backend with the GIL disabled. Each process checked the labels and centroid values against a scalar oracle under concurrent calls. |
| `_deterministic_segment_sum` (VPTQ k-means) | SAFE (concurrent), CUDA and ROCm | VPTQ weighted k-means codebook reduction | `scripts/gil0_api_probe.py --only 'VPTQ deterministic segment sum'` passed three independent processes per backend with the GIL disabled, each 8 threads x 4 iterations on assigned devices with per-thread streams. The probe covers `torch.bincount`, `torch.cumsum` (float64 prefix), `Tensor.movedim` / `contiguous` / `double`, `Tensor.clamp_min`, and boolean-mask assignment, and compares every result with an independent float64 `index_add_` oracle (relative error < 1e-6). Empty buckets must be exactly zero and repeat calls must be bitwise identical. |
| `torch.sum` | SAFE (concurrent) | reductions | Reduction kernels use the current stream. |
| `torch.mean` | SAFE (concurrent) | reductions | - |
| `torch.all` | SAFE (concurrent) | validation | - |
| `torch.equal` | SAFE (concurrent) | tests | - |
| `torch.isfinite` | SAFE (concurrent) | NaN guards | - |
| `torch.isnan` | SAFE (concurrent) | NaN guards | - |
| `torch.bitwise_and` / `_or` / `_xor` | SAFE (concurrent) | quantization packing | - |
| `torch.bitwise_left_shift` / `torch.bitwise_right_shift` | SAFE (concurrent) + CPU/GPU | TurboQuant 1-4 bit code packing | Probed 2026-12-01 on Python 3.14.7t / Torch 2.15.0+cu132 (CUDA) and Python 3.14.7t / Torch 2.16.0.dev20261029+rocm10.1 (ROCm) with `PYTHON_GIL=0`: three independent processes per backend, 8 threads x 4 iterations, all PASS. The probe round-trips 3-bit codes through `_pack_codes`/`_unpack_codes` and compares exactly. |
| `Tensor.view(dtype)` (INT32 to FP32) | SAFE (concurrent), CUDA and ROCm | AQLM beam-search scaling | `scripts/gil0_api_probe.py --only 'Tensor.view(dtype) FP32 exponent'` passed three processes per backend with `PYTHON_GIL=0`, each running 8 threads x 4 iterations. The probe checks storage aliasing and compares all powers from `2**-126` through `2**126` exactly against a scalar oracle. |
| `torch.bucketize` | SAFE (concurrent) + CPU/GPU | TurboQuant MSE nearest-centroid selection | Same 2026-12-01 probe matrix, all PASS. Stateless selection over per-call values and bounds. |
| `torch.cumulative_trapezoid` + `torch.trapezoid` | SAFE (concurrent), CPU codebook solver | TurboQuant CDF and first-moment quadrature | Same 2026-12-01 probe matrix, all PASS. The production solver runs FP64 on CPU; the probe also exercised the ops on accelerator tensors. |
| `torch.searchsorted` | SAFE (concurrent), CPU codebook solver | TurboQuant piecewise-linear codebook interpolation | Same 2026-12-01 probe matrix, all PASS. |
| TurboQuant Hadamard butterfly (`reshape` / `cat` / add) | SAFE (concurrent) + CPU/GPU | KV rotation and inverse rotation | Same 2026-12-01 probe matrix, all PASS. The probe checks finite output and norm preservation. |
| TurboQuant codebook solver (`_lloyd_max_centroids`) | SAFE (concurrent), CPU | shared per-cache codebook | Same 2026-12-01 probe matrix, all PASS. `lru_cache` may duplicate a cold solve under a race, but every caller receives the same immutable centroid/bound tuples. |
| TurboQuant packed cache (`TurboQuantLayer.update` / `materialize`) | Original CPU path SAFE with one cache per thread. Revised device path unverified. | runtime KV cache | The 2026-12-01 probe used CPU tensors for this case. The revised probe exercises range-safe RMS normalization and append/readout on the current device. Each worker owns one cache. |
| `Tensor.index_select` row gather | SAFE (concurrent), NVIDIA CUDA | quantized embedding row decode (packed word row, shift, and group gathers) | Probed 2026-11-12 on Python 3.14.7t / Torch 2.15.0+cu132 with `PYTHON_GIL=0`, 8 threads x 4 iterations, three separate processes, all PASS. Each worker decoded 256 token rows on its assigned device from a golden-packed table built once and compared bit-exactly against a precomputed result; a torn or cross-thread read would differ. The AMD/HIP runtime is covered by the ROCm embedding row-decode test, not this CUDA probe. |
| `dequantize_gemm` tiled AWQ path | SAFE (concurrent), CUDA and ROCm | Torch AWQ and Paro dense fallback | On 2026-11-13, `AWQ tiled dequantize_gemm` passed three independent subprocesses per backend with the GIL disabled, each running 8 threads x 4 iterations on assigned devices and per-thread streams. The independent FP64 oracle checks every output of 1100x2048 layers, group sizes 128 and -1, FP16/BF16/FP32 scales, signed packed words, and FP32 scales `1e-40` and `65536`. The composed probe covers bounded row tiles, complete/partial-group broadcasts, `torch.is_grad_enabled`, in-place integer subtraction, `torch.mul(..., out=...)`, and release of tile references. Each worker synchronizes its own stream before exact comparison. |
| `_scales_for_storage` FP16 GPTQ guard | SAFE (concurrent), NVIDIA CUDA | GPTQ pack workers | `GPTQ FP16 scale storage guard` passed three separate processes on 2026-11-12 with Python 3.14.7 GIL disabled, Torch 2.15.0.dev20260928+cu130, and two NVIDIA PG506 GPUs. Each process ran 8 threads x 4 iterations across both devices, checked exact finite FP16 cast results, and verified that mixed nonfinite, overflow, and underflow inputs were classified correctly. This probes the composed validation path, including its reductions and error formatting; ROCm concurrency was not measured in this run. |
| `_floor_scale_for_storage` and bounded GPTQ MSE search | SAFE (concurrent), CUDA and ROCm | GPTQ weight scale selection, including normalized smoothing domains | `scripts/gil0_api_probe.py --only 'GPTQ weight scale floor'` passed three separate processes per backend on 2026-11-13, each 8 threads × 4 iterations with the GIL disabled and explicit per-worker device selection. CUDA: Python 3.14.7 / Torch 2.15.0+cu132; ROCm: Python 3.14.10 / Torch 2.16.0.dev20261029+rocm10.1. Checks zero/arithmetic-underflow floors, symmetric/asymmetric MSE selection, tensor-valued normalized-domain bounds and exact reconstructed values. Independent quantization/packed-byte boundary tests cover FP16/BF16/FP32 inputs. |
| `_calc_affine_qparams` and `pseudo_quantize_dequant` affine fit | SAFE (concurrent), CUDA and ROCm | Paro initialization and no-calibration fallback | `scripts/gil0_api_probe.py --only 'Paro affine fit'` passed three independent processes per backend on 2026-11-16 with the GIL disabled. Each process ran 8 threads × 4 calls with explicit worker device selection and separate streams, covering FP16/BF16/FP32 extrema, `amin`/`amax`, FP32 promotion, `minimum`/`maximum`, normalized zero-point selection, scale fitting and output rounding. Every integer zero point and code matched an independent FP64 reference; outputs matched the independently rounded storage-precision oracle exactly. |
| `torch.floor_divide` | SAFE (concurrent) | packing | - |
| `torch.abs` / `exp` / `log` / `pow` | SAFE (concurrent) | math kernels | - |
| `torch.save` + `torch.load` | SAFE (concurrent), process-wide | checkpoints | File I/O; safe but serializes on the filesystem. Write distinct paths per worker. |
| `torch.set_default_dtype` / `torch.get_default_dtype` | UNSAFE (torn process state) when overlapped; serialized by `_MODEL_LOAD_LOCK` | transformers model construction in `ModelLoader.from_pretrained` / `from_quantized` | Process-global, not thread-local. transformers' `from_pretrained` saves/sets/restores it and enters meta-device and no-init contexts; two overlapping loads produced mixed dtypes, a meta `lm_head`, untied embeddings and a stuck default dtype (issue #4129, manual finding 11). All model construction holds `gptqmodel.models.loader._MODEL_LOAD_LOCK` (an `RLock`). |
| `torch.Generator(device="cuda")` | SAFE (concurrent), per-thread | deterministic sampling | One generator per worker. Never share a generator across threads. |
| `Tensor.to` (cuda:0 -> cuda:1) | SAFE (concurrent) (needs 2 GPUs) | fallback for every P2P fast path | Goes through the PyTorch copy machinery. Correct, but per-tensor and slower than `peer_copy_batch`; use it only as the fallback. |
| `Tensor.copy_` (non_blocking, cross-device) | SAFE (concurrent) (needs 2 GPUs) | P2P verify, Hessian adopt | Must synchronize the destination stream before reading the result. |
| `torch.set_num_threads` / `torch.get_num_threads` (per worker) | SAFE (serialized), process-global value scoped per task | `DeviceThreadPool` task scope (`gptqmodel/utils/threadx.py`, `_scoped_intraop_threads`), reached through `split_intraop_threads` | `torch.set_num_threads` updates libtorch's process-global `num_threads` as well as the calling thread's intra-op setting. A thread created later reads that global when its pool initializes, so leaving a worker budget installed capped every later caller thread (issue #4601: 205 -> 20 threads, ~2x slower CPU GEMMs). The pool now sets the budget under `_INTRAOP_SCOPE_LOCK` only for the duration of a warmup/task and restores the previous value in `finally`, including on exception; the last active scope restores the value captured before the first pool task. Each worker still bounds its own OpenMP team (issue #4356: 2622 -> 308 OS threads in the isolated 12-worker repro). The earlier probe only checked the caller's existing thread and therefore missed the global leak; `tests/test_thread_caps.py` now checks a fresh caller thread after successful and raising tasks. |
| `torch.inference_mode` | SAFE (concurrent), thread-local | inference paths | Thread-local grad mode; no shared state. |
| `torch.no_grad` | SAFE (concurrent), thread-local | calibration | Same as above. |
| `torch.is_autocast_enabled("cpu")` + `torch.autocast("cpu", enabled=False)` | SAFE (concurrent CPU) | GGUF Torch CPU FP32 reduction | On Python 3.14.10t / Torch 2.16.0.dev20261102+cu130 with `PYTHON_GIL=0`, the probe ran 8 threads x 4 iterations in three subprocesses. The active flag remained thread-local; the nested disabled context returned the exact FP32 dot `100000`, while surrounding BF16 dots stayed `99840`. |
| `torch.is_autocast_enabled("cuda")` + `torch.autocast("cuda", enabled=False)` | SAFE (concurrent CUDA) | NF12 wide fallback GEMM, Torch FP8 wide fallback | Probed 2026-11-10 on Python 3.14.7t / Torch 2.15.0+cu132 with `PYTHON_GIL=0`, 2x RTX 4090: 8 threads x 4 iterations, 3 subprocesses, all PASS. The CUDA autocast flag stayed thread-local and the nested disabled context produced the FP32 dot `100000` while the surrounding BF16 dots stayed `99840`. An 8-thread x 3-process stress of `NF12Linear`'s FP16 wide branch returned no hangs and no torn data; the bitwise differences observed were FP32-vs-FP64 rounding ties that also appear single-threaded. |
| `torch.get_autocast_dtype("cuda")` | SAFE (concurrent CUDA) | NF12 fallback predicate choosing FP16 vs wide | Probed 2026-11-10 on Python 3.14.7t / Torch 2.15.0+cu132 with `PYTHON_GIL=0`, 2x RTX 4090: 8 threads x 4 iterations in 3 subprocesses, three repeated runs, all PASS (probe `torch.get_autocast_dtype + torch.autocast (CUDA)`). The value stayed thread-local: `float16` outside a context, `bfloat16` inside one, unchanged across a nested `enabled=False` context. |

## Linear algebra and BLAS backend selection

| API | Result | Where we use it | Notes / workaround |
|---|---|---|---|
| CUDA/HIP FP32 and FP64 triangular solve | SAFE (concurrent), CUDA and ROCm | Strided rank-2 solves and CPTC YAQA block feedback | `scripts/gil0_api_probe.py --only 'CUDA/HIP FP64 triangular solve'` passed three warm processes on Python 3.14.10t with `PYTHON_GIL=0` on a mixed RTX 5090 and RTX 4090 process with Torch `2.16.0.dev20261102+cu130`, and three processes on two R9700s with Torch `2.16.0.dev20261025+rocm10.1`. Eight workers used separate streams and exact dyadic inputs. Padded rank-2 RHS views covered both layouts at orders 24 and 28 and widths 65, 257, and 1025. Batched FP64 solves at widths 512 and 8,192 covered both contiguous and interleaved RHS layouts, and fused feedback was exercised on the RTX 5090, RTX 4090, and R9700 devices. |
| Native Cholesky inverse with `out=`, `torch._C._overlaps`, `torch.autograd.graph.increment_version` | SAFE (concurrent) on RTX 4090, RTX 5090, and Radeon AI PRO R9700 | `gptqmodel_torch.linalg._gpu_cholesky_inverse` | `PYTHON_GIL=0 python scripts/gil0_api_probe.py --only 'CUDA/HIP Cholesky inverse out'` passed three runs each with a mixed RTX 4090 and RTX 5090 process and with two R9700s. Python 3.14.10t used PyTorch `2.16.0.dev20261102+cu130` and `2.16.0.dev20261025+rocm10.1`. Eight workers used private streams and validated distinct output buffers, in-place output, overlap rejection, exact values, and version increments. Coverage includes FP64 orders 56, 129, 1025, and 2112 and FP32 orders 63, 176, 1536, and 3584. The blocked FP64 cases check exact inverses of non-diagonal dyadic factors with both selected triangles. Batched FP32 and FP64 order-48 factors with batch 5 and a batched order-33 factor with batch 2 check both triangles and in-place and separate outputs. The batched status copy returns the first zero pivot as a host integer, so `Tensor.item` is no longer used. |
| `gptqmodel_torch.linalg._gpu_lu` (`solve_ex`, `solve`, `inv_ex`, `inv`) and `torch._linalg_check_errors` | SAFE (concurrent) on RTX 4090, RTX 5090, and Radeon AI PRO R9700 | JointQ scale refit and EXL3 diagonal-block inverse | `scripts/gil0_api_probe.py --only 'Native CUDA/HIP LU'` passed three runs with a mixed RTX 4090 and RTX 5090 process and three with two R9700s on Python 3.14.10t with `PYTHON_GIL=0`. PyTorch was `2.16.0.dev20261102+cu130` or `2.16.0.dev20261025+rocm10.1`. Eight workers used private streams and checked exact solutions and pivot status, including 257 FP64 order-eight systems, 64 order-44 solves, 128 order-16 systems with 40 RHS columns, 32,768-system FP32 order-eight solves and order-nine inverses, and strided FP64 Cholesky block inverses. |
| GPTVQ covariance inversion | SAFE (concurrent) through the validated LU path on CUDA and ROCm. Raw CUDA `torch.linalg.inv_ex` is unsafe for this batch. | `gptqmodel.quantization.gptvq._invert_covariance` | Three runs per backend of `scripts/gil0_api_probe.py --only 'GPTVQ covariance inverse'` passed with eight workers, two devices and FP32/FP64 batches of 128 order-two covariances. The oracle covers both a regular inverse and a singular matrix's ridge retry. The raw CUDA path returned up to 4.53e-6 relative drift in the concurrent test while the single-thread dyadic inverse was exact. Use CPU inversion when the native LU path is unavailable. |
| Native CUDA/HIP QR | SAFE (concurrent) on RTX 4090, RTX 5090, and Radeon AI PRO R9700 | `gptqmodel_torch.linalg._gpu_qr.qr` | `scripts/gil0_api_probe.py --only 'Native CUDA/HIP QR'` passed three runs on a mixed RTX 4090 and RTX 5090 process and three on two R9700s under Python 3.14.10t and `PYTHON_GIL=0`. PyTorch was `2.16.0.dev20261102+cu130` or `2.16.0.dev20261025+rocm10.1`. Eight threads used private streams and inputs after warming each target. The probe checked FP64 reconstruction for batches of 64×64, 128×64, and 384×48, an unbatched 432×16 matrix, a 512×512 blocked QR, and batches of 31×64 reduced, 64×128 complete, and 96×32 complete QR. The GIL stayed disabled. |
| GPT-QModel native vector norm | SAFE (concurrent) on RTX 4090, RTX 5090, and Radeon AI PRO R9700 | CUDA/HIP row, global, tiled calibration, and FP16 feature-axis reductions | `scripts/gil0_api_probe.py --only 'GPT-QModel native vector norm'` passed three runs on a mixed RTX 4090 and RTX 5090 process and three on two R9700s. Python 3.14.10t ran with `PYTHON_GIL=0` and PyTorch `2.16.0.dev20261102+cu130` or `2.16.0.dev20261025+rocm10.1`. Eight workers did four calls each on private streams and checked exact FP32 L2 totals, row maxima, a 12,288-by-128 FP16 feature-axis reduction with FP32 output, and padded 131-by-16,384 transposed norms with one row requiring a full FP64 retry. |
| `torch.linalg.eigh` / `Tensor.addr_` | SAFE (concurrent), ROCm | ADMM-Q spectral solve and PairSwap gradient correction | `scripts/gil0_api_probe.py --only 'ADMM-Q eigensolve and rank update'` passed three independent free-threaded runs. The probe checks float64 Hessian reconstruction and exact float32 rank updates on per-worker streams. Other backends are unverified. |
| `torch.linalg.eigvalsh` and the MagR grouped proximal update | SAFE (concurrent) after serialized initialization, CUDA and ROCm | MagR spectral step size and group clipping | `scripts/gil0_api_probe.py --only 'MagR eigensolve and grouped prox'` passed three fresh processes per backend. Worker-local streams check exact FP32 and FP64 results with tied magnitudes and a partial group. Concurrent first use of the raw CUDA eigensolver reproduced a lazy-wrapper error. `torch_linalg_eigvalsh` shares the linalg warmup lock for initialization. |
| DRQ Cholesky, triangular solve, SVD, and Lanczos eigensolve | SAFE (concurrent), CUDA and ROCm | DRQ post-quantization refinement | `scripts/gil0_api_probe.py --only 'DRQ refinement'` passed three independent runs per backend with the GIL disabled. Eight workers over two devices used private streams and checked exact codes and decoded weights against a rank-one fixture with a known objective. The probe covers 16×16 FP32 exact SVD and 257×257 FP64 Lanczos. |
| DRQ capture row gather and dtype promotion | SAFE (concurrent), CUDA and ROCm | `DRQCapture.add` | `scripts/gil0_api_probe.py --only 'DRQ capture row gather'` passed three independent runs per backend with the GIL disabled. Workers use private streams and reservoirs. Each checks exact mixed-dtype survivor values and FP64 storage against a CPU concatenate-then-select reference. |
| `Tensor.addr_` / `Tensor.tolist` in the QuantEase sweep | SAFE (concurrent), CUDA and ROCm | Rank-one residual updates and dead-column mask | `scripts/gil0_api_probe.py --only 'QuantEase coordinate sweep'` passed three independent free-threaded runs per backend. Eight workers use private tensors and streams across two devices and compare exact grid values for correlated live columns and a dead column. |
| SignRound STE and `Tensor.backward` | SAFE (concurrent), CUDA and ROCm | SignRound training on looper workers | `scripts/gil0_api_probe.py --only 'SignRound autograd'` passed three independent free-threaded runs per backend. Eight workers trained independent FP32 grids on private streams across two devices, with four calls per worker. The probe checked the learned rounding direction, exact code reconstruction and agreement with an FP64 projection-loss calculation. |
| `gptqmodel_torch.linalg._gpu_eigh.eigh`, `Tensor.item`, `c10::cuda::memcpy_and_sync` | SAFE (concurrent) on RTX 4090, RTX 5090, and Radeon AI PRO R9700 | Native FP64 symmetric eigensolve and stream-ordered copy of the status flags into a caller-local host buffer | `scripts/gil0_api_probe.py --only 'Native GPU eigh'` passed three independent processes with a mixed RTX 4090 and RTX 5090 and three with two R9700s under Python 3.14.10t and `PYTHON_GIL=0`. PyTorch was `2.16.0.dev20261102+cu130` or `2.16.0.dev20261025+rocm10.1`. Eight threads did four calls each on private streams after warming each target, using a single order-eight system, batches of five at orders 16 and 22 on CUDA or 16 and 48 on ROCm, wide batches of 128 at orders 2 and 33 in FP64, and a wide FP32 batch of 128 order-two systems, including a diagonal system in each batch. The probe checks eigenvalues against CPU Torch, matrix reconstruction, and the disabled GIL. All runs covered a padded wide rank-four FP32 batch of 2,048 order-two systems; the ROCm runs also covered a padded batch of 256 order-eight systems and 2,048 order-17 systems, checked against a CPU FP64 oracle on each private stream while the other device was current. |
| PairSwap staging and selection (`torch.randperm`, `Tensor.copy_`, `Tensor.max(dim=...)`, `Tensor.index_select`, `Tensor.item`, `Tensor.tolist`) | SAFE (concurrent), ROCm | ADMM-Q local search | The ADMM-Q probe passed three independent free-threaded runs. Workers use private CPU generators, staging buffers, and device streams, and compare the selected pair, reconstructed weights, and flip count against a seeded CPU expectation for equal gains. |
| `Tensor.cpu().numpy()` on strided boolean masks | SAFE (concurrent), CUDA and ROCm | SDAR visibility row grouping | `scripts/gil0_api_probe.py --only 'Tensor.numpy strided visibility rows'` passed three independent runs per backend. Eight workers compared transposed rows with independent byte patterns on two devices in each iteration. |
| `torch.linalg.cholesky` | SAFE (concurrent), ROCm R9700; UNVERIFIED on CUDA | GPTQ Hessian inverse `gptqmodel/quantization/gptq.py:1866`, `:1867`; QQQ `gptqmodel/quantization/qqq.py:822`, `:824`; VPTQ `gptqmodel/quantization/vptq.py:652`, `:659`; EXL3 `gptqmodel/exllamav3/modules/quant/exl3_lib/quantize.py:463`; TT block-float `gptqmodel/utils/tt_blockfloat_quant.py:511`; GSQ `gptqmodel/quantization/gsq_training.py:1318`; background linalg warmup `gptqmodel/utils/linalg_warmup.py:88` | Issue #4207 reports a probe on 4x Radeon AI PRO R9700, Python 3.14t `PYTHON_GIL=0`: 8 threads x 6 iterations with per-thread streams, 1024x1024 fp32, bitwise equal to a single-thread run, 4/4 processes (2 cold, 2 warm). CUDA was not probed, so CUDA is UNVERIFIED. The GPTQ/QQQ/VPTQ calls run on looper device workers (`gptqmodel/looper/module_looper.py:183-187`, `gptqmodel/looper/weight_only_processor.py:145`); the background warmup is a separate thread and serializes under `_GLOBAL_WARMUP_LOCK` (`gptqmodel/utils/linalg_warmup.py:25`, `:119`). `scripts/gil0_api_probe.py` has no cholesky probe yet; add one and run it on the target build before relying on CUDA. |
| `torch.linalg.cholesky_ex` | SAFE (concurrent), ROCm R9700; UNVERIFIED on CUDA | GPTQ damp probe `gptqmodel/quantization/gptq.py:1844`; GSQ scalar `gptqmodel/quantization/gsq_scalar.py:79`; EXL3 diagnostics `gptqmodel/utils/exl3_diagnostics.py:91`; ROCm quantize prewarm `gptqmodel/utils/linalg_warmup.py:204` | Same #4207 probe as `torch.linalg.cholesky`. `check_errors=False` makes a non-positive-definite input report through `info` instead of raising. CUDA UNVERIFIED. |
| GPTQ native GPU Cholesky | SAFE (concurrent), RTX 4090, RTX 5090, and Radeon AI PRO R9700 | `gptqmodel_torch.linalg._gpu_cholesky` | `scripts/gil0_api_probe.py --only 'GPTQ native GPU Cholesky'` passed three warm runs on mixed RTX 5090 and RTX 4090 and three runs on two R9700 GPUs. Python 3.14.10t used `PYTHON_GIL=0` with PyTorch `2.16.0.dev20261102+cu130` and `2.16.0.dev20261025+rocm10.1`. Eight workers ran four iterations on private streams and used an independently constructed bidiagonal factor. Coverage includes checked FP32 orders 22, 40, and upper 56, checked FP64 batches at orders 7, 39, and 64 (batch 65), blocked FP64 order 640, and blocked FP32 upper order 640. |
| `torch.cholesky_inverse` | SAFE (concurrent), ROCm R9700; UNVERIFIED on CUDA | GPTQ `gptqmodel/quantization/gptq.py:1865` (`out=` form), `:1868`; QQQ `gptqmodel/quantization/qqq.py:823`; VPTQ `gptqmodel/quantization/vptq.py:658`; TT block-float `gptqmodel/utils/tt_blockfloat_quant.py:618` | Same #4207 probe. The `out=` form reuses the factor buffer, so do not read the factor afterwards. CUDA UNVERIFIED. |
| `torch.backends.cuda.preferred_blas_library` (process-global getter/setter) | SAFE (serialized) through `quant_blas_backend`; UNVERIFIED if the setter is called outside it | Guard `gptqmodel/utils/rocm.py:267-277` (getter) and `:309-431` (`quant_blas_backend`); callers `gptqmodel/quantization/gptq.py:971`, `:983`, `:1821`, `gptqmodel/models/base.py:1966`, `:2260` | The setter is process-global, so `quant_blas_backend` holds `_QUANT_BLAS_GUARD_COND` (an `RLock`, `rocm.py:290-291`) and reference-counts `_QUANT_BLAS_GUARD_DEPTH`: same-target scopes share the pin and only the last exit restores it (`rocm.py:374-431`); scopes that need different targets wait instead of flipping the backend under a running GEMM (`rocm.py:354-372`). `tests/test_concurrency_guards.py:57` runs two threads and asserts the first exit does not restore. This is serialization, not a thread-safe setter: never call `torch.backends.cuda.preferred_blas_library(...)` directly from a worker; enter `quant_blas_backend`. The guard is a no-op on non-ROCm hosts or when the API is absent (`rocm.py:340-348`). No GIL=0 probe was run for this row; the status is by construction plus the CPU unit test. |

## Host thread-pool control (threadpoolctl)

| API | Result | Where we use it | Notes / workaround |
|---|---|---|---|
| `threadpoolctl.threadpool_limits` | UNVERIFIED under GIL=0; CAUTION (not reference-counted) | `gptqmodel/nn_modules/qlinear/__init__.py:2391` (`pack_original`); `gptqmodel/utils/bitblas.py:115` (`convert_to_bitblas`); `gptqmodel/quantization/rco.py:295`, `:300` (`_budget_dp`, raw `threadpoolctl` import) | `_ThreadpoolLimiter.__init__` snapshots the current limit and applies the new one; `__exit__` restores that snapshot, so overlapping scopes on different threads can restore each other's limit (issue #4207). `gptqmodel.utils.safe.THREADPOOLCTL` wraps the callable in a shared `threading.Lock` (`gptqmodel/utils/safe.py:49-52`), which serializes construction but not the `with` body or `__exit__`; `rco.py:295` imports the raw module. `tests/test_threadpoolctl.py:50` checks the effective count inside eight device-pool workers but does not overlap two live scopes. Worker-thread uses were removed and left commented at `gptqmodel/utils/threadx.py:613` and `gptqmodel/utils/model.py:1029`, `:1122`, `:1265`. This audit found no `threadpool_limits` call in a finaliser (`__del__`/`atexit`/`weakref.finalize`); the issue's finaliser-thread claim is UNVERIFIED. Do not overlap scopes from workers; if a scope is needed, hold an external process-wide lock around the whole `with` block. |

## Manual findings

### Stream-owned linear metadata must be rebuilt after a module copy

An asynchronously built OWQ unpack plan or RPTQ column index is ready on
its builder stream. Reusing it on another stream without an event can read
unfinished data. Both layers keep a single stream-owned entry and rebuild
the device tensors when the caller switches streams. Their copy state drops
the cache so forward replicas never copy pending tensors or a stream object.
The stream tests in `test_owq_linear.py` and `test_rptq.py` check warm reuse,
rebuild on a second stream, and an independent replica forward.

### 1. `torch._C._broadcast_coalesced` hangs and tears on BOTH backends (2026-11-02)

Confirmed broken on both vendors under `PYTHON_GIL=0`; do not treat this as a
ROCm-only bug.

**ROCm: 4x Radeon AI PRO R9700**, torch `2.16.0.dev20261025+rocm10.1`, Python
3.14.10t.

- Worker threads blocked inside `torch/nn/parallel/comm.py:67`
  (`broadcast_coalesced`) and never returned. The process spun at roughly 200%
  CPU and had to be killed after 224 s; `faulthandler` captured the stack in the
  C call.
- A separate run returned a replica with 1048567 of 1048576 elements wrong, so
  the failure is silent corruption, not only a hang.
- Frequency: an isolated `broadcast_coalesced` probe passed 8/8, but the
  realistic pattern (module leaves plus two 1024x1024 inputs plus
  `mem_get_info` per thread) failed in **6 of 6 trials**: 4 hangs (killed after
  60 s) and 2 torn copies. A later 4-trial rerun gave 1 pass, 2 torn copies and
  1 SIGSEGV, so the failure mode is broader than hang/tear.

**NVIDIA: 2x RTX 4090**, torch `2.16.0.dev+cu130`, Python 3.14.10t.

- The same realistic pattern returned **torn copies in 6 of 6 trials**; a
  10-trial rerun gave **8 torn copies + 2 hangs**. No clean run in either set.
- Payload size matters: a probe with two 8192-element tensors passed 8/8, while
  a 1024x1024 (4 MiB) variant tore 7/8 and hung once. Small inputs can pass and
  still be unsafe at production sizes.

Fix: `gptqmodel.utils.p2p.peer_copy_batch` issues
`cudaMemcpyPeerAsync`/`hipMemcpyPeerAsync` through `ctypes` (GIL released) on
the destination stream, after joining the source stream with an event. It is
covered by `tests/test_p2p_copy_utils.py` (8 concurrent threads, on 2x RTX 4090
and on 4x R9700 with the GIL disabled) and by an end-to-end two-GPU quantize ->
save -> reload -> generate smoke run on both hosts.

### 2. `torch.cuda.comm.reduce_add` hangs and segfaults

The probe died with SIGSEGV (`exit -11`) under 8 concurrent threads on ROCm. On
NVIDIA it hung in 2 of 3 trials, with the stack inside
`torch/nn/parallel/comm.py:111` -> `torch/cuda/nccl.py:121` (`nccl.reduce`); a
2-thread x 2-task control hung the same way, so this is the collective path, not
the payload shape. Do not reduce cross-device tensors with `comm.reduce_add`;
add partials explicitly into a destination buffer on the destination stream.

### 3. HIP sticky error 704 after enabling peer access

`hipDeviceEnablePeerAccess` returns 704 (`peer access is already enabled`) when
a pair was enabled earlier, and leaves that code as the calling thread's last
error. The next unrelated PyTorch call then raises
`RuntimeError: peer access is already enabled`. Always drain the code with
`hipGetLastError`/`cudaGetLastError` after a probe
(`gptqmodel.utils.p2p._clear_last_error_for_backend`), including on the
failure path of the verification copy.

### 4. Triton `nanobind: leaked N instances` at interpreter exit

Printed during shutdown on GIL=0 builds. It comes from Triton's bindings, not
from GPT-QModel, and does not affect results. Do not treat it as a test
failure, and do not suppress it globally; it is a useful signal if it starts
appearing mid-run.

### 5. HIP peer copies bind to the *current* device's context

`hipMemcpyPeerAsync` associates the stream argument with the calling thread's
current device context, not with the device that owns the stream. Issuing the
copy while the source device was current put the work on the source device's
queue, so the destination stream -- and `Tensor.cpu()` -- never waited for it.

Measured on 4x Radeon AI PRO R9700, torch `2.16.0.dev20261025+rocm10.1`,
`PYTHON_GIL=0`: a `p2p_move_nested` of
`{ids: 32 KiB int64, hidden: 4 x 256 KiB f32}` read back an all-zero `ids`
**24 of 24 single-threaded trials**, while the four `hidden` tensors were
correct. Only `torch.cuda.synchronize(source)` or a full `synchronize()` made
the values appear; `synchronize(destination)` did not, which pinned the copy to
the source queue. The same shape returned torn `ids` in a concurrent
8-thread x 24-task run, failing 3 of 3 processes.

Fix: `peer_copy_batch` wraps the stream lookup, the event join and the copy
loop in `with torch.cuda.device(target_device)`. Re-measured after the fix:
24/24 concurrent tasks byte-exact in 3 of 3 processes, and no synchronize is
needed before a read on the destination device.

CUDA (2x RTX 4090, torch `2.16.0.dev+cu130`, `PYTHON_GIL=0`) ordered the copy
correctly even without the device scope, so the defect is HIP-specific. Keep
the scope on both backends: it is what makes the ordering guarantee explicit
rather than incidental.

Regression test:
`tests/test_p2p_copy_utils.py::test_p2p_move_nested_is_ordered_on_destination_stream`
(fails on the pre-fix code, passes after).

### 6. Pre-enabling peer access bypasses native allocator metadata

`hipDeviceEnablePeerAccess` against a native allocator running
`expandable_segments` grants access only to the segments that exist at that
moment. Segments reserved afterwards stay unreachable: the copy returns 0 and
moves nothing. Measured with two ROCm devices (gfx1201, ROCm 10.1, 4 MiB
payload, peer access pre-enabled with ctypes, source buffer allocated first):
`Tensor.copy_` copied nothing in 40 of 80 rounds (3 of 3 processes).

PyTorch grants access per segment from its own copy path
(`ExpandableSegment::addPeer` → `hipMemSetAccess`). Letting PyTorch own
enablement copied **80 of 80 rounds byte-exactly in 3 of 3 processes** with the
same `expandable_segments:True` setting, and the direct link stayed at 28.7 GB/s
against 22.7 GB/s for ordered host staging. So the fix is to stop pre-enabling,
not to abandon P2P — this is the default ROCm configuration.

The raw `hipMemcpyPeerAsync` call is still withheld there, because it is the
call measured to return success without moving bytes on that allocator. Probe
correctness and timing both go through `_copy_payloads_like_movers`, which
selects `Tensor.copy_` whenever the raw enqueue is withheld, so the probe
measures the path the movers use.

The same native-allocator rule is needed on CUDA. With manual runtime peer
enablement, a bidirectional mover test using distinct source/destination streams
and eight free-threaded workers intermittently raised `CUDA_ERROR_INVALID_VALUE`
for an inaccessible VMM operand. It failed once in the combined regression run
and again in an independent repeat. A control delegating enablement and
withholding raw copies passed three independent processes. `_enable_one` now
uses `_pytorch_owns_peer_enablement` before either vendor's runtime enablement
call, and `_raw_peer_copy_unsafe` withholds raw copies on native
allocators for both hardware families.

Allocator metadata must come from the active backend, not just the last parsed
setting. A real rejected `_accelerator_setAllocatorSettings` backend change left
`backend:cudaMallocAsync` as the parsed string while the live backend was still
`native`. `_allocator_is_native` trusts only the live backend. Native allocators
always delegate to PyTorch, independently of the parsed settings string.

A follow-up regression retained VMM tensors while changing allocator settings.
A partial or empty update omitted `expandable_segments` from the reported string
while the live setting remained true. Explicitly disabling expandable segments
left existing VMM allocations alive. A rejected update likewise could not prove
those allocations safe for raw copies. The four ownership assertions failed at
`f9707a0eb`; the corrected regression passes all four cases on CUDA and ROCm. `_pytorch_owns_peer_enablement` now delegates every native allocator
and unknown backend, so settings changes never reauthorize raw copies. This also
protects segments created after a later enablement of expandable allocation.

A non-native ROCm backend (`cudaMallocAsync`) is different: `Tensor.copy_` returned
mismatched bytes, and so did a plain same-device copy, so that configuration
fails closed and stages through pinned host memory
(`PeerStatus.reason_code == REASON_ROCM_VMM`).

Regression tests: `tests/test_p2p.py` covers the allocator classification, the
delegation, the withheld raw path, the probe path selection, both warning
wordings, and the mixed-batch ordering.

### 7. The P2P allocator guard must be thread-safe metadata

Cross-device raw-copy attempts and `enable_peer_access` consult the allocator
guards, so they run on free-threaded workers on both CUDA and ROCm. The guards
only read the active backend (`torch.cuda.get_allocator_backend`) and the P2P
config. They never issue the raw peer copies they suppress. The settings-string
reader (`torch._C._accelerator_getAllocatorSettings`) has been removed from the
threaded path because it cannot describe the lifecycle of existing allocations.

| API | Result | Where we use it | Notes / workaround |
|---|---|---|---|
| `gptqmodel.p2p.allocator_guard` (`_allocator_is_native`, `_raw_peer_copy_unsafe`, `_rocm_peer_link_unusable`, `_pytorch_owns_peer_enablement`, `_rocm_nested_peer_disabled`) | SAFE (concurrent), metadata only | raw-copy attempts, `enable_peer_access` and `_enable_one` | The probe now reads metadata on both CUDA and ROCm, including the explicit nested-copy policy. It compares all four guard verdicts across 8 threads x 4 iterations. It never issues a peer copy or pre-enables runtime peer access. On 2026-11-13, after removing settings-string authorization, the updated probe passed 3/3 independent processes on each of CUDA and ROCm with `PYTHON_GIL=0`. The mover fallback test separately passed 3/3 independent processes per backend, each with 8 workers and 32 bidirectional tasks on per-thread streams. Native raw copies are now withheld even with expandable segments disabled; the nested-copy opt-in cannot override this guard. |
| `gptqmodel.utils.p2p` policy snapshot + status cache (`_policy_snapshot`, `_publish_status`, `_STATUS_CACHE`) | SAFE (concurrent) | `configure_p2p`, `enable_peer_access`, `_cached_status_for`, `clear_p2p_cache` | `_CONFIG_LOCK` is an `RLock` guarding the active policy, the monotonic `_POLICY_GENERATION`, and `_STATUS_CACHE`. A verdict is bound to the generation it measured under: the cache key starts with that generation, and a probe that finishes after a concurrent `configure_p2p` is returned to its own caller but not published. `configure_p2p` publishes the new policy and clears the cache in one critical section, so a late writer cannot reinsert an entry the clear removed. Regression: `tests/test_p2p.py::test_policy_change_during_a_probe_does_not_cache_a_stale_verdict` parks a probe inside the bandwidth measurement, installs a stricter `min_gbps` from another thread, and asserts the next call re-probes to `degraded` instead of reusing the stale `enabled` object. Passed 5/5 under `PYTHON_GIL=0` (`sys._is_gil_enabled() is False`) on 2026-11-14. |

### 8. DeviceThreadPool task failures propagate through futures

`_DeviceWorker._run` used to call `os._exit(1)` after setting a task
exception on its future. That bypassed every `finally`, `atexit` handler,
checkpoint signal restore, and caller `try/except`; whether the main thread
observed the future first was a race. Warmup failures took the same path, and
`_SyncWorker.submit` already only set the exception. Both paths now record the
exception on the pending future and keep the worker alive. The shared
`_WorkerWarmupState` caches a warmup failure, so later tasks on that worker
report the same exception instead of hanging.

`LoopProcessor.log_save_async` is fire-and-forget, so it now attaches a
done-callback that logs a failed write instead of silently dropping it.

Regression: `tests/test_threadx_error_propagation.py` runs a free-threaded
subprocess that fails a normal task and a warmup, asserts both futures raise,
asserts a later task still succeeds, and asserts an `atexit` marker was written.
It fails on the pre-fix code because the subprocess exits 1 before the marker.

### 9. Triton autotuner `nargs` is thread-local

`Autotuner.run` and `CustomizedTritonAutoTuner.run` used to write the current
call's argument mapping to `self.nargs` on the shared kernel object. A second
thread running the same kernel overwrote it while the first thread was still
inside `_bench`, `prune_configs`, `pre_hook`, `reset_to_zero`, or
`restore_value`, so a cold-key benchmark could run against another thread's
tensors. `best_config` was shared the same way.

GPT-QModel no longer patches Triton's own `Autotuner` (its kernels never use
`triton.autotune`). The GPTQ GGUF autotuner passes `nargs`
explicitly to `_bench`/`prune_configs`, keeps a thread-local `nargs` property,
and guards its cache check-then-set with `_cache_lock`.

Regression: `tests/test_triton_autotuner_concurrency.py` parks one thread in a
fake `_bench`, starts a second thread on the same kernel, and asserts the first
thread still observes its own `nargs`. Both tests fail on the pre-fix code and
pass with `PYTHON_GIL=0` (`sys._is_gil_enabled() is False`).

### 10. Triton JIT compilation is serialized process-wide

`TritonPatch` used to patch only the autotuner. With an empty
`TRITON_CACHE_DIR` and `PYTHON_GIL=0`, several threads missing the same kernel
cache entry entered libtriton's compiler together. libtriton is not
free-thread safe: the process died with
`Critical nanobind error: inst_dealloc(...): attempted to delete an unknown
instance` and exit code 134 (SIGABRT). On ROCm gfx1201, 24 threads launching
`awq_gemm_kernel` aborted 4/4 cold runs; the same shape aborted 4/4 at 32
threads. GIL=1 and warm-cache GIL=0 runs were clean.

GPT-QModel's `triton_jit.jit` creates a package-owned `JITFunction`
subclass. On a cache miss, its `_do_compile` takes `_TRITON_COMPILE_LOCK` and
rechecks the per-device kernel cache before compiling. The lock collapses
same-key misses and serializes different keys across GPT-QModel kernels.
Steady-state launches keep using the cached specialization. The MACaQ Triton
kernels use this same compile path.

In [#9300](https://github.com/ModelCloud/GPTQModel/issues/9300), the ordinary
OUTPUT requantization case stopped during a cold GPTQ GEMM compile in a
decoder worker before final-norm replay. The failure occurred while the
serialized path was active, both on base `694f9acd6` and with the
[#9293](https://github.com/ModelCloud/GPTQModel/pull/9293) fix. The smaller
cold vector and packed GPTQ GEMM probes passed on the tested main- and
worker-thread paths. The full run's additional trigger remains unknown.
After warming the compiler cache, all five selected endpoint tests passed
on two RTX 4090s with the GIL confirmed disabled after imports and after
the tests.

Regression: `tests/test_awq_triton_cold_jit.py` runs a `PYTHON_GIL=0` child
with an empty `TRITON_CACHE_DIR` and 24 concurrent `generate()` calls, twice,
and asserts exit 0. `tests/test_triton_jit_compile.py` pins single-flight for one
key and serialization across distinct keys. The lock now lives on GPT-QModel's
own `JITFunction` subclass (`gptqmodel.utils.triton_jit.jit`); Triton is never
patched, and the global autotuner patch was dropped because GPT-QModel kernels
use the package-owned `CustomizedTritonAutoTuner`.

### 11. transformers model construction mutates the process-global default dtype

`transformers`' `from_pretrained` saves, sets and restores
`torch.set_default_dtype` and builds parameters through the meta-device and
no-init contexts. Those are process-global, not thread-local. Two dense
`GPTQModel.load()` calls in different threads interleaved them: on an R9700
with Python 3.14.10t, Qwen2.5-0.5B and Qwen3-0.6B at `dtype=float16` came back
with mixed fp16/fp32 parameters (252 fp16 / 38 fp32 in the first round), a meta
`lm_head.weight`, untied embeddings and `torch.get_default_dtype()` stuck at
fp16. Measured 6/6 corrupted rounds at `PYTHON_GIL=0` and 5/6 with the GIL on;
the same loads serially were clean.

`ModelLoader.from_pretrained` and `from_quantized` now hold `_MODEL_LOAD_LOCK`
(an `RLock`) for the whole construction, and `assert_loaded_model_state`
rejects a mixed-dtype, meta or stuck-default-dtype result. Do not call
`torch.set_default_dtype` from a worker that can overlap a model load.

Regression: `tests/test_concurrent_load.py` (two threads, six rounds, both GIL
modes) and `tests/test_load_state_assertions.py`.

### 12. ggml-cuda entry is serialized process-wide (#4378)

`_GGMLBridge.cuda_backend_lock` handed out one `RLock` per CUDA device, and
`GGUFCudaKernel.forward` held it across the ggml-cuda graph compute. ggml-cuda
keeps cuBLAS handles and memory pools in process-global state, so forwards on
cuda:0 and cuda:1 could be inside it together. On 2x RTX 4090 at `def6e61`
with `PYTHON_GIL=0`, 4 threads x 200 forwards aborted 5 of 20 runs with
`CUDA error: an internal operation failed ... cublasGemmEx` on device 1.
Monkeypatching the lock to a single process-wide `RLock` gave 0 of 20 aborts.

`cuda_backend_lock` now returns one re-entrant process-wide lock; the
per-device backend-handle map (`_cuda_backends`) is unchanged. Single-thread
latency is unchanged (~57 µs/call) because a forward already took one lock.

Regression: `tests/test_gguf_cuda_process_lock_4378.py` drives the real lock
through a mocked bridge, since CPU CI has no ggml CUDA extension. It asserts
that cuda:0 and cuda:1 share one lock object and that concurrent forwards and
lock entries on two devices never overlap inside the backend critical section.
All three tests fail on the pre-fix code (`max_active == 2`) and pass after the
fix.

### 13. TurboQuant cache objects are single-threaded owners (2026-12-01)

The TurboQuant KV cache's PyTorch primitives are stateless and qualified
concurrent: `torch.bucketize`, the bitwise shift packers, the
`cumulative_trapezoid`/`trapezoid`/`searchsorted` codebook solver, and the
Hadamard butterfly passed three independent processes per backend with
`PYTHON_GIL=0`, 8 threads x 4 iterations each.

The cache object is not a shared primitive. `TurboQuantLayer` owns a mutable
`_chunks` list, `_seq_len`, and prepared codebook/sign tensors, and
`TurboQuantDynamicCache` owns those layers. A cache must belong to one
generation stream; do not call `update`/`materialize` on the same cache from
two threads. The probe creates one cache per worker, which is the supported
pattern. This is the same ownership rule as the dense `DynamicCache`.

### 14. Per-layer TorchLinear compile is unsafe under free-threading (2026-12-31)

`TorchLinear.optimize()` installed one `torch.compile` wrapper per layer around
the single shared `_decode_248_weight` code object. Under `PYTHON_GIL=0`, a
sequence of three small quantized models exited 139 (SIGSEGV) while entering a
warm compiled decode in a dispatch worker thread. The native stack reached
`dynamo_eval_custom_code`. Skipping the per-layer wrapper removed the crash;
sharing one wrapper between the layers did not.

`TorchLinear.optimize()` now leaves the eager decoder in place while
`has_gil_disabled()` is true. A GIL-enabled process keeps the compiled path,
and an explicit model-level `optimize()` still compiles the model forward.
Regression: `tests/test_torchlinear_free_threaded_compile_12037.py` pins both
the skip and the GIL-enabled compile; the paged-dispatch sequence in
`tests/test_checkpoint_interop_4053.py` covers the original crash trigger.

## Adding a probe

1. Add the callable to `build_probes()` in `scripts/gil0_api_probe.py`.
2. Run it on a free-threaded build with two or more GPUs:
   `PYTHON_GIL=0 python scripts/gil0_api_probe.py --only <name>`.
3. Repeat it several times. A single PASS is not evidence.
4. Add the row above, with the workaround if the result is not SAFE.

## CI enforcement

The CUDA release and unit-test jobs create an exact CPython `3.14.10t`
environment and set `PYTHON_GIL=0` before build, installation, and testing.
The [CI runtime](docs/ci-runtime.md) verifier checks the free-threaded build and
the GIL state before imports and again after importing Torch, GPT-QModel, Triton,
and the TorchAO NVFP4 helpers. The dedicated `free-threaded` job still exercises
multi-device and thread-ownership paths.

The lane runs bounded concurrency tests: `tests/test_threadx_cpu_locks.py`,
`tests/test_threadx_shutdown.py`, `tests/test_looper_concurrency.py`, and
`tests/test_checkpoint_store.py` on CPU; `tests/test_stream.py` and
`tests/test_thread_pool_exit.py` on one GPU; `tests/test_p2p.py` and
`tests/test_p2p_copy_utils.py` on two GPUs for the P2P and native-kernel
ownership paths. `tests/test_ci_free_threaded_lane.py` pins the workflow wiring
and checks that the gate really fails when the GIL is enabled.

## Where P2P is used

`gptqmodel.utils.p2p.enable_peer_access` / `enable_for_devices` probe and
enable every ordered pair of the GPUs a run actually uses, cache the result
under the policy generation that produced it (a `configure_p2p` from another
thread invalidates every verdict it did not measure), and log one actionable
warning when a pair cannot be enabled (with the
motherboard/BIOS/hardware compatibility wording). `peer_copy_batch` then backs
module replication and per-layer moves, calibration input staging, Hessian
partial reduction, and shared-Hessian adoption. Control it with
`BaseQuantizeConfig.p2p` (or `GPTQModel.load(..., p2p=...)` for inference):
`P2PConfig(mode="off")` skips probing, and `P2PConfig(probe=True)` additionally
measures each directed link. `P2PConfig` is a no-op for CPU-only runs and for
CPU<->CPU transfers: CPU devices are skipped, no warning is emitted, and the
move helpers keep their regular copy path.
