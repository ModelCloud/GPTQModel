# Marlin caller-owned temporary buffers

The GEMM wrapper accepts `c_tmp=None, a_tmp=None` at the end of its original
argument list. Both FP16 and BF16 torch.ops schemas have the same extension.
Absent buffers allocate the bounded capacity described below. Provided buffers
are passed to the CUDA GEMM itself; outputs are still freshly allocated.
Kernel tiles, packing, arithmetic and reduction precision are unchanged.

## Ownership and capacity

`marlin_scratch_sizes(a, M, K, use_fp32_reduce, has_act_order)` returns **element
counts**, not bytes. The query and GEMM use one shared C++ implementation:

* Reduction: `SMs * min(ceil(M / 16) * 16, 64) * effective_thread_n` FP32
  elements. `effective_thread_n` is `128` for `M <= 16` because the only
  instantiated `thread_m_blocks=1` tiles have `thread_n <= 128`, and is
  `max_thread_n` (256) for larger `M`.
* Permutation: `min(M, 2048) * K` elements of the activation dtype.
* An inactive feature, or M=0, needs zero elements for its corresponding buffer.

Here K is the **executed K**, including padding. Python caches query results,
but does not duplicate the CUDA capacity formula. Wide integer arithmetic and
overflow checks protect element/byte calculations and the existing integer
kernel interface.

For activation-order GEMMs (`has_act_order`), the permutation scratch holds
only the rows of one GEMM launch. The launch loop caps each permutation launch
at 2048 rows and reuses the same buffer for every chunk on the calling CUDA
stream. A caller that still supplies the legacy full `M * K` buffer passes
capacity validation; the bounded allocation is only a lower bound.

C++ checks every supplied nonempty scratch for device, dtype, contiguity,
capacity, 16-byte address alignment, and shared storage with every GEMM tensor
argument and the other scratch. Shared storage is conservatively rejected even
when views do not overlap. Invalid supplied buffers produce explicit errors;
they do not silently fall back. Empty inputs retain the existing short circuit.

The original per-layer `workspace` holds reduction locks and is separate from
both scratch buffers. It cannot substitute for either. Its existing ownership
also means ordinary module forwards must not be assumed safe across streams.

## Opt-in eager reuse

```python
from gptqmodel.utils.marlin_scratch import MarlinScratchContext

scratch = MarlinScratchContext("cuda:0", max_cached_bytes=64 << 20)
with scratch:
    output = model(inputs)
    output2 = model(other_inputs)
scratch.clear()
```

A context binds one CUDA device, one stream and one host thread. Sequential
layers share one growing reduction buffer and one activation buffer. It also
owns a separate zero-initialized lock workspace. Dtype changes isolate the
activation buffer. The default **64 MiB total retained-byte limit includes
locks**. Requests that cannot fit use temporary buffers; retained capacity
never grows without the limit. The limit does not bound outputs, allocator
reserved memory or temporarily outstanding allocations during growth/clear.

Capacity hits do not allocate new scratch; growth occurs only when needed.
The default path remains unchanged until the caller explicitly enables reuse,
because a stable latency benefit has not yet been established on a GPU.
No scratch is stored in a module or checkpoint. Reinitialization and new weights
therefore cannot leave a cache tied to old parameters. Device moves require a
context for the target device; scratch is not silently migrated. `clear()`
releases retained ownership while CUDA allocator stream tracking protects
queued asynchronous uses. No per-call device synchronization is introduced.

Reentrant use, a different thread/stream/device, and nested active contexts are
rejected. This release makes **no concurrent-forward support claim**.

## CUDA Graph boundary

The eager context explicitly rejects capture. Its dynamic cache is not a graph
ownership mechanism. Low-level caller-provided scratch may be captured only
when the caller precompiles/warms the extension, allocates sufficient capacity
before capture, and retains exclusive ownership of scratch **and lock
workspace** for the entire graph lifetime. Do not reuse a graph's storage for
another graph or eager execution that can overlap it. The caller must retain
all tensor owners and observe CUDA stream lifetime rules. The graph test uses
ten replays with changing inputs, rather than a single successful capture.

Low-level graph capture and replay are covered by the CUDA tests below.

## Small-M reduction scratch

Marlin's generated kernel inventory has no 256-wide N tile for
`thread_m_blocks=1`: small batches (`M <= 16`) launch `thread_n` 64 or 128.
The capacity helper now applies that ceiling, so default and caller-owned
reduction scratch is half the previous size for decode-sized batches while
the GEMM, launch geometry, and reduction arithmetic are unchanged.

The same helper also caps `thread_n` by the largest instantiated tile width
(64, 128 or 256) that divides the padded output width `N`, because
`is_valid_config` rejects tiles where `N % thread_n != 0`.  A layer with
`N = 320` can launch only the 64-wide tile, so its reduction buffer no longer
reserves 256-wide capacity.  See
[output-width-aware launch scratch](kernel-scratch-lifecycle.md#marlin-launch-scratch-capacity-by-output-width).

Measured on an RTX 4090 (128 SMs, torch 2.15.0+cu132), 4-bit GPTQ/AWQ
`K = N = 4096`, FP16, FP32 reduction on. Peak is the
`torch.cuda.max_memory_allocated` delta for one GEMM call (output plus
reduction scratch). Timing is the median of 9 batched GPU-event rounds
(30-100 calls per round) measured in separate base and changed processes.

| M | Before peak | After peak | Change | Before time | After time |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 2,105,344 B (2.01 MiB) | 1,056,768 B (1.01 MiB) | -1,048,576 B | 0.0098 ms | 0.0097 ms |
| 8 | 2,162,688 B (2.06 MiB) | 1,114,112 B (1.06 MiB) | -1,048,576 B | 0.0097 ms | 0.0094 ms |
| 16 | 2,228,224 B (2.13 MiB) | 1,179,648 B (1.13 MiB) | -1,048,576 B | 0.0117 ms | 0.0095 ms |
| 17 | 4,333,568 B (4.13 MiB) | 4,333,568 B (4.13 MiB) | 0 B | 0.0106 ms | 0.0106 ms |
| 64 | 8,912,896 B (8.50 MiB) | 8,912,896 B (8.50 MiB) | 0 B | 0.0173 ms | 0.0173 ms |

The saved 1,048,576 bytes is exactly the reduction buffer (`128 SMs x 16 rows
x 128 floats x 4 bytes`), halved from 2,097,152 bytes. On an RTX 5090 (sm120,
170 SMs) the same 4-bit GPTQ shape moved M=1 peak from 2,793,472 B to
1,400,832 B (-1,392,640 B), while M=17 (5,709,824 B) and M=64 (11,665,408 B)
were unchanged. `M = 17` keeps the 256-wide capacity because
`thread_m_blocks=2` kernels do instantiate the 256-wide tile. The regression is pinned by
`tests/kernels/test_marlin_small_m_scratch.py` and the shared C++ sizing helper
is checked by `tests/test_marlin_scratch_capacity.py`.

## Bounded activation-order permutation scratch

The activation-order path previously permuted the entire `M x K` activation
into `a_tmp` before entering the split-M GEMM loop, so the buffer grew with
batch size. It now permutes each launch's `prob_m_split` rows (at most 2048)
inside the loop and reuses one `min(M, 2048) * K` buffer on the same CUDA
stream. Arithmetic and launch ordering per row are unchanged, so outputs are
bitwise identical to the legacy full-batch permutation.

On an idle RTX 4090 (SM 8.9, torch 2.15.0+cu132), 4-bit activation-order GPTQ
with group size 32 and FP32 reduction, FP16 peak delta and latency were:

| Layer (N x K) | M | Peak before | Peak after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096 x 4096 | 1 | 1.02 MiB | 1.02 MiB | 0.0130 ms | 0.0131 ms |
| 4096 x 4096 | 2048 | 40.00 MiB | 40.00 MiB | 0.9084 ms | 0.9081 ms |
| 4096 x 4096 | 4096 | 72.00 MiB | 56.00 MiB | 1.8369 ms | 1.8304 ms |
| 4096 x 4096 | 8192 | 136.00 MiB | 88.00 MiB | 3.4149 ms | 3.4056 ms |
| 11008 x 4096 | 2048 | 67.00 MiB | 67.00 MiB | 2.2624 ms | 2.2533 ms |
| 11008 x 4096 | 8192 | 244.00 MiB | 196.00 MiB | 9.0722 ms | 9.0528 ms |
| 4096 x 14336 | 4096 | 152.00 MiB | 96.00 MiB | 5.8800 ms | 5.8672 ms |

Every FP16 row is within its 3.0%-3.4% measured noise floor. BF16 shares the
memory savings with ratios 0.998-1.012 inside 3.0%-4.1% noise, and RTX 5090
FP16 repeats the matrix with ratios 0.991-1.007 inside 3.0%-3.1% noise. The
full flow, contract and red/green evidence are in
[Marlin activation-order permutation scratch](kernel-scratch-lifecycle.md#marlin-activation-order-permutation-scratch).

The launch cap itself depends on the output width: `marlin_mm` halves
`max_par` to 16 when `N > 4096`, so each permutation launch carries at most
`16 * 64 = 1024` rows.  The capacity query now mirrors that split, reducing
`a_tmp` from `min(M, 2048) * K` to `min(M, 1024) * K` for wide output layers.
At `K = 4096`, `M = 2048` this halves the permutation buffer from 16 MiB to
8 MiB; at `K = 8192` it halves 32 MiB to 16 MiB.  `N <= 4096` keeps the
2048-row cap, and explicit caller-owned full-size buffers remain valid because
capacity validation is a lower bound.

## Output-width-aware launch scratch

`gptq_marlin_gemm` and `MarlinScratchContext` pass `size_n` into
`marlin_scratch_sizes`; the native `marlin_scratch_sizes` op accepts it with a
`size_n=4096` schema default, so five-argument callers keep the legacy
conservative capacity.  Both the default C++ allocation and the Python scratch
context use the tighter bounds:

* `c_tmp`: `SMs * min(ceil(M/16) * 16, 64) * min(M <= 16 ? 128 : 256,
  feasible_thread_n(N))`, where `feasible_thread_n(N)` is 256, 128 or 64
  according to divisibility of `N`; a width divisible by none of them keeps
  the conservative `max_thread_n`.
* `a_tmp`: `min(M, 2048) * K` when `N <= 4096`, and `min(M, 1024) * K` when
  `N > 4096`, only when activation order is enabled.

On an idle RTX 4090 (GPU 3, shared host, torch 2.15.0+cu132), against a
same-commit baseline tree with only this change reverted, the alternating
subprocess benchmark in `scripts/bench_marlin_permute_scratch.py` measured
(8 rounds x 30 calls, 3.0% noise floor, FP16):

| Layer (K x N) | M | Scratch before | Scratch after | Latency before | Latency after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096 x 4096 | 1 | 1.01 MiB | 1.01 MiB | 0.0126 ms | 0.0126 ms |
| 4096 x 4096 | 2048 | 24.00 MiB | 24.00 MiB | 0.9075 ms | 0.9102 ms |
| 4096 x 320 | 1 | 1.01 MiB | 0.51 MiB | 0.0133 ms | 0.0135 ms |
| 4096 x 320 | 64 | 8.50 MiB | 2.50 MiB | 0.0382 ms | 0.0385 ms |
| 4096 x 11008 | 2048 | 24.00 MiB | 16.00 MiB | 2.2509 ms | 2.2515 ms |
| 8192 x 11008 | 2048 | 40.00 MiB | 24.00 MiB | 4.4160 ms | 4.4172 ms |

Every row stays within the measured noise floor.  BF16 repeats the same
scratch reduction with latency ratios 0.996-1.000 within 3.0% noise.  The
full diagrams, kernel contract and red/green evidence are in
[Marlin launch scratch capacity by output width](kernel-scratch-lifecycle.md#marlin-launch-scratch-capacity-by-output-width).

## Why not allocate scratch per layer?

Illustrative costs, not measurements: with 132 SMs, maximum reduction scratch
is **8.25 MiB** when `N` admits the 256-wide tile (`4.12 MiB` when it admits
only 64-wide tiles, and half those values for `M <= 16`). At M=4096 and
K=28672, FP16/BF16 permutation scratch was **112 MiB** before the 2048-row cap
and is now **56 MiB** for `N <= 4096` or **28 MiB** for `N > 4096` (and 16 or
8 MiB for K=4096 at M=8192 instead of 64 MiB). Batches at or below the
applicable cap keep their existing size.

For an illustrative 80-layer model with seven projections per layer, six with
K=8192 and one with K=28672, permanent M=4096 scratch for every projection
would have consumed about **52.01 GiB** (4.51 GiB reduction plus 47.50 GiB
permutation) before this cap; the capped permutation share is **23.75 GiB**
for `N <= 4096` and **11.88 GiB** for `N > 4096` (about 16.39 GiB total for
the latter). This excludes weights, outputs, locks and allocator
overhead. Shared bounded execution-context reuse avoids that per-projection
commitment; large requests may still temporarily allocate beyond 64 MiB.

The context's device must be the current CUDA device at entry. For a different
device, enter `torch.cuda.device(target_device)` before entering its scratch
context. Affinity remains fixed across repeated entries into the same context.

## Reproduction and measurement

```bash
python -m pytest -q tests/test_marlin_jit.py tests/test_marlin_permute.py \
    tests/test_marlin_scratch_capacity.py tests/test_marlin_scratch_interface.py \
    tests/test_marlin_scratch_context.py tests/test_marlin_scratch_regressions.py \
    tests/test_marlin_scratch_benchmark.py tests/test_marlin_scratch_cuda.py \
    tests/kernels/test_marlin_small_m_scratch.py \
    tests/kernels/test_marlin_permute_scratch.py
python scripts/benchmark_marlin_scratch.py --list-cases
python scripts/benchmark_marlin_scratch.py --graph --output /tmp/marlin-scratch-ab
CUDA_VISIBLE_DEVICES=0 python scripts/bench_marlin_permute_scratch.py \
    --baseline-root ../marlin_base --dtype fp16
```

The default matrix has 198 cases: FP16/BF16; GPTQ with/without act-order and AWQ
4-bit without act-order; M=1,8,16,17,32,64,128,512,2048; square, narrow output,
long K and padded shapes. Padded act-order is excluded because the existing
Marlin layer does not support it. FP32 reduction is on throughout the performance
matrix. Correctness tests additionally cover reduction off, GPTQ 8-bit and
aligned AWQ 8-bit. Padded AWQ 8-bit remains unsupported by the existing layer.

Each case uses the same layer, weights, inputs, kernel dispatch, dtype and
precision. An independent dense reference checks logical codes/group IDs before
packing. Randomized paired rounds record raw and median eager results:

* CPU enqueue cost measured without waiting inside the timed submission loop.
* Full forward wall time including completion of queued GPU work.
* GPU event span, separately from profiler-summed kernel execution time.
* Allocator allocation requests/bytes from allocator history and actual driver
  allocation events from a Chrome profiler trace. `aten::empty` counts are
  included as an auxiliary observation, never interpreted as cudaMalloc counts.
* Peak/process resident bytes and retained context bytes released by clear.
* First allocation and growth costs, excluding extension compilation.
* Optional sequential graph replay using exclusively owned explicit scratch.

Graph capture already provides stable allocation addresses for the legacy
temporary path. Replay speedup must be measured; eager allocation savings do not
predict graph replay speedup. Context entry is outside the repeated timed loop,
matching a context around sequential model execution.

The benchmark writes `results.json`, source revision/hash/diff provenance and
per-case profiler traces. Missing CUDA produces one explicit `not_run` record
per case. Failures remain failures. All performance results in the accompanying
CPU-only run are `not_run`; there is no measured speedup to report.

## Validation record (2026-09-17)

The initial acceptance run produced **88 passed, 87 skipped** in 10.45 seconds
with Torch 2.13.0+cu130 and no available CUDA device. Skips are GPU tests. The
capacity test compiles and executes the actual shared C++ helper, including
counts greater than 32 bits and overflow failures. CPU tests verify dispatch,
schemas, actual padded dimensions, allocator hits/growth, retained-byte bounds,
partial fallback, clear, dtype changes, loader/backend exceptions and affinity.

Both dispatch `.cpp` files passed g++ syntax checks. The actual GEMM host body
and capacity query also passed a syntax check with kernel symbols declared as
stubs; this is explicitly separate from CUDA tile compilation. Launcher CUDA
translation units compiled with nvcc for SM80 using the current Torch C++11
ABI setting (`_GLIBCXX_USE_CXX11_ABI=1`). Full generated tile compilation, linked
extension loading, GPU numerical tests and graph replay were not performed.

A pre-change run of `tests/test_marlin_import_min.py` failed because that test
unconditionally loads CUDA despite CUDA being unavailable. This existing
environment-dependent failure is excluded from the combined CPU acceptance
command; the test has not been modified.

[marlin_scratch_validation.json](marlin_scratch_validation.json) contains the
test/compile record and all **198 individual A/B case statuses**, including
source revision and hashes. Every performance case is `not_run` because CUDA
is unavailable. Profiler/allocator reductions and latency improvements remain
unmeasured, so reuse remains opt-in.

## Validation record (2026-12-31)

The bounded permutation scratch was validated on an idle RTX 4090 (SM 8.9)
and RTX 5090 (SM 12.0), torch 2.15.0+cu132, against base `66505e16d` in a
separate checkout. The new `tests/kernels/test_marlin_permute_scratch.py` and
updated `tests/test_marlin_scratch_capacity.py` pass (19 passed) on FP16 and
BF16. The targeted Marlin family run reports 137 passed with two visible CUDA
devices, including the wrong-device validation. On the unmodified base the
new peak test fails at `33,560,576 <= 25,170,016` bytes and the capacity
checks fail at the 2048-row cap, so the tests detect the old full-batch
scratch.

The 4-bit activation-order benchmark above covers FP16 and BF16 from `M=1` to
`M=8192` on the RTX 4090, and FP16 on the RTX 5090; all rows stay within the
measured noise floor. The benchmark and tests are in
`scripts/bench_marlin_permute_scratch.py`,
`tests/kernels/test_marlin_permute_scratch.py` and
`tests/test_marlin_scratch_capacity.py`.
