<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

## Failure, cancellation, and retry after partial progress

For a retryable prefill, test the entire public call. Shorten and lengthen
one aligned input at a time. For windowed state, start one token before a flush,
let the first token cross it, and fail a later token with valid input shapes.
Compare the packed checkpoint, pending records and counters with their pre-call
values, then retry the whole prompt against an uninterrupted reference.

Inject failures before mutation, **after a completed mutating block**, and at
publication/cleanup boundaries relevant to the change. Assert the injection
fired. For Hessian/error-feedback retries use correlated inputs, a non-diagonal
Hessian (positive definite after damping), multiple blocks, nontrivial activation
order, and dead columns/static groups when applicable; confirm off-block updates are
nonzero. A diagonal Hessian plus failure at the first allocation cannot expose
reusing a partly updated weight.

Compare retry results and discrete quantization outputs with an independent
fresh run under the numerical skill's rules. Check all coupled state follows
the retry device: weights, Hessians, permutations, group quantizers, and scales.
Test a non-memory exception separately: it must propagate, not trigger an OOM
fallback. Bound retries, require monotonic progress (for example shrinking the
effective batch), and reset retry state between top-level calls.

**GPTQ capture and reduction.** Start with a live sum. After one chunk
contributes, refuse a CUDA allocation before the
[next product](../../../../tests/test_hessian_chunk_retry.py). Check that
CPU recovery resumes at the first unwritten row and credits the original
source device once. Use nonuniform row weights and an outlier so computing
the cap on the suffix changes the result. Compare with an independent
whole-batch sum. Separately, for plain GPTQ without GSQ, fail a
[partial transfer](../../../../tests/test_hessian_allocation_recovery.py)
after one successful addition. Check the final CPU matrix includes each
partial once with the full row count and correct normalization.

Then raise after a real in-place product has updated the live sum but
before its rows are counted. An allocation error message alone cannot
prove that the write never started. Require the failed capture to reject
further appends, snapshots and finalization, including through a follower
sharing the same state.

For numerical solver fallback, inject factorization failure, nonfinite spectrum,
iterate and final loss separately. Compare the returned weight/grid metadata
with an independent fresh fallback and assert the recorded reason and completed
iteration count. Exercise a fallback that also fails and an unrelated error.
For adaptive schedules, assert the fixture's condition number crosses each
threshold and the chosen schedule reaches a later iteration. Check diagnostics
through the public quantization result as well as on the solver object.

If a solver can delegate to its parent when calibration statistics are absent,
install the variant's statistics and inject the fault inside its own block
update. Pair a configured recovery with the same fault and recovery disabled.
Exercise missing statistics separately through the public entry point. A G2PTQ
fixture that always delegates can pass without ever running grouped compensation.

After cancellation/error, assert hook removal, weight/device restoration,
released temporary references, completed/failed futures, and the absence of
partially published artifacts as applicable. Then run an ordinary forward or
same-key retry: checking an empty hook/cache dictionary alone misses unusable
models and waiters that remain blocked.

For the [cancelled-run contract](../../../../docs/cancelled-run-contract.md), test
both calibrated (e.g. GPTQ) and weight-only (e.g. RTN) loops when the guarantee
is shared. Leave one layer completed, one in flight, and one unreached; inject
a one-shot fault at the changed phase, including the final restore if affected.
Assert the original error, then forward in **ordinary grad mode**: an
inference-mode probe can hide unrepaired tensors. Check the three layers'
placement or live offload backing, not a blanket “no meta tensors” rule. A
runnable model is required; re-quantizing that partially processed model is not.

## KV cache rollback

For each supported cache kind, run the public forward with a package cache
and, in parity tests, an actual Transformers cache. A model-created cache
alone can hide a concrete type check that rejects the caller's cache. Cover
an empty lazy factory and a populated prefix. For a rejected layer subclass
or unsupported cache kind, prove rejection precedes the first write.

Fail after observing a layer advance. For a loss or output conversion fault,
patch the registry or output class the port actually uses and assert the
fault fired. Check that rollback removes newly appended layers and restores
the original list, layers, initialization flags, lengths and KV values.
Snapshot values before the call because a retained reference observes
in-place writes too. For static layers, check the overwritten window and
storage pointers. Retry on the same cache, require the returned cache by
identity and compare continuation logits with an uninterrupted forward.
See [DeepSeek V2 dynamic caches](../../../../tests/test_deepseek_v2_local_port.py)
and [EXAONE static writes](../../../../tests/test_exaone_local_port.py).

## Concurrency, caches, and temporary storage

State the ownership scope explicitly: module, run, process, device, stream, or
caller lease. Test cold first use, warm reuse, clear/invalidate, and rebuild.
Use barriers/events to force contention; do not rely on sleeps or a loop that
merely submits work sequentially. Count builds/releases and inspect retained
references/storage after work completes, not just peak allocator reservations.

When a compiled model promises release on last reference, run generation
(and a retrace if affected), then drop all strong owners. Check that a weak
reference is dead and compare live allocated device bytes with baseline before
the test calls `gc.collect()` or clears caches. Disable automatic cyclic GC for
this probe and restore its prior state in `finally`. Installing a wrapper
alone cannot expose [trace-owned references](../../../../tests/test_optimize_dynamo_release_5020.py).

For disposable forward replicas, use a converted expert with an instance-bound
method. Prove the copy owns that binding, drain the workers, and check its weak
reference before cyclic GC on both success and worker error. Verify the source
still owns its bound method and can forward after cleanup.

For shared writable scratch, two live streams must have exclusive storage or
a proven lease lasting until asynchronous consumption completes. An allocation
lock does not protect a buffer after the lock is released. Verify same-stream
reuse, different-stream ownership, growth/invalidation, and numerical parity
under overlapping native work. For immutable shared data, verify readiness and
lifetime instead of requiring unnecessary copies.

When work moves to a CUDA stream, test **ordering and storage lifetime**
separately. In EXL3, allocate the weight and captured Hessian on the caller
stream. Track each storage on the consuming stream, including when the
factor reuses the Hessian's storage. A wait orders kernels but cannot by
itself protect an input freed inside the worker. If spying on `record_stream`,
match each storage pointer and stream so two calls on the same input cannot
satisfy the check. Run distinguishable projections concurrently and compare
each packed result to its seeded serial control. For pinned DMA staging,
keep both workers' buffers live across a barrier, grow one worker's request
and check the other's contents. See the [EXL3 lifetime fixtures](../../../../tests/kernels/test_exl3_quant_stream_lifetime.py).

For a change to the Hessian finalization lock, start independent single-use
captures together in a fresh process, before any serial baseline warms the
Hadamard cache or CUDA linalg. Observe overlap inside private finalization
and compare factors to serial controls. Exercise two readers of the same
reusable capture separately. If a cold linalg probe can fail, inject OOM
there, verify the CPU factorization and check that the next GPU attempt
retries initialization. See the [EXL3 cold-start and fallback fixtures](../../../../tests/kernels/test_exl3_trellis_opt.py).

For dense GB10 device-to-host transfers, correct bytes can arrive by a pageable
copy. Exercise the caller (e.g. packing or Hessian factorization) on CUDA and
observe the ATen copy destination with `TorchDispatchMode`. Assert that the
device-to-host leg lands in pinned memory and the returned CPU tensor has the
expected values, strides and ownership. Force the solver's OOM fallback and
repeat the same assertions. Limit pinned allocations to force a smaller chunk,
then deny them all and assert an explicit failure. Include an unaffected GPU
route as a control. A simulated GB10 device name exercises policy selection.
Hardware-specific claims need a GB10 run. See the
[host-copy fixtures](../../../../tests/test_exl3_block_ldl_pinned_host_copy.py).

Exercise owner failure after publishing a future/handle but before completion;
all waiters must finish or receive the error, and a same-key retry must work.
Use bounded joins and an outer subprocess timeout so a regression cannot hang
the suite. Always clean up workers and process-global settings on test failure.
Test overlapping global guards leaving in a different order from entry.

For background prewarm, test interpreter shutdown in a subprocess with an
in-flight worker. Check both successful load-then-exit and caught-error exit
status, plus bounded cleanup of a wedged worker. A direct call to the join
helper only establishes part of the shutdown lifecycle.

CPU doubles establish ownership logic, not native stream or GIL=0 safety.
Follow the [GIL=0 skill](../../gptqmodel-pytorch-gil0/SKILL.md) and ledger for actual
threaded qualification, and the numerical skill for persistent packed storage.

**JIT disk caches.** A writable temporary directory hides writes on a cache
hit. Use separate install, home and configured cache directories. Seed valid
generated sources or a compiled library, deny writes at the filesystem
boundary (including lock creation), and load with a fresh caller. Assert it
uses the seeded artifact with zero write attempts. Repeat with the artifact
missing. Check the reported cache path and remedy, then allow writes and
verify the artifact lands under the selected root. Exercise prerequisites
such as Machete's CUTLASS checkout when they are resolved before the hit.
See the [read-only cache fixtures](../../../../tests/test_read_only_jit_cache_6256.py).

For compiler retries, make the launcher fail *after* Torch records the build
attempt. Count compiler invocations and check the retry actually produces a
loadable operation with the launcher disabled. For a persisted failure, start
a fresh interpreter on the same cache and check it returns the recorded
diagnostic without compiling. Change only the launcher policy or advance the
clock past expiry, then verify a successful build clears the record. See the
[JIT loader tests](../../../../tests/test_torch_ops_jit_extension.py).
