---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-kernel-contract-verification
description: Validate new or changed quantized-linear kernels, shared headers, layouts, launch geometry, TRAITS, SUPPORTS, CONSTRAINTS declarations, backend dispatch, AUTO and default paths for correctness and performance.
---

# Kernel contract, validation and verification

Each concrete QuantLinear owns explicit `TRAITS` and `SUPPORTS` frozensets of
`KERNEL_TRAIT` and `KERNEL_FEATURE`, plus frozen `CONSTRAINTS = KernelConstraints(...)`.
Treat the declarations as authoritative. Never add parallel support flags.
Check structural traits against the implementation, preserve format priorities,
and validate runtime restrictions with the selector. Follow
`docs/kernel-contract.md`, regenerate with `python -m scripts.kernel_capabilities`
and run `python -m pytest tests/test_kernel_capabilities.py` with affected dispatch tests.

### Declare the properties the consumer needs

Apply the [repository capability rule](../../../AGENTS.md#capability-declarations-for-kernels-and-execution)
to kernel contracts and specs, fusion, compilation and graph capture.

1. Name the physical or behavioral requirement. For example, declare which
   weight dimension is packed and separately whether group indices must match.
   For compilation and capture, distinguish trace support, graph capture and
   workspace lifetime. One does not imply the others.
2. Use the owner's typed traits, features and constraints. Put additional
   operation-specific properties on the owning immutable spec. Never encode
   them as class names, type lists, method or format comparisons, method
   presence checks, or flags that simply rename a backend.
3. Keep implementation-specific actions behind the owner's explicit interface.
   Validate runtime shapes, device, dtype, streams and mutation state independently.
   Reject contradictory declarations and keep unqualified fast paths disabled.
4. Exercise equivalent declarations across unrelated implementations, then
   vary one trait while keeping the implementation or layout fixed. Check the
   selected route and output, including the unsupported case.

Use `quantization=` for weight recipes and KV compression settings. Preserve
`model.quantize_config` and checkpoint keys. Check method declarations against
the config factory and attention restrictions against `ATTN_REGISTRY`. Exercise
new routes in `tests/test_capability_resolver.py` through
[compatibility and kernel selection](../gptqmodel-regression-test-design/references/configuration-and-replay.md#compatibility-and-kernel-selection).
Qualify accelerator claims with `tests/test_attn_gpu_capabilities.py` and
the affected kernel tests.

- For CUDA migrations, verify the native path without Triton installed and
  compare it with the previous path on matched decode and prefill workloads.
  Check explicit selectors, AUTO and remaining fallback devices separately.
  Label historical measurements with the implementation actually timed.
- **Kernel implementations must use custom CUDA, HIP, or a target SDK's
  low-level native APIs.** Use PyTorch only as an independent numerical
  oracle for kernel math. Framework bindings may validate metadata, allocate
  tensors, select devices and streams, and launch native code.
- No Triton or Gluon kernels, wrappers, generated implementations, dependencies,
  or fallback routes. Do not implement production kernels by composing PyTorch
  operations or compiling them with Inductor. Apply this rule to new kernels,
  replacements, optimizations and fallbacks. Migrate touched legacy kernels
  to a native implementation. Leave unrelated legacy code out of scope.
- Prefix every GPTQModel-owned native GPU kernel entry with
  `cutlass_`, including kernels unrelated to CUTLASS. For native, generated,
  embedded and standalone
  sources run `python scripts/prefix_kernels.py --write`, review callers and
  verify with `python scripts/prefix_kernels.py`. Keep host APIs unchanged.
- Check a compiled symbol against [the naming contract](../../../docs/kernel-names.md).
  A `cutlass_` name alone proves neither library usage nor speedup.

Read [applicable contracts](../../../contracts/README.md), including
[forward dtype](../../../contracts/kernel/forward-dtype.md) and
[ordering](../../../contracts/quantization/deterministic-ordering.md) for sorting
or ranking. Kernel contracts may only narrow these rules.

Before merge or AUTO selection, document the contract and prove correctness
and performance across every reachable regime. Cover small-M decode (e.g. 1–16)
and large-M prefill even when optimizing only one. Revalidate and retime every
consumer of changed shared headers, decode helpers or packers. Include Triton,
`gptqmodel_ext/` and `gptqmodel/nn_modules/qlinear/` as applicable.

Apply [oracle, tolerance and storage rules](../gptqmodel-torch-oracle-numerics/SKILL.md),
[defect detection](../gptqmodel-regression-test-design/SKILL.md) and
[device declarations](../gptqmodel-device-families/SKILL.md).

## 1. Write the contract first

In GPT-QModel, a kernel's contract lives in three places, and they must agree:

1. **Declarations on the kernel class** in `gptqmodel/nn_modules/qlinear/<kernel>.py`:
   `CONSTRAINTS.backends`, `CONSTRAINTS.methods`, `CONSTRAINTS.formats`, `CONSTRAINTS.bits`,
   `CONSTRAINTS.group_sizes`, `CONSTRAINTS.desc_act`, `CONSTRAINTS.dtypes`, `CONSTRAINTS.pack_dtypes`, `CONSTRAINTS.devices`,
   `CONSTRAINTS.platforms`, `CONSTRAINTS.in_features_divisible_by`,
   `CONSTRAINTS.out_features_divisible_by`, `KERNEL_FEATURE.GRAPH_CAPTURE`,
   `CONSTRAINTS.compile_level`, `KERNEL_FEATURE.CPU_OFFLOAD`, plus `_validate` and
   `validate_once` ([`docs/kernel-validation-and-cache-lifecycle.md`](../../../docs/kernel-validation-and-cache-lifecycle.md)). `select_quant_linear` in `gptqmodel/utils/importer.py` routes on these.
2. **Runtime dispatch inside the module**: M thresholds, architecture checks,
   split-K or tile choices, and fallbacks in `forward` and the native entry point
   under `gptqmodel_ext/`.
3. **A dispatch document** under `docs/`, for example
   [`docs/nf12-short-m-dispatch.md`](../../../docs/nf12-short-m-dispatch.md). Each kernel
   with runtime routing needs one. Add the contract table to the kernel's page,
   or create one, and link it from the native source header and from the PR.

Fill every field. Write "n/a" instead of leaving a field out.

| Field | State explicitly |
|---|---|
| Operation | The math in one line, including fused prologue and epilogue: dequantization, scales and zeros, `g_idx` reordering, bias ([linear bias rules](../gptqmodel-torch-oracle-numerics/references/epilogues.md#linear-bias)), activation input quantization (for example FP8 or NVFP4 activations). |
| Regimes | Which regimes it serves: small-M decode (batch tokens, for example 1 to 16) and/or large-M prefill (for example 512 to 8192 tokens). For each regime, give the M, N and K ranges, bits and group sizes, and for MoE paths the expert count and top-k. |
| Dispatch domain | The exact predicate that routes to it: `BACKEND`, method, format, bits, group size, dtype, device family and architecture, divisibility and alignment, M thresholds, typed backend config options (for example `MarlinConfig(fp32=...)`). Also the fallback when the predicate fails, and whether AUTO can select it or only an explicit `backend=`. |
| Layouts | Packed `qweight`, `qzeros`, `scales` and `g_idx` layouts and dtypes, any repack done in `post_init`, strides, padding (`KERNEL_FEATURE.AUTO_PADDING`), contiguity ([`docs/kernel-input-contiguity.md`](../../../docs/kernel-input-contiguity.md)) and output layout. |
| Numerics | Input, accumulator and output dtypes, where casts happen, reduction order (split-K, FP32 vs FP16 reduce), and the exactness class: **bit-exact** against a named reference, **bounded** (state the bound and why), or **tolerance** (metric and gate, within the [acceptance limits](../gptqmodel-torch-oracle-numerics/SKILL.md#acceptance-limits)). The output dtype follows the forward dtype contract. |
| Determinism | Whether results are identical run to run and independent of batch composition; atomics and split-K ordering. |
| Arch coverage | Families and architectures built (for example SM80, SM89, SM90, SM120, gfx1200), and which ones were actually run, not just compiled. |
| Resources | Shared memory (and whether it needs the opt-in above 48 KB), registers and spills, workspace or scratch ([`docs/kernel-scratch-lifecycle.md`](../../../docs/kernel-scratch-lifecycle.md)), occupancy assumptions. |
| Runtime contract | Whether `KERNEL_FEATURE.GRAPH_CAPTURE` holds (no host sync or data-dependent host branch), the compile level, stream assumptions, fixed workspace, multi-GPU and offload behaviour. |
| Selectability | How to force the reference path for a bitwise A/B: an explicit `backend=` (for example `BACKEND.GPTQ_TORCH`) or a typed backend-config field. Do not use environment switches; behaviour is selected through config or API arguments (see `AGENTS.md`). |

## 2. Validate (correctness)

1. **Independent oracle.** Compare against a Torch oracle that does not share
   the code under test, such as dequantize-then-matmul in FP32 or FP64. Build
   it as described in
   [gptqmodel-torch-oracle-numerics](../gptqmodel-torch-oracle-numerics/SKILL.md).
   For a lossless or bit-exact path, require identical bits. For kernels
   supplying [effective weights](../gptqmodel-regression-test-design/references/arithmetic.md#effective-weight-in-model-coordinates),
   verify the public decode and forward independently against the oracle.
2. **Shape matrix = the dispatch domain, not the benchmark shape.** Cover every
   regime in the contract and its boundaries: the smallest and largest M in each
   regime, M exactly at and on either side of every threshold, odd tails, the
   smallest admitted divisibility of `in_features` and `out_features`, partial
   tiles ([native kernel input bounds](../gptqmodel-regression-test-design/references/native.md#native-kernel-input-bounds)),
   `desc_act` and `g_idx` variants, symmetric and asymmetric, and every bits,
   group size, dtype and format the class declares. For MoE paths, also cover
   unequal per-expert row counts and empty experts. For [empty linear
   outputs](../gptqmodel-regression-test-design/references/linear.md#empty-linear-batches),
   vary zero rows and zero output columns independently where supported.
   Check width rejection before decode or launch, skipped compute, peak
   scratch as weight size grows, and supported gradients for each backend.
   For [attached adapters](../gptqmodel-regression-test-design/references/linear.md#adapter-application-across-linear-paths),
   verify one update per forward across early returns and tile boundaries.
   For [quantized embeddings](../gptqmodel-regression-test-design/references/linear.md#quantized-embedding-lookups),
   check original ID bounds and peak scratch on both sides of the decode gate.
   For raw operands, vary the [logical sign](../gptqmodel-regression-test-design/references/native.md#logical-signs-at-raw-pointer-launches)
   independently of strides and alignment.
3. **Real data where it matters.** Random weights miss outliers and
   distribution-dependent cancellation. Include at least one fixture with real
   quantized weights.
4. **Gates.** Apply the declared exactness class (bits, a bound or a tolerance)
   per operator and per fused stage. Report the measured error, not just
   pass/fail.
5. **Runtime contract.** When `KERNEL_FEATURE.GRAPH_CAPTURE` is declared, capture and
   replay with changed inputs must equal eager. When determinism is promised,
   repeated runs must be bitwise identical. Follow the forward dtype contract's
   testing rules. For kernels preparing packed buffers on first use, include
   an [empty first call followed by a real row](../gptqmodel-regression-test-design/references/linear.md#empty-linear-batches)
   and verify the second call uses the prepared layout.
6. **Every consumer.** When a shared header, decode helper or packer changes,
   run the tests of every kernel that includes it (search `gptqmodel_ext/` and
   `gptqmodel/nn_modules/qlinear/`), or show that the consumer's binary is
   byte-identical.
7. **Every built architecture that is available.** If an architecture or device
   family is compiled but not run, say so in the PR. Skips are not validation.

Put tests in `tests/kernels/` (or the closest existing family) and prove they
can fail on the broken code, as described in
[gptqmodel-regression-test-design](../gptqmodel-regression-test-design/SKILL.md#prove-the-test-can-detect-the-defect).

## 3. Verify (performance)

Use the protocol in [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md)
and its harness `scripts/bench_ab.py`: both arms run in one process, the arm
order alternates every round, and the noise floor is reported next to the
speedup. Run `--self-check` first on the machine you are using. The rules
below add the coverage requirements.

1. **Prove the intended path ran.** Use the selected class
   (`select_quant_linear` result or `type(module)`), profiler kernel names, or a
   dispatch counter, not configuration intent. A fast path behind an
   architecture gate that never admits the device is a dispatch miss.
2. **Same-commit baseline.** The baseline is the same tree with only the change
   reverted, or the reference path forced by `backend=` or a config field.
   Never compare against numbers from an older commit or another machine.
3. **Applicable shape matrix.** Time every regime the change can reach:
   decode (for example M = 1, 2, 4, 8, 16) **and** prefill (for example
   M = 512, 2048, 8192), on real layer shapes (q/k/v/o, gate/up/down, expert
   shapes) for every changed variant (bits, group size, dtype, format).
   Report kernel-level and model-forward-level numbers. If a kernel win does not
   show up end to end, explain why
   ([when a faster kernel does not show up end to end](../../../docs/benchmark-methodology.md#when-a-faster-kernel-does-not-show-up-end-to-end)).
4. **No-regression gate for each shape.** A shape that is slower by more than
   the noise floor is a regression, even if the target shape improved. Fix it,
   narrow the dispatch domain so that shape keeps the old path, or keep the
   change opt-in through an explicit `backend=` or config field.
5. **AUTO changes only where measured faster.** Change AUTO ranking
   (`CONSTRAINTS.formats` rank, backend order) or a runtime threshold only for the
   (device family and architecture, regime, variant) cells where the new path
   was measured faster and passed validation. Everywhere else it stays opt-in,
   and the PR says so.
6. **Before rejecting a slower candidate**, find where the cost comes from
   (profile it, remove one feature at a time) and record why it is slower. A
   negative result without a cause is not a finding.

## 4. Measuring on an idle GPU vs a shared GPU

Follow the [GPU timing protocol](references/gpu-measurement.md) for the device's load.

## 5. PR evidence

Fill the PR template's **Measured Impact** and **Kernel Accuracy Requirements**
sections with this block. Post one comment per measurement round, and keep the
latest result in the PR body.

```
Contract: <docs/... section or source header>  Change: <one line>
Validation @ <sha>: <test node IDs> - <N/N pass, skips listed>; max error <x> vs gate <y>; graph replay <ok|n/a>; arch run: <list>; compiled not run: <list>
Verification @ <sha> vs baseline <sha or backend=...>, GPU <model>, idle|shared, lock <yes|no>, sentinel <ok>, bench_ab noise floor <z%>, L2 <cold|warm>
| regime  | M    | layer shape (N x K) | variant        | baseline | candidate | change | verdict |
|---------|------|---------------------|----------------|----------|-----------|--------|---------|
| decode  | 1..16 | ...                | 4-bit g128 fp16 |         |           |        |         |
| prefill | 2048 | ...                 | ...            |          |           |        |         |
Path proof: <selected class / profiler kernel names>
AUTO or default changes: <cells>; left opt-in: <cells and reason>
Command: <exact command line>
```

## 6. Anti-patterns

- A decode kernel tuned at M = 1 and shipped without timing M = 4 or M = 16;
  the larger batch got slower.
- A cheaper decode instruction sequence assumed to be faster everywhere. It won
  an ALU-bound decode microbenchmark but was slower in the prefill GEMM because
  it doubled the MMA work and caused register spills.
- A new variant (more bits, larger group or tile) needing more than 48 KB of
  shared memory and failing to launch, because only the smaller variant was
  tested.
- A kernel whose dynamic shared-memory request equals the device opt-in limit
  while the compiler also allocates static LDS (HIP lowers `__syncthreads_or`
  and similar intrinsics through static LDS). The dynamic-only capacity check
  passes, then the attribute or launch fails. Budget static + dynamic against
  the opt-in limit and check the compiled kernel's static shared size.
- A tuned kernel never selected on newer GPUs because its architecture gate
  admitted only the older architecture, so the measured "default" was a
  fallback.
- A vectorized path silently running its scalar fallback on one architecture
  or device family.
- Timings taken while another job used the same GPU, then reported as results.
- A shared native header change validated in only one of the kernels that
  include it.
- A `TRAITS, SUPPORTS, CONSTRAINTS` declaration widened (bits, group size, divisibility, device)
  without new oracle cases at the newly admitted boundary.

## Checklist

- [ ] Contract table written in the kernel's `docs/` page and linked from the
      source header and the PR; `TRAITS, SUPPORTS, CONSTRAINTS` and `_validate` match it
- [ ] Oracle independent of the code under test
- [ ] Validation over the full dispatch domain, all declared variants, M
      thresholds, boundaries and real weights
- [ ] Graph replay and determinism checked where they are promised; forward
      dtype contract respected
- [ ] Every consumer of shared code validated, or its binary shown identical
- [ ] Path proof from the selected class, profiler or counters
- [ ] Same-commit baseline with `bench_ab.py`; idle or shared recorded, lock
      held, sentinel clean
- [ ] Decode **and** prefill shapes timed for every changed variant, at kernel
      and model-forward level
- [ ] No per-shape regression, or the dispatch domain was narrowed or the change
      kept opt-in
- [ ] AUTO and default changes only in cells measured faster; evidence posted
      on the PR
