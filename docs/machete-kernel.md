# Machete kernel contract and forward scratch

Machete is the Hopper (SM90) CUTLASS mixed-input GEMM used by
`MacheteLinear` (GPTQ) and `AwqMacheteLinear` (AWQ) under
`BACKEND.MACHETE`. The packed weight is a block-linear `(64, 128)`-tiled
layout produced by `machete_prepack_B`; group scales and optional logical zero
points are retained in the checkpoint dtype until the forward derives launch
operands in the locked activation dtype.

## Kernel contract

| Field | Contract |
| --- | --- |
| Operation | `D = A * W` for `A: [M, K]` in FP16/BF16 and `W` decoded in-register from the prepacked Machete weight. Asymmetric dequantization computes `(code - zero) * scale` in the scale dtype, accumulates in FP32, and writes the activation dtype (or an FP32 image when the Python epilogue needs a single bias rounding). |
| Regimes | Decode `M = 1..16` (tile N 128 or 256 x tile M 16) and `M = 17..256`, prefill `M = 512..8192`. Group sizes `-1`, `64`, `128`; 4-bit and 8-bit; symmetric and asymmetric; `K % 64 == 0`, `N % 128 == 0`. |
| Dispatch domain | `BACKEND.MACHETE` with `METHOD.GPTQ` (`FORMAT.GPTQ`) or `METHOD.AWQ` (`FORMAT.GEMM`, `FORMAT.MARLIN`). The generated dispatcher selects a StreamK schedule from `(M, N, K)` using the table in `gptqmodel_ext/machete/generate.py`; an explicit `schedule=` string passed to `machete_mm` overrides the heuristic. The extension requires SM90 (`_MACHETE_REQUIRED_COMPUTE_CAPABILITY = (9, 0)`). `BACKEND.AUTO` only selects Machete where that architecture check passes. |
| Layouts | Prepacked weight `B` from `machete_prepack_B` (int4/int8 block-linear, `64 x 128` output tiles); `group_scales` and `group_zeros` `[ceil(K / group_size), N]` in the activation dtype at launch; activation `[M, K]` contiguous row-major in activation dtype; output `[M, N]` row-major in activation dtype or FP32. |
| Numerics | FP32 accumulation in the CUTLASS mainloop and epilogue. The asymmetric mainloop subtracts the integer zero point before multiplying by the scale so the weight rounds once. The biased Python path requests the FP32 image, adds the stored bias to the complete reduction, and casts once to the activation dtype; it never narrows the bias first. |
| Determinism | StreamK uses CUTLASS's deterministic reduction mode; repeated forwards of the same shape, schedule and inputs are bitwise identical. There are no atomics or split-K nondeterminism in this launcher. |
| Architecture coverage | NVIDIA SM90 (Hopper) only, built with `compute_90a`/`sm_90a` plus a `compute_90a` PTX fallback. The extension does not run on Ada (SM89) or consumer Blackwell (SM120); those GPUs were not used to execute the kernel here. |
| Resources | Native StreamK workspace is allocated per call by `machete_mm_launcher.cuh`: the CUTLASS query returns 0.25 MiB for `M=1, N=4096, K=4096`, 0.50 MiB for `M=1, N=8192, K=4096`, and 0 for the tested prefill shapes `M >= 4` with `N, K` in 4096..28672 (H100 SM count 132, heuristic schedule). Python staging: one activation copy when the input is strided or permuted; for a biased layer, one call-owned FP32 image plus the final activation-dtype output during the cast. |
| Runtime contract | `CONSTRAINTS.compile_level = EAGER`, `no KERNEL_FEATURE.GRAPH_CAPTURE`; no fake/meta implementation. The launcher takes the current CUDA stream and guards the input device ordinal. |
| Selectability | `BACKEND.MACHETE` selects the kernel; `BACKEND.GPTQ_TORCH` (GPTQ) and `BACKEND.AWQ_GEMM_TRITON` (AWQ) are the portable reference paths. `machete_mm(schedule=...)` forces a named generated schedule without an environment switch. |

The asymmetric zero-point contract is documented separately in
[machete-asymmetric-zero-point.md](machete-asymmetric-zero-point.md).

## Forward scratch audit

The earlier rounds bounded post-init repack and validation scratch
(`gptqmodel/utils/packed_repack.py`) and the per-call activation / bias
staging. The remaining forward scratch is:

- `pack_activation` materializes one contiguous activation when the input is
  strided or `desc_act` permutes columns. An already contiguous, unpermuted
  input is a view with no allocation.
- A biased layer asks the kernel for an FP32 image, folds the bias into that
  image in place, and casts once to the activation dtype. The FP32 image and
  the final output briefly coexist; chunking the batch to avoid that would
  change the M-based schedule and StreamK reduction order, so it is not done
  without SM90 hardware validation.
- `machete_mm_launcher.cuh` allocates only the CUTLASS StreamK workspace
  reported above. The CUTLASS scheduler owns its barrier and reduction tiles
  inside that allocation; nothing survives the call.

No per-layer cache or retained dense weight is created by this path.

## GPTQ activation order during Machete preparation

With `desc_act`, Machete normalizes group indices, sorts stably and verifies the required contiguous group sizes. A valid identity permutation leaves both activations and packed weight rows in their original order. Validation reads checkpoint words directly, including strided views.

| Group order | Before | After |
|---|---|---|
| Identity | Rebuild packed rows and skip the activation shuffle | Skip both permutations |
| Nonidentity | Apply matching weight and activation permutations | Unchanged |
| Invalid group counts | Fail before repacking | Unchanged |

```mermaid
flowchart LR
    A[Verify groups] --> B[Rebuild packed rows] --> C[Validate products] --> D[Prepare column major input]
```

```mermaid
flowchart LR
    A[Verify groups] --> B{Activation shuffle required?}
    B -->|Yes| C[Rebuild packed rows] --> D[Validate products]
    B -->|No| E[Use checkpoint words] --> D
    D --> F[Prepare column major input]
```

## Post-init prepack staging

`MacheteLinear.post_init` and `AwqMacheteLinear.post_init` validate the packed
payload in bounded tiles, then hand a column-major packed tensor to
`machete_prepack_B`. The GPTQ desc-act permutation and AWQ repack helpers now
write directly into a column-major view, and `post_init` releases the old
checkpoint `qweight` parameter before prepack allocates its output, so the old
checkpoint plane does not coexist with the staged plane and the final packed
weight. On a `4096 x 11008` 4-bit layer the mocked prepack peak fell from
`43.00 MiB` to `25.64 MiB` (GPTQ), `43.06` to `25.70 MiB` (GPTQ desc_act) and
`43.67` to `31.60 MiB` (AWQ). The packed values and column-major prepack input
stride are unchanged. Details and Mermaid diagrams are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#machete-post-init-prepack-staging).

## Strided GPTQ checkpoint staging

When GPTQ rows already match the activation order, Machete can validate strided checkpoint words directly. The validator reads them into private decode tiles. After validation, one explicit column-major copy gives native prepacking independent storage at offset zero, even if the original view starts partway through a word buffer.

| Input | Before | After |
|---|---|---|
| Strided, no permutation | Row-major copy followed by column-major staging | Only column-major staging |
| Contiguous, no permutation | One column-major copy | One column-major copy |
| Reordered rows | Permute directly into the target layout | Unchanged |

```mermaid
flowchart LR
    A[Strided checkpoint] --> B[Row-major copy] --> C[Validate tiles]
    C --> D[Column-major copy] --> E[Native prepack]
```

```mermaid
flowchart LR
    A[Strided checkpoint] --> B[Validate tiles] --> C[Column-major copy] --> D[Native prepack]
```
