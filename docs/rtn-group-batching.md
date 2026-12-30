<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# RTN group batching

Plain RTN fits one scalar grid for each independent output-row and input-group
pair. `RTN.quantize()` gathers several complete groups into one fitter call,
then restores the output-major layout for replay and packing. This page records
the CPU and CUDA selection order and the device-specific temporary-storage
caps.

The change tracked by [#9519](https://github.com/ModelCloud/GPTQModel/issues/9519)
lets plain CPU RTN use the existing `_quantize_plain_group_batches()` path.

## Selection order

`RTN.quantize()` keeps MLX dispatch first. If MLX is unavailable or ineligible,
plain RTN requires no smoother, no MSE shrink, and no GSQ refinement before it
can batch complete groups. `normalize_device()` resolves the runtime device to
`DEVICE.CPU`, `DEVICE.CUDA`, or another support family once. Only CPU and NVIDIA
CUDA are eligible for the Torch group-batch path.

Before this change, the Torch group-batch predicate accepted only NVIDIA CUDA,
so a CPU weight with many groups performed a fitter call for every group:

```mermaid
flowchart TD
    A["RTN.quantize"] --> B{"MLX eligible?"}
    B -- "Yes" --> C["MLX fit"]
    B -- "No" --> D{"NVIDIA CUDA and multiple groups?"}
    D -- "Yes" --> E["Fit complete groups in batches"]
    D -- "No" --> F["Fit one group at a time"]
    E --> G["Fit partial group"]
    F --> H["Prepare replay and pack"]
    G --> H
    C --> H
```

The current flow selects a bounded tile by device family after the MLX and
plain-grid checks:

```mermaid
flowchart TD
    A["RTN.quantize"] --> B{"MLX eligible?"}
    B -- "Yes" --> C["MLX fit"]
    B -- "No" --> D{"Smooth, MSE, or GSQ?"}
    D -- "Yes" --> E["Fit one group at a time"]
    D -- "No" --> F["normalize_device"]
    F --> G{"CPU or CUDA with multiple groups?"}
    G -- "No" --> E
    G -- "CPU" --> H["Use _RTN_GROUP_CPU_BATCH_ELEMENTS"]
    G -- "CUDA" --> I["Use _RTN_GROUP_BATCH_ELEMENTS"]
    H --> J["_quantize_plain_group_batches"]
    I --> J
    J --> K["Fit partial group"]
    C --> L["Prepare replay and pack"]
    E --> L
    K --> L
```

## Tile policy

`_RTN_GROUP_BATCH_MAX` limits a call to eight complete groups. The element cap
then reduces that count according to `rows * effective_group_size`.

| Device family | Element cap | FP32 gathered input | Reason |
| --- | ---: | ---: | --- |
| NVIDIA CUDA | `_RTN_GROUP_BATCH_ELEMENTS` = 4,194,304 | 16 MiB | Existing CUDA balance between launch amortization and fitter scratch |
| CPU | `_RTN_GROUP_CPU_BATCH_ELEMENTS` = 524,288 | 2 MiB | Keep gathered groups near CPU cache while amortizing Python and fitter overhead |

The smaller CPU tile is deliberate. Reusing the 16 MiB CUDA cap regressed
common group-size-512 and tall, wide CPU layers. The CPU cap still batches the
common `1024 x 4096` layer at group sizes 32, 64, 128, and 256.

## Preserved paths

The following paths continue through their existing implementations:

| Path | Reason |
| --- | --- |
| Eligible MLX RTN | MLX is selected before Torch group batching |
| Any configured smoother | Smoothing transforms each group before its fit |
| SmoothMSE shrink | The shrink search owns the group's objective and scratch |
| GSQ | Scalar refinement owns the fitted grid after initial quantization |
| ROCm | The CPU tile was measured only on CPU, so ROCm remains serial |
| Other accelerators and non-batched tails | Their existing serial path is unchanged |

## Verification

`test_rtn_batches_cpu_groups_with_serial_fit_parity` drives the public
`RTN.quantize()` entry point on CPU. It proves that one call fits eight groups,
the next fits the remaining complete group, and the partial tail keeps its
actual width. It also compares the narrowed weight, scales, zero points, group
indices, and untouched source weight with independently quantized groups for
FP16, BF16, and FP32, in symmetric and asymmetric modes.

## Row streaming

Plain RTN now streams the source weight in bounded row chunks before the
legacy clone path. `RTN.quantize()` selects row streaming for CPU and NVIDIA
CUDA when MLX, GSQ and `SmoothRowCol(axis="col")` are inactive. MLX, GSQ,
column smoothing and other device families keep the existing clone-and-batch
flow. Each streamed chunk is widened to one FP32 tile, fitted in place, narrowed
into the preallocated replay output, and released before the next chunk. Plain
chunks reuse `_quantize_plain_group_batches()` with the same group-batch caps;
other eligible chunks reuse `_quantize_grouped_blocks()`.

```mermaid
flowchart TD
    A["RTN.quantize"] --> B{"CPU or CUDA, not MLX/GSQ,<br/>not column smoothing?"}
    B -- "No" --> L["Legacy clone_module and full planes"]
    B -- "Yes" --> C["Row-streamed quantize"]
    C --> D["Widen bounded row chunk to FP32"]
    D --> E{"Plain grid and batch_groups > 1?"}
    E -- "Yes" --> F["_quantize_plain_group_batches with out=chunk"]
    E -- "No" --> G["_quantize_grouped_blocks with out=chunk"]
    F --> H["Copy narrowed rows to replay output"]
    G --> H
    H --> I{"More rows?"}
    I -- "Yes" --> D
    I -- "No" --> J["Bounded mean-abs diagnostic"]
    L --> J
```

| Scratch | Legacy path | Streamed path |
| --- | --- | --- |
| FP32 source | Full `rows x columns` clone | At most 16M elements on CUDA, 1M on CPU |
| FP32 quantized output | Second full plane | Overwritten chunk tile |
| Narrowed replay output | Full module-dtype plane | Full module-dtype plane |
| Diagnostic mean-abs | Full difference and absolute planes | Bounded row chunks |

Measured on a 14336 x 4096 FP16 layer, 4-bit group 128, on an RTX 4090 shared
with other workers: peak transient memory fell from 616.00 MiB to 246.25 MiB
(-60.0%) with identical payload digests; across two interleaved rounds on a
shared host median latency was 9.64-10.25 ms before and 8.02-16.86 ms after.
On CPU, a 4096 x 2048 FP16 layer fell from 123.63 MiB to 59.68 MiB RSS delta
(-51.7%) and median latency from 44.76 ms to 30.43 ms. The diagnostic `rtn:`
string is reduced in bounded chunks; FP32 matches exactly while FP16/BF16 can
differ in the last reported decimal.
The full scratch contract and regression evidence live in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#rtn-row-streamed-quantization-scratch)
and [tests/test_legacy_quant_memory.py](../tests/test_legacy_quant_memory.py).
