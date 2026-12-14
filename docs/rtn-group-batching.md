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
