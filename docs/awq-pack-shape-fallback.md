# AWQ pack-shape fallback

[Documentation index](README.md) · [Project overview](../README.md)

AWQ picks a model-wide packing kernel before it sees any module shape. A
module whose shape that kernel cannot pack falls back to a portable Torch
kernel. The fallback must write the **same checkpoint layout**, because the
loader reads every module of a checkpoint in the checkpoint's format. Issue
#6587.

| Format | Native kernel | Portable fallback | Out-features tile |
| --- | --- | --- | --- |
| `GEMM` | `AwqGEMMLinear` | `AwqTorchLinear` | 8 (portable) |
| `GEMV` | `AwqGEMVLinear` | `AwqGEMVTorchLinear` | 64 |
| `GEMV_FAST` | `AwqGEMVFastLinear` | `AwqGEMVFastTorchLinear` | 128 |
| `LLM_AWQ` | `LLMAwqLinear` | `LLMAwqTorchLinear` | 128 |

The portable GEMV_FAST and LLM_AWQ readers reconstruct the FP32 weight from
bounded output-row tiles with a byte-view nibble extraction, so no full INT32
packed, nibble-stack, or code plane is materialized beside the weight; see
[GEMV_FAST decode intermediate-plane tiling](kernel-scratch-lifecycle.md#gemv_fast-decode-intermediate-plane-tiling).

## Old flow

`_portable_kernel_for_shape` (`gptqmodel/looper/awq_processor.py:1427-1471` on
`2f7167c0b`) always returned `AwqTorchLinear`, which only writes `FORMAT.GEMM`
with `int32` packing.

```mermaid
flowchart TD
    A["pack_module: _resolve_qlinear_kernel(name, in, out)"] --> B{"format kernel packs shape?"}
    B -- yes --> C["native kernel"]
    B -- no --> D["AwqTorchLinear (GEMM layout)"]
    D --> E{"format"}
    E -- "GEMV_FAST / LLM_AWQ" --> F["create_quant_module: pack_dtype int16 NotImplementedError<br/>after the layer was calibrated"]
    E -- GEMV --> G["GEMM-layout module inside a GEMV checkpoint"]
    classDef failure fill:#f8d7da,stroke:#b42318,color:#111;
    class F,G failure
```

## New flow

```mermaid
flowchart TD
    P["AWQProcessor.preprocess"] --> V["_validate_module_pack_shape"]
    V --> R["_resolve_qlinear_kernel(name, in, out)"]
    R --> B{"format kernel packs shape?"}
    B -- yes --> C["native kernel"]
    B -- no --> D{"_AWQ_PORTABLE_KERNEL_BY_FORMAT[format] packs shape?"}
    D -- yes --> E["same-format portable kernel"]
    D -- no --> X["ValueError before calibration:<br/>module name, tile contract,<br/>use FORMAT.GEMM or a -: dynamic rule"]
    C --> K["calibrate, pack, save"]
    E --> K
    classDef failure fill:#f8d7da,stroke:#b42318,color:#111;
    class X failure
```

A GQA `k_proj`/`v_proj` with 4 KV heads of 48 (`384 -> 192`) or DeepSeek-V2's
`kv_a_proj_with_mqa` (`2048 -> 576`) has no `GEMV_FAST`/`LLM_AWQ`
representation. Such a model now fails on the first offending module of layer 0,
before calibration. Quantize it with `FORMAT.GEMM`, or exclude the modules,
for example `RecipeMix("awq:int4").override(T.attn().proj("k", "v"), KEEP)`.

`tests/test_awq_gemv_fast_shape_fallback.py` covers both paths: the resolved
kernel always supports the requested format, an unrepresentable module is
rejected before a capture task exists, and representable modules keep the
native kernel.

`AWQProcessor` reads GPT-2 `Conv1D` dimensions from its `[in, out]` weight
at both shape preflight and packing. For example, a per-channel `128 -> 64`
projection uses `AwqTorchLinear` because native GEMM requires the output
width to be a multiple of the effective group size, which is 128 here. Both
kernels use the GEMM checkpoint layout.
