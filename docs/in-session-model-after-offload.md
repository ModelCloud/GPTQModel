# In-session model after disk-offloaded quantization

`QuantizeConfig.offload_to_disk=True` (the default) bounds host memory while
quantization runs. Every finalized module is written to the run's
[offload directory](offload-run-directories.md) and its tensors are rebound as
**file-backed tensors**: zero-copy CPU views of targeted mmaps of that file
(`gptqmodel.weight_loader.filebacked`, see [weight loader](weight-loader.md)).
The module stays an ordinary module, so there are no meta placeholders, no
offload hooks and no restore step. When `quantize()` returns, the model is the
same model `offload_to_disk=False` produces: CPU tensors, no hooks, no meta,
movable with `model.to(...)` ([#4450]).

## Offloading a finalized module

```mermaid
flowchart TD
    S["stage_layer / weight_only_looper finalize<br/>offload_to_disk(module, model, force=...)"] --> L["parent_module_lock(name)"]
    L --> M{"module on meta or empty?"}
    M -- yes --> X["skip"]
    M -- no --> SM{"not forced and < 4 KiB?"}
    SM -- yes --> C["move_to(CPU) (#6180)"]
    SM -- no --> SRC{"source_root given and every live tensor<br/>byte-equal to the source checkpoint? (#4395, #4463)"}
    SRC -- yes --> B1["back_module_with_source<br/>views of the source shard, nothing written"]
    SRC -- no --> W["write_safetensors offload/NAME/filebacked.safetensors<br/>posix_fallocate, atomic rename"]
    W --> B2["file_back_module(root=model)<br/>rebind every alias model-wide, inference_mode(False)"]
    B1 --> D["ordinary CPU module<br/>clean page cache, released with its tensors"]
    B2 --> D
    W -. "disk full" .-> F["OSError (not SIGBUS)"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class F failure;
```

| Situation | Before (meta + hook) | After (file-backed) |
| --- | --- | --- |
| Finalized module in RAM | meta tensors; `AlignDevicesHook(offload=True)` reloads the bundle on every forward | zero-copy views of `filebacked.safetensors`; kernel evicts and re-reads clean pages |
| Bundle layout | `state_dict()` layout (GPTQ v1 qzeros) plus `_LiveQzeroWeightsMap` to undo it in session (#4380) | live tensors stored as they are; no layout round trip |
| Loop exit | `restore_disk_offloaded_modules` / `undo_offload_to_disk` rebuild every module on CPU | nothing to restore |
| Tied `lm_head` of an offloaded embedding | retied after restore (#4597) | rebound with the embedding (`root=model`) |
| Unchanged base module | index points at source bytes; hook reads them | tensors are views of the source shard directly |
| Checkpoint capture | could reuse `module.safetensors` | backing file is named `filebacked.safetensors`, never reused as a checkpoint |
| Run directory | kept while hooks read it | kept while file-backed modules map it; released with the model |
| Disk full while writing | partial bundle | `OSError` before any page is mapped |

## Loop exit

```mermaid
flowchart TD
    L["ModuleLooper.loop / WeightOnlyLooper.loop: _loop_impl() returns"] --> Q["restore_* steps find no hooks and no meta: no-ops"]
    Q --> W{"WeightOnlyLooper?"}
    W -- yes --> M["_materialize_meta_base_modules(strict=True)<br/>shell_module_materialize + replace_inference_parameters"]
    W -- no --> R
    M --> R["_materialize_remaining_meta_modules()<br/>shell_direct_meta_materialize for non-quantized modules still on meta"]
    R --> T["_retie_shared_embeddings (#4597)"]
    T --> V["ensure_version_counters(model) (#4572)"]
    V --> K["BaseQModel.quantize: rehome_quantized_kernel(self)"]
    K --> D["in-session model: CPU (file-backed) tensors, no hooks"]
    R -. "module still owns meta tensors" .-> F2["RuntimeError: reload the saved checkpoint"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class F2 failure;
```

During the loop the weight-only looper now always runs `post_quantize()` on a
finished layer. `move_module_to_cpu_pinned` leaves meta placeholders alone, so
the disk-offloaded packed modules are untouched while the layer norms move to
CPU with the rest of the model.

## Requantize restores the loaded placement

`requantize(embed_quant_config=...)` is not a fresh quantize: its decoder
layers were loaded from a checkpoint, and the loop only replays them before
`_rehome_requantized_endpoints` restores their original placement. The
post-quantize CPU state is therefore transient and must not choose the
in-session kernel. `_requantize_embeddings` records the placement first and
resolves the kernel for that final device before the replay (#6197).

```mermaid
flowchart TD
    A["requantize(embed_quant_config=...)"] --> B["snapshot module placement"]
    B --> C["_requantize_final_device<br/>first loaded quant-linear device"]
    C --> D{"loaded kernels support the final device?"}
    D -- "yes" --> E["keep the loaded kernel"]
    D -- "no: checkpoint layout" --> F["select_in_session_quant_linear(qcfg, final_device)<br/>switch before the replay"]
    D -- "no: kernel-private layout" --> X["RuntimeError before the replay<br/>reload guidance"]
    E --> G["quantize(): replay and pack endpoints"]
    F --> G
    G --> H["rehome uses the recorded final device<br/>not the loop's CPU probe"]
    H --> I["_rehome_requantized_endpoints restores placement"]
    I --> J["in-session forward"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

| Situation | Before | After |
| --- | --- | --- |
| CUDA AWQ load (`AwqMarlinLinear`), `requantize(OUTPUT)` | The loop left layers on CPU, the post-loop probe required CPU support, and the run raised after the full replay | The recorded CUDA placement is used; the loaded Marlin layers keep their kernel and are restored to CUDA |
| CPU load with a checkpoint-layout CUDA-only AWQ kernel | Same post-loop failure | The kernel switches to the portable reader before the replay |
| CPU load with a repacked Marlin/Machete/Swordfish/ExLlamaV2 kernel | Reinterpreted as the portable kernel (wrong layout) or failed late | Refused before the replay; reload the checkpoint on a device the kernel supports |

## Before and after

| Mechanism | Before | After |
| --- | --- | --- |
| Packed modules at loop exit | Stayed meta behind the offload hook; only base modules were restored (`gptqmodel/looper/module_looper.py:1905` at `f12b66f68`). Every forward re-read 912 tensors from the bundles | `restore_disk_offloaded_modules` materializes them on CPU and removes the hooks |
| `model.to("cuda")` | `NotImplementedError: Cannot copy out of meta tensor` | Works |
| Wrapper teardown (`del model; gc.collect()`) | The run-directory finalizer deleted bundles the HF model still read: `FileNotFoundError .../module.safetensors` | Nothing reads the bundles; the finalizer still deletes them ([#4368]) |
| Kernel rehome (AWQ/QQQ/GGUF/GPTQ TRITON) | `rehome_quantized_kernel` found every `qweight` on meta and returned early (`gptqmodel/models/base.py:628`); AWQ ran `gemm_forward_fp32_reduce` on CPU | `qweight` is on CPU, so the module switches to `AwqTorchLinear` / `QQQTorchLinear` / `GGUFTorchLinear` / `TorchLinear` |
| Hook removal | hook removal restores `module.forward = module._old_forward`, pinning the pre-switch class's bound forward (`gptqmodel/utils/offload.py:1242` at `f12b66f68`) | `_drop_restored_class_forward` removes that instance attribute |
| Weight-only layer norms | `post_quantize()` skipped when offload was on (`gptqmodel/looper/weight_only_looper.py:1223` at `f12b66f68`): norms stayed on `cuda:0`, embeddings on CPU | `post_quantize()` always runs |
| Base modules from the lazy source | Materialized as inference tensors; `model.to()` raised `Inference tensors do not track version counter` | `replace_inference_parameters` rebinds them as ordinary parameters |
| Untied `lm_head` with the lazy shell | Stayed on meta until `save()` | `materialize_remaining_meta_modules` loads it from the source checkpoint |

Peak memory during the loop is unchanged: modules are still offloaded as they
are finalized. Only the end state changes, and it equals the
`offload_to_disk=False` end state.

## Measured (Qwen2.5-0.5B-Instruct, RTX 4090, default offload)

"Before" is `f12b66f68`, "after" is this change. In-session = the model right
after `quantize()`. CPU NLL is one 256-token wikitext-2 test segment; "reload
CPU" reloads the saved checkpoint with `BACKEND.TORCH` on CPU, the same kernel
class the in-session model uses. PPL is wikitext-2 test, 80 raw 512-token
windows, after `model.to("cuda:0")`; the reload uses the AUTO CUDA kernel.

| Method | Before: hooks / meta / first in-session failure | After: hooks / meta | In-session CPU NLL | Reload CPU NLL (max logit diff) | In-session PPL (cuda) | Reload PPL (cuda, AUTO) |
| --- | --- | --- | --- | --- | --- | --- |
| GPTQ v1 (asym) | 168 / 912 / `.to()`: cannot copy out of meta | 0 / 0 | 3.01487 | 3.01487 (0.0) | 20.0945 | 20.1028 |
| GPTQ v2 (asym) | 168 / 912 / same | 0 / 0 | 3.01487 | 3.01487 (0.0) | 20.0945 | 20.1028 |
| AWQ GEMM | 168 / 744 / `gemm_forward_fp32_reduce` on CPU | 0 / 0 | 3.15779 | 3.15779 (0.0) | 23.5629 | 23.5649 |
| FP8 | 168 / 408 / norms on `cuda:0`, rest on CPU | 0 / 0 | 2.89791 | 2.89791 (0.0) | 18.7225 | 18.7299 |
| GGUF Q4_K | 168 / 240 / norms on `cuda:0` | 0 / 0 | 2.99465 | 2.99465 (0.0) | 20.7839 | 20.7917 |
| RTN | 168 / 912 / norms on `cuda:0` | 0 / 0 | 3.27720 | 3.27720 (0.0) | 24.8144 | 24.7993 |
| QQQ (bf16) | 168 / 576 / `.to()`: cannot copy out of meta | 0 / 0 | 3.09397 | see note | 21.1721 | 21.1749 |

After the change every method also survives `del model; gc.collect()` with the
HF module kept alive: the run directory is gone and the forward is bitwise
unchanged. QQQ in-session numbers equal the `offload_to_disk=False` control
exactly (3.09397 / 21.1721); its reload differs from both by the same amount
with or without offload, so that gap is not an offload effect.

## Resume and unquantized layers

Two states used to survive the loop exit and break the in-session model without
an error. Both are now part of the same contract.

```mermaid
flowchart TD
    A["quantize(checkpoint=...) resumes"] --> B["restore_packed_module -> meta packed module"]
    B --> C["write per-attempt index.json"]
    C --> D["attach_disk_offload_hook: same hook a fresh offload installs"]
    D --> E["loop exit: restore_disk_offloaded_modules(strict=True)"]
    E --> F["packed tensors on CPU"]
    E -. "index or bundle unreadable" .-> X["RuntimeError: reload the saved checkpoint"]

    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class X failure;
```

A resumed packed module is meta with no hook, so the #4498 restore never saw
it. `attach_disk_offload_hook` registers it with the existing bundle; because
the module was already meta when the hook attached, its recorded original
devices are rewritten to CPU so detaching actually reloads the tensors.

```mermaid
flowchart TD
    P["pre_quantize materializes unquantized layers under inference_mode"] --> Q["post_quantize: param.data = cpu_copy"]
    Q --> R{"is_inference or version counter usable"}
    R -- "no: plain forward fails" --> S["ensure_version_counters at loop exit"]
    S --> T["fresh Parameter per aliased old object"]
    R -- yes --> U["untouched"]

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class S bad;
```

`param.data = ...` clears the inference flag but not the unusable state, so
the predicate is "the version counter can be read", not `is_inference()`.
Aliased parameters keep their aliasing: every owner of one old object is
rebound to the same replacement.

## Failure contract

| Situation | Behavior |
| --- | --- |
| A hooked module cannot be restored (bundle missing or unreadable) | `RuntimeError` telling the caller to reload the saved checkpoint |
| A non-quantized module stays on meta after source materialization and re-tie | `RuntimeError` telling the caller to reload the saved checkpoint (previously logged only, which led into a partial `.to()` and a CUDA device-side assert) |
| Tied `lm_head` after base-module materialization | Re-tied to `embed_tokens`; never read from the checkpoint, which does not store it (#4597) |
| Unquantized parameters without a version counter | Rebound at loop exit; in-session forward and `.to()` work (#4572) |
| EXL3 reference-offloaded packed modules (`offload_to_safetensors_reference`) | Not hooked, so not restored; they remain an export-only path ([reference offload](safetensors-reference-offload.md)) |
| `rehome_quantized_kernel` finds no CPU kernel for the format | Unchanged: `RuntimeError` with reload guidance |

## GPTQ TRITON portable reader

`BACKEND.TRITON` packs GPTQ with `TritonV2Linear`, whose declared devices are
CUDA-only. The packed buffers use the GPTQ checkpoint layout that `TorchLinear`
reads, so the in-session rehome switches the finished layers to `TorchLinear`
(#6170). It resolves `BACKEND.GPTQ_TORCH` explicitly instead of AUTO's CPU
kernel: `TorchCpuAvx512Linear` builds a different runtime layout in
`__init__`, which a class swap cannot install.

```mermaid
flowchart TD
    A["quantize(backend=BACKEND.TRITON) finishes<br/>packed GPTQ layers on cpu"] --> B["rehome_quantized_kernel"]
    B --> C{"every module supports the final device?"}
    C -- yes --> D["keep the packed kernel"]
    C -- "no: TritonV2Linear on cpu/rocm" --> E["select_in_session_quant_linear(qcfg, device, GPTQ_TORCH)"]
    E --> F["TorchLinear<br/>same packed layout"]
    F --> G["_switch_quant_linear_class<br/>packed buffers unchanged"]
    G --> H["in-session forward, save(), reload"]
    E -. "no portable GPTQ kernel" .-> X["RuntimeError: reload guidance"]
    style X fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

W4A activation policies (`w4afp8`, `w4a_nvfp4`) keep their own CUDA-only
kernel and are not rehomed: a plain GPTQ class swap would drop the activation
arithmetic. Those checkpoints keep the loader's W4A guidance.

## AWQ portable readers for the GEMV layouts

The native GEMV, GEMV_FAST and LLM_AWQ kernels are CUDA-only. GEMV has a
portable Triton reader for ROCm; GEMV_FAST and LLM_AWQ have portable Torch
readers for CPU and ROCm (#4736, #5109). AUTO finds no kernel of its own for
those layouts on a CPU or ROCm target, so `select_quant_linear()` then picks
the layout's `PORTABLE_FALLBACK` reader, and only when that reader declares
every family the target resolves to. These readers are explicit-only
(`SUPPORTS_FORMATS` priority `0`), so the AUTO order on a family that has its
own kernel does not change.

```mermaid
flowchart TD
    A["quantize() finishes<br/>packed AWQ layers on cpu"] --> B["rehome_quantized_kernel"]
    B --> C["select_in_session_quant_linear(qcfg, cpu)"]
    C --> D{"AUTO CPU kernel<br/>for the format?"}
    D -- "GEMM" --> E["AwqTorchLinear"]
    D -- "no" --> F{"PORTABLE_FALLBACK<br/>reader for the target?"}
    F -- "GEMV" --> G["AwqGEMVTorchLinear (#4554)"]
    F -- "GEMV_FAST" --> H["AwqGEMVFastTorchLinear (#4736)"]
    F -- "LLM_AWQ" --> I["LLMAwqTorchLinear (#4736)"]
    F -- "none" --> X["RuntimeError: reload guidance"]
    E & G & H & I --> S["_switch_quant_linear_class<br/>packed buffers unchanged"]
    S --> T["in-session forward, save(), AUTO reload on cpu"]
    style X fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

| Format | Before | After |
| --- | --- | --- |
| `FORMAT.GEMV` | `AwqGEMVTorchLinear` (#4554) | Unchanged |
| `FORMAT.GEMV_FAST` | `ValueError: No valid quant linear` -> `RuntimeError` after calibration; nothing saved | `AwqGEMVFastTorchLinear`; quantize -> save -> reload completes |
| `FORMAT.LLM_AWQ` | Same `RuntimeError` (`LLMAwqLinear`) | `LLMAwqTorchLinear`; quantize -> save -> reload completes |
| GEMV_FAST / LLM_AWQ quantize on a CPU-only host | Refused before calibration (`AwqGEMVFastLinear does not support device: DEVICE.CPU`) | Packs with `BACKEND.AWQ_TORCH`; the checkpoint keeps the requested format |
| GEMV_FAST / LLM_AWQ quantize or load on ROCm | Refused before calibration: AUTO raised `No valid quant linear`, `AWQ_TORCH` refused `DEVICE.ROCM`, and `AWQ_GEMV_TRITON` does not declare these formats (#5109) | `awq_gemv_fast_pack_backend` resolves AUTO to `BACKEND.AWQ_TORCH`; the portable reader packs, runs in-session and serves the AUTO reload |

[#4368]: https://github.com/ModelCloud/GPTQModel/issues/4368
[#4380]: https://github.com/ModelCloud/GPTQModel/issues/4380
[#4450]: https://github.com/ModelCloud/GPTQModel/issues/4450
[#4572]: https://github.com/ModelCloud/GPTQModel/issues/4572
[#4562]: https://github.com/ModelCloud/GPTQModel/issues/4562
[#6170]: https://github.com/ModelCloud/GPTQModel/issues/6170
[#6197]: https://github.com/ModelCloud/GPTQModel/issues/6197
[#4597]: https://github.com/ModelCloud/GPTQModel/issues/4597
