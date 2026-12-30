# CPU and offload kernel dispatch

This page covers the placement decisions that run before a quantized linear
executes: which CPU kernel may consume a checkpoint's group size, which kernel
may be selected when a `device_map` offloads layers to CPU, and how
`max_memory` budgets turn into a layer placement. It also records the two
`torch.compile` contracts that the same dispatch must preserve.

Introduced by the fix for issue #4054 (items 3-7). The AWQ CUDA kernels are
covered by the other half of that issue.

## 1. CPU int4pack kernel contracts

`TorchFusedLinear` and `TorchFusedAwqLinear` execute on CPU through
`aten::_weight_int4pack_mm_for_cpu`, which accepts only group sizes 32, 64, 128
and 256. A per-channel checkpoint (`group_size = -1`) is packed as one group per
input row, so its resolved group size is `in_features` (896 for Qwen2.5-0.5B).

The declarations used to list `[-1, 16, 32, 64, 128]` for both CPU and XPU.
`TorchAtenLinear` correctly rejected 16 and -1, so AUTO skipped it and selected
`TorchFusedLinear`; the load succeeded and the first forward raised inside the
aten op.

```mermaid
flowchart TD
    A["select_quant_linear(AUTO, device=CPU)"] --> B["validate_candidate(TorchFusedLinear)"]
    B --> C["TorchFusedLinear._validate"]
    C --> D{"normalize_device(device)<br/>is DEVICE.CPU?"}
    D -- "no" --> E["keep declared XPU sizes<br/>-1 and 16 remain valid"]
    D -- "yes" --> F["_validate_cpu_int4pack_group_size"]
    F --> G{"group_size == -1?"}
    G -- "yes, in_features known" --> H["resolved = in_features"]
    G -- "yes, in_features unknown" --> I["defer to per-module validation"]
    G -- "no" --> J["resolved = group_size"]
    H --> K{"resolved in<br/>32, 64, 128, 256?"}
    J --> K
    K -- "yes" --> L["kernel remains a candidate"]
    K -- "no" --> M["NotImplementedError<br/>CPU int4pack rejects the size"]
    I --> L
    style M fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

`select_quant_linear` then falls through to the next AUTO candidate
(`TorchCpuAvx512Linear` for g16, `TorchLinear` for a per-channel group). An
explicit `backend="gptq_torch_fused"` now fails at selection with the resolved
size instead of failing on the first forward.

### Output width

The same CPU op also requires the packed row width to be a multiple of 16
(`aten::_convert_weight_to_int4pack_for_cpu` rejects any other `N`).
`TorchAtenLinear` and `TorchAtenAwqLinear` are CPU-only, so they declare
`SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [16]`
(`torch_aten_kernel.py:101`). `TorchFusedLinear` and `TorchFusedAwqLinear`
also serve XPU, whose packer only needs the nibble pack factor of 8; they keep
the `[8]` declaration and apply the CPU-only 16-wide check in
`_validate_cpu_int4pack_out_features` (`torch_fused.py:45`).

### `group_size == in_features`

`GroupedQuantLinear._validate` allows `group_size == in_features` so a
per-channel checkpoint can express its resolved group without listing every
input width (`qlinear/__init__.py:1023`). That escape also let a checkpoint
with `group_size = 512` and `in_features = 512` reach the aten op, whose
contract is still only 32/64/128/256. `TorchAtenLinear._validate`
(`torch_aten_kernel.py:117`) now re-applies
`_validate_cpu_int4pack_group_size` to the resolved size, so the selector
falls through instead of loading a layer that fails on its first forward.

```mermaid
flowchart TD
    A["create_quant_layer(AUTO, CPU)"] --> B["validate_quant_linear(candidate)"]
    B --> C["_validate_shape_constraints"]
    C --> D{"out_features divisible by<br/>declared divisor?"}
    D -- "no" --> E["NotImplementedError<br/>try the next AUTO candidate"]
    D -- "yes" --> F["kernel _validate"]
    F --> G{"class uses the<br/>aten int4pack op?"}
    G -- "no, AVX512 subclass" --> H["keep its wider<br/>group-size contract"]
    G -- "yes" --> I["_validate_cpu_int4pack_group_size"]
    I --> J{"resolved group size<br/>in 32, 64, 128, 256?"}
    J -- "no" --> E
    J -- "yes" --> K["_validate_cpu_int4pack_out_features"]
    K --> L{"device is CPU and<br/>out_features % 16 == 0?"}
    L -- "no" --> E
    L -- "yes" --> M["candidate accepted"]
    E --> N["next candidate"]
    N --> B
    style E fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style M fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

The same contracts are copied to the AWQ kernels because they execute the
same packed op (`torch_aten_kernel_awq.py`, `torch_fused_awq.py`).

| Mechanism | Before | After |
| --- | --- | --- |
| Aten output width | `SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]` (`torch_aten_kernel.py:82` at 6c3421c) | `[16]`, enforced before construction |
| Fused output width | `[1]` for CPU and XPU | `[8]` plus a CPU-only 16-wide check |
| `group_size == in_features` | accepted by the base escape, rejected later by ATen | rejected during selection |
| AVX512 group size | inherited from `TorchAtenLinear` | still owns `[16, 32, 64, 128, 256, 512]` |

### Empty CPU projections

`TorchAtenLinear`, `TorchAtenAwqLinear`, `TorchFusedLinear`,
`TorchFusedAwqLinear`, and the two AVX512 variants use
`BaseQuantLinear.empty_linear_output` for CPU inputs with zero rows or
projections with zero output columns. The result keeps the input's leading
dimensions, dtype and device. The shared path applies the adapter once and
connects the input and trainable scales and bias to backward.

| Forward | Previous behavior | Empty-output path |
| --- | --- | --- |
| No rows, checkpoint layout, inference eligible | Prepare the packed layout and call the fused kernel | Prepare the packed layout and return the empty result |
| No rows, established layout or dense path | Call the fused kernel or decode weights | Return the empty result immediately |
| Present rows and zero input columns with a nonzero output width | Fail while reshaping | Reject the geometry before decode |

`empty_forward_needs_inference_layout` lets a cold, inference-eligible
zero-row call reach the existing packed layout setup. That call still
finishes before dense weight dequantization or multiplication. The next
same-dtype inference call can use the packed buffers without changing their dtypes. See the
[forward dtype contract](../contracts/kernel/forward-dtype.md).

Runtime scratch for the biased epilogues, casting int4pack op, dense runtime
decoders and AVX512 unpack windows is bounded; see
[portable CPU int4pack forward and decode scratch](kernel-scratch-lifecycle.md#portable-cpu-int4pack-forward-and-decode-scratch)
and [bounded checkpoint decode and tiled AVX512 unpack](kernel-scratch-lifecycle.md#bounded-checkpoint-decode-and-tiled-avx512-unpack).

### `dequantize_model` contract

`TorchAtenLinear.dequantize_model` and `TorchFusedLinear.dequantize_model`
used to build `nn.Parameter(module.bias)` even when the quantized layer had no
bias. `nn.Parameter(None)` is a shape-`[0]` tensor, so every bias-less layer
(all of Llama, for example) failed in forward. Both functions now pass
`bias=module.bias is not None` to `nn.Linear` and only wrap a real tensor.
They also keep the checkpoint scale dtype instead of forcing FP16, matching
`TorchLinear.dequantize_model`.

### Kernel `optimize` signature

`BaseQModel.optimize` forwards `(backend, mode, fullgraph)` to every quantized
module. `TorchAtenLinear`, `TorchFusedLinear`, `TorchFusedAwqLinear`,
`TorchAtenAwqLinear` and `TorchInt8Linear` overrode `optimize(self)` with no
parameters, so `model.optimize()` raised `TypeError` before compiling any CPU
AUTO model. The overrides now match the base signature and forward all three
options to `super().optimize(...)`.

```mermaid
flowchart TD
    A["model.optimize(backend, mode, fullgraph)"] --> B["find_modules(BaseQuantLinear)"]
    B --> C["module.optimize(fullgraph=False,<br/>backend=..., mode=...)"]
    C --> D{"CPU kernel override<br/>accepts the keywords?"}
    D -- "before" --> E["TypeError:<br/>unexpected keyword fullgraph"]
    D -- "after" --> F["BaseQuantLinear.optimize"]
    F --> G["model-level torch.compile"]
    style E fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style G fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

## 2. CPU-offload device maps

`normalize_device_device_map` deliberately ignores CPU map entries when it picks
the accelerator family for kernel validation. The loader then runs
`gptqmodel_post_init` while the CPU-mapped layers are still on CPU; the `CpuOffload` hook
moves them to the execution device only for `forward`
(`simple_dispatch_model` -> `cpu_offload_with_hook`).

Two placement rules keep that path runnable (#4866):

* A tied group is never split across devices. `retie_parameters` rebinds the
  whole group to one tensor, so a map with `lm_head` on `cpu` and
  `model.embed_tokens` on the accelerator would put the shared weight on CPU
  while the embedding's `AlignDevicesHook` kept moving `input_ids` to the
  accelerator. The group follows the accelerator of its GPU member, and the
  hooks share one materialized copy per device through the hooks'
  `tied_params_map`.
* A module with no parameters (rotary embeddings) cannot carry
  `CpuOffload.pre_forward`, which reads `next(module.parameters())`. Such a
  module mapped to `cpu` stays on `main_device` with an `AlignDevicesHook`
  instead, the same choice `max_memory` makes for structural modules.

A CUDA-only kernel such as `MarlinLinear` or `ExllamaV2Linear` needs CUDA during
`post_init`, so it cannot serve that map. `TritonV2Linear` is CUDA-only for
execution but its `post_init` only validates `g_idx` bounds with Torch ops, so
it remains valid.

```mermaid
flowchart TD
    A["_load_quantized(device_map)"] --> B["_device_map_uses_cpu(explicit_device_map)"]
    B --> C{"any CPU entry, or a cpu<br/>max_memory budget?"}
    C -- "no" --> D["cpu_offload = False"]
    C -- "yes" --> E["cpu_offload = True"]
    E --> F["make_quant(..., cpu_offload=True)"]
    F --> G["select_quant_linear(..., cpu_offload=True)"]
    G --> H{"SUPPORTS_DEVICES contains<br/>CPU or DEVICE.ALL?"}
    H -- "yes" --> I["kernel is post_init-safe"]
    H -- "no" --> J{"SUPPORTS_CPU_OFFLOAD?"}
    J -- "yes" --> I
    J -- "no" --> K["reject candidate<br/>cannot run post_init on CPU"]
    style K fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

`SUPPORTS_CPU_OFFLOAD` is a separate declaration from `SUPPORTS_DEVICES`. It is
`True` on `TritonV2Linear` and `AwqGEMMTritonLinear`; the default on
`BaseQuantLinear` is `False` (fail closed). An explicit `gptq_marlin` or
`gptq_exllamav2` request with a CPU-offload map raises with the same message.

### Kernel declarations that pick the post-init, offload and pack route

Processors pass the new kernel and the original layer directly to
`pack_module(module, layer, name=name, scales=scales, zeros=zeros, g_idx=g_idx, quant=quant)`.
The kernel class determines the packing arguments. The processor owns any
parent lock and installs the kernel only after packing succeeds.

`gptqmodel_post_init`, `_reselect_offloaded_marlin_kernels`,
`_offload_replacement_class` and `pack_module` read class attributes declared
on `BaseQuantLinear`. They do not test kernel classes or `QUANT_TYPE` names.

| Declaration (default) | Set by | Read by |
| --- | --- | --- |
| `POST_INIT_SCRATCH_SPACE` (`False`) | `ExllamaV2Linear`, `AwqExllamaV2Linear` | `gptqmodel_post_init` sizes one `ScratchSpace` per device and calls `post_init(scratch_space=...)`. Only the AWQ kernel (`METHOD.AWQ` in `SUPPORTS_METHODS`) is sized from `max_input_length`/`awq_batch_size`. |
| `POST_INIT_REFRESHES_OFFLOAD_SNAPSHOT` (`False`) | `MarlinLinear`, `AwqMarlinLinear` | `gptqmodel_post_init` calls `_post_init_cpu_offloaded_marlin` (#5022) |
| `OFFLOAD_REPLACEMENT` (`None`) | `MarlinLinear`, `AwqMarlinLinear` | the HF bridge reselection (#6152), below: `(method, live format, accepted module.format values, CPU backend, accepted kernels)` |
| `PACK_ARGS` (`()`) | `AWQuantLinear` and `AWQBitBlasKernel`: `scales, zeros, g_idx`; `QQQLinear`: `scales, s_extra` | `pack_module` calls `module.pack(linear, **those tensors)`. Empty means the `pack_impl` choice. |

```mermaid
flowchart TD
    A["gptqmodel_post_init: each BaseQuantLinear"] --> B{"POST_INIT_SCRATCH_SPACE?"}
    B -- "yes" --> C["post_init(scratch_space=model.device_tensors[device])"]
    B -- "no" --> D{"POST_INIT_REFRESHES_OFFLOAD_SNAPSHOT?"}
    D -- "yes" --> E["_post_init_cpu_offloaded_marlin"]
    D -- "no" --> F["_post_init_offloaded<br/>payload probe below"]
    style C fill:#d1e7dd,stroke:#146c43,stroke-width:2px
    style E fill:#d1e7dd,stroke:#146c43,stroke-width:2px
    style F fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

Before #6445, `gptqmodel/utils/model.py` used `isinstance` checks against
`ExllamaV2Linear`/`AwqExllamaV2Linear` and `MarlinLinear`/`AwqMarlinLinear`
in `gptqmodel_post_init` and `_reselect_offloaded_marlin_kernels`. It used a
per-class `if` chain that imported five kernels in `_offload_replacement_class`,
and `QUANT_TYPE == "qqq"` / `startswith("awq_")` / `== "llm-awq"` in
`pack_module`. Every concrete kernel kept its route. The one route that was
wrong is `AllSparkAwqLinear`'s: its `QUANT_TYPE` (`"allspark"`) never matched
the AWQ test, so it went to `pack_original`, which it does not have, and
`quantize(backend=BACKEND.ALLSPARK)` raised `AttributeError`. It now inherits
the AWQ `PACK_ARGS` and packs through its own `pack()`.
`TorchCpuAvx512AwqLinear`, `TorchFusedAwqLinear` and `TorchInt8AwqLinear`
reset `PACK_ARGS = ()`; they have no packer and are load-only.
`tests/test_kernel_post_init_declarations.py` pins every kernel class to its
route and checks that each packable AWQ kernel packs through its own `pack()`.

### The post-init payload probe

`gptqmodel_post_init` runs `post_init` for every remaining `BaseQuantLinear`.
Before that call it asks the module whether its checkpoint payload is a meta
placeholder, and only a meta layer goes through `_post_init_offloaded`. That
probe is a kernel contract, not a GPTQ attribute (#5261):

* `checkpoint_payload_tensors()` resolves the names in
  `CHECKPOINT_REQUIRED_BUFFERS` (dotted names such as VPTQ's
  `centroids.weight` are allowed) and falls back to every registered tensor
  when the declaration is empty or the live tensors are absent.
* `checkpoint_payload_is_meta()` is true when any of those tensors is a meta
  placeholder.

`CHECKPOINT_REQUIRED_BUFFERS` is the same declaration
`validate_checkpoint_qweights` uses, so the probe cannot drift from the
loader's required payload.

| Kernel family | Payload tensors |
| --- | --- |
| GPTQ / RTN (`PackedGroupedQuantLinear`) | `qweight`, `scales`, `qzeros` (+ `g_idx` with `desc_act`) |
| Marlin / AWQ Marlin | inherits the GPTQ payload |
| NF12 | `nf12_packed`, `nf12_escapes`, `nf12_exp_base` |
| QQQ | `B`, `s_channel`, `s_group` |
| VPTQ | `indices` + the live codebook / norm / permutation tensors |
| FP8 | `weight`, `weight_scale_inv` |
| BitsAndBytes | `weight` + the live quant-state tensors |
| MacaQ | `W_packed`, `W_scales`, `BH`, `pre_scale` |

```mermaid
flowchart TD
    A["gptqmodel_post_init(submodule)"] --> B["checkpoint_payload_is_meta()"]
    B --> C["checkpoint_payload_tensors()<br/>resolve CHECKPOINT_REQUIRED_BUFFERS"]
    C --> D{"any payload tensor<br/>is meta?"}
    D -- "no, resident" --> E["submodule.post_init()"]
    D -- "yes, disk-offloaded" --> F{"SUPPORTS_CPU_OFFLOAD?"}
    F -- "no" --> G["RuntimeError<br/>fail closed"]
    F -- "yes" --> H["hook.pre_forward -> post_init<br/>-> hook.post_forward"]
    style E fill:#d1e7dd,stroke:#146c43,stroke-width:2px
    style G fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style H fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

Before #5261 the first decision read `module.qweight.is_meta` directly. NF12,
QQQ, VPTQ and BitsAndBytes never register `qweight`, so every plain
single-GPU load raised
`AttributeError: '<Kernel>' object has no attribute 'qweight'` even though no
offload was involved.

```mermaid
flowchart LR
    subgraph Before["Before #5261"]
        A1["BaseQuantLinear"] --> A2["module.qweight.is_meta"]
        A2 --> A3["AttributeError for<br/>NF12 / QQQ / VPTQ / BnB"]
    end
    subgraph After["After #5261"]
        B1["BaseQuantLinear"] --> B2["checkpoint_payload_is_meta()"]
        B2 --> B3["family payload declaration"]
        B3 --> B4["resident -> post_init()<br/>meta -> offload hook"]
    end
```

A resident layer is initialized exactly once: the probe returns `False`, so
`post_init` runs in place and the layer never enters the materialize/restore
path. A disk-offloaded layer still runs `post_init` while materialized and is
returned to meta afterwards, so the offload map stays authoritative.
`_post_init_cpu_offloaded_marlin` uses the same probe for the GPTQ and AWQ
Marlin repack path.

Measured on Qwen2.5-0.5B-Instruct-GPTQ-Int4 with
`model.layers.2`/`model.layers.3` mapped to `cpu`:

| Path | Kernel | Load | Logits vs explicit `gptq_triton` |
| --- | --- | --- | --- |
| AUTO, before | `MarlinLinear` | `ValueError: GPTQ Marlin requires CUDA tensors, got cpu` | n/a |
| AUTO, after | `TritonV2Linear` | loads | bitwise equal (`rel 0.0`) |

### Transformers/Optimum selectors derive the same contract

`GPTQModel.load` is not the only entry point that can receive an offloading map.
`AutoModelForCausalLM.from_pretrained` reaches the kernels through two public
selectors that Transformers and Optimum call, and both must derive
`cpu_offload` from the map they are handed (#5022):

* `gptqmodel.utils.importer.hf_select_quant_linear` — Transformers' GPTQ
  quantizer (`GptqHfQuantizer`).
* `gptqmodel.utils.importer.hf_select_quant_linear_v2` — Optimum's
  `GPTQQuantizer.convert_model` and Transformers' AWQ `replace_with_awq_linear`.

Both selectors also need the layer width: a grouped kernel such as
`MarlinLinear` requires `in_features % group_size == 0`, and the bridge cannot
check that contract when the caller omits `in_features`. The bridge now raises
a `ValueError` that names the missing arguments and the upstream caller
instead of returning a kernel that would fail during layer replacement
(#6149). Pass `in_features` (and `out_features`) whenever the layer shape is
known.

`utils.importer.device_map_uses_cpu` is the single implementation (the native
loader's `_device_map_uses_cpu` delegates to it), and
`utils.importer.auto_cpu_offload` narrows it to AUTO: an explicit
`backend="marlin"` with a CPU-offload map stays the caller's choice, because
`_post_init_cpu_offloaded_marlin` can repack such a layer.

That repack needs a **writable in-memory** map. Transformers dispatches through
Accelerate, which attaches
`AlignDevicesHook(weights_map=PrefixedDataset(OffloadedWeightsLoader(...)))` —
not the plain `dict` the original guard accepted. `_cpu_offload_writable_storage`
unwraps the prefix and uses the loader's `state_dict` (its `index` names the
entries that live on disk and therefore cannot be rewritten). A disk-backed
entry still fails closed with the original
`CPU-offloaded Marlin requires a writable in-memory weights map.` message.

`AwqMarlinLinear` shares that post-init: it repacks AWQ weights into the Marlin
layout the same way, so before the fix it ran `post_init` on `meta` and raised
`AWQ Marlin requires CUDA tensors, got 'meta'` for every offloading map.

## 3. `max_memory` placement

`build_layerwise_device_map` used to be a fixed round-robin over every visible
accelerator. `max_memory` was accepted through `**kwargs` and never read, so a
cap such as `{0: "350MiB", "cpu": "8GiB"}` still put every module on `cuda:0`.

An indexed `device` (`"cuda:0"` or `torch.device("cuda:0")`) was converted to
`{"": device}` *after* the `device_map`/`max_memory` conflict check, so
`device="cuda:0", max_memory=...` took the explicit-map branch and silently
dropped the cap (#4068). `_normalize_explicit_placement` now decides both
inputs together: an indexed device becomes a full-model map only when there is
no memory budget; with `max_memory` the device selects the accelerator family
and the budgeted layer-wise map owns placement.

The map builder now parses the budgets, restricts the candidate devices to the
named ones, and places units in order:

```mermaid
flowchart TD
    A["GPTQModel.load(max_memory=...)"]
    A --> B["_load_quantized pops max_memory"]
    B --> C["_normalize_max_memory"]
    C --> D["ordered list of<br/>device string and byte budget"]
    D --> E["build_layerwise_device_map<br/>device_strs = budget devices"]
    E --> F["units = input embedding,<br/>each decoder layer"]
    F --> G["_module_tensor_bytes per unit"]
    G --> H["_assign_greedy_device_ids"]
    H --> I{"fits the current<br/>device budget?"}
    I -- "yes" --> J["assign, subtract bytes"]
    I -- "no, next device" --> K{"another budget?"}
    K -- "yes" --> H
    K -- "no" --> L["ValueError:<br/>max_memory cannot hold unit"]
    J --> M["head and ignored modules<br/>use remaining budgets"]
    style L fill:#f8d7da,stroke:#b02a37,stroke-width:2px
```

```mermaid
flowchart TD
    A["_load_quantized(device, device_map, max_memory)"] --> B["_normalize_explicit_placement"]
    B --> C{"explicit device_map dict<br/>and max_memory?"}
    C -- "yes" --> D["ValueError:<br/>pass one, not both"]
    C -- "no" --> E{"indexed device and<br/>no max_memory?"}
    E -- "yes" --> F["explicit_device_map =<br/>full-model map"]
    E -- "no" --> G["requested_device_map stays None"]
    G --> H["_resolve_default_layerwise_device(device)"]
    H --> I["build_layerwise_device_map<br/>max_memory=budgets"]
    F --> J["honor the explicit map"]
    style D fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style I fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

Rules that the implementation pins:

* Only devices named in `max_memory` are candidates; an unlisted GPU is never
  used.
* `device_map` as a dict and `max_memory` together are rejected instead of
  silently preferring one.
* An indexed `device` beside `max_memory` selects the accelerator family; it
  does not replace the budgeted map.
* A unit that does not fit any budget raises; a memory cap is never exceeded
  silently.
* Parameterless structural modules (rotary embeddings) stay on an accelerator
  when one is budgeted, because a CPU-offload hook has no parameter to
  move on them.

Measured with Qwen2.5-0.5B-Instruct-GPTQ-Int4 on one RTX 4090:

| `max_memory` | Before | After |
| --- | --- | --- |
| `{0: "350MiB", "cpu": "8GiB"}` | 28 modules on `cuda:0`, 0 on CPU | 16 on `cuda:0`, 12 on CPU |
| `{0: "4GiB"}` | 28 on `cuda:0` | 28 on `cuda:0` |
| `{0: "300MiB", "cpu": "20GiB"}`, `device="cuda:0"` | every module on `cuda:0` (cap dropped) | 2 modules on `cuda:0`, 18 on CPU |

## 4. `torch.compile` contracts

### TorchLinear / AwqTorchLinear bias

`matmul_fp32_reduce` used `torch.addmm(bias, x, w, out_dtype=torch.float32)`.
Inductor 2.15 cannot lower that form
(`tuned_addmm() takes 3 positional arguments but 4 were given`), so a 3-bit
GPTQ model crashed under `generate(cache_implementation="static")`.

```mermaid
flowchart TD
    A["matmul_fp32_reduce(x, weight, bias)"]
    A --> B["_wants_fp32_reduce(x)"]
    B --> C{"torch.compiler.is_compiling()?"}
    C -- "no" --> D["torch.addmm(bias.float(), flat_x, weight,<br/>out_dtype=float32)"]
    C -- "yes" --> E["torch.mm(flat_x, weight,<br/>out_dtype=float32) + bias.float()"]
    D --> F["eager rounding is bitwise<br/>unchanged from the pre-fix path"]
    E --> G["Inductor can lower the graph"]
    style G fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

The eager branch is unchanged, so the default path keeps its exact rounding.
The compiled branch is within `rtol=atol=2e-3` of eager on the tested
shapes (fp16 and bf16, 896-wide projections), and static-cache generation
matches dynamic-cache generation token for token on the Qwen checkpoint.

### W4AFP8Linear

The native CUDA launch and layout checks use tensor data pointers that
Dynamo cannot trace. `W4AFP8Linear.forward` uses `torch.compiler.disable`
to keep the launch eager inside an otherwise compiled model.

### CPU int4pack under `torch.compile`

`_cpu_int4pack_mm` casts FP16/BF16 operands to FP32 and calls
`aten::_weight_int4pack_mm_for_cpu`. Inductor fused the cast into a Pointwise
node and then could not lower the int4pack op on it (`LoweringException`). The
function is now decorated with `torch.compiler.disable`, so the cast and the op
run eagerly inside an otherwise compiled model.

```mermaid
flowchart TD
    A["TorchAtenLinear.forward / TorchFusedLinear.forward"] --> B{"biased FP16 or BF16?"}
    B -- "yes" --> C["_cpu_int4pack_mm<br/>FP32 product"]
    B -- "no" --> D["_cpu_int4pack_mm<br/>activation-dtype product"]
    C --> E["torch.compiler.disable boundary"]
    D --> E
    E --> F["aten::_weight_int4pack_mm_for_cpu<br/>eager"]
    F --> G["bias add, round once"]
    style E fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

The FP32 product that #4060 added for a biased FP16 layer is unchanged: only
the tracing boundary moved. A compiled FP16+Bias and BF16 layer therefore
still returns the finite, once-rounded result of the eager path.

## 5. HIP JIT source staging

torch's ROCm loader hipifies an out-of-tree source by writing
`<name>_hip.{hip,cpp}` next to the original. Five loaders passed checkout paths
directly, so a build mutated `gptqmodel_ext/` (the names are gitignored, which
hid it) and a read-only site-packages install could not build at all.

`TorchOpsJitExtension(stage_hip_sources=True)` copies the source root into
`<base_build_root>/_src` before the fingerprint/build, rewrites the source and
include paths to that copy, and leaves the shipped tree untouched. It is used
by `allspark_hip`, `hadamard`, `gptq_cuda`, `exllamav3` and `paro`;
`nf12_hip` and `tt_blockfloat_hip` already stage their own sources.

```mermaid
flowchart TD
    A["TorchOpsJitExtension.load()"] --> B["_resolved_sources_and_include_paths"]
    B --> C{"stage_hip_sources and ROCm?"}
    C -- "no" --> D["build from checkout paths"]
    C -- "yes" --> E["copy source root to<br/>base_build_root/_src"]
    E --> F["remap sources and include paths"]
    F --> G["torch JIT build + hipify"]
    G --> H["generated files stay in _src"]
    D --> I["generated files may land<br/>next to the checkout"]
    style I fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style H fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

## 6. Paro strided decode

`generate()` feeds `hidden_states[:, -1:, :]`, which is a strided view.
`ParoLinear.forward` packed it after #4047, but `ParoTritonLinear`
overrode `forward` and passed `x.reshape(-1, K)` to the fused rotation, which
rejects non-contiguous tensors. The Triton override now calls
`.contiguous()` on the flat activation.

```mermaid
flowchart LR
    A["hidden_states[:, -1:, :]"] --> B["x.reshape(-1, K)"]
    B --> C{"contiguous?"}
    C -- "no" --> D["RuntimeError:<br/>rotation tensors must be contiguous"]
    C -- "yes" --> E["fused rotation + Triton plan"]
    style D fill:#f8d7da,stroke:#b02a37,stroke-width:2px
    style E fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

## 7. bitsandbytes and GGUF autograd gate

The bitsandbytes ROCm Triton GEMM and the fused GGUF Triton matmuls are raw
Triton launches with no backward. Both dispatch sites now check
`torch.is_grad_enabled() and x.requires_grad` (GGUF also checks a trainable
bias) and take the differentiable path instead: the vendor bitsandbytes kernel
and `GGUFTorchLinear.forward`.

```mermaid
flowchart TD
    A["quantized linear forward"] --> B{"grad enabled and<br/>input or bias requires grad?"}
    B -- "yes" --> C["vendor bnb matmul_4bit<br/>or GGUF torch forward"]
    B -- "no" --> D["Triton fused matmul"]
    C --> E["autograd graph retained"]
    D --> F["inference fast path"]
    style C fill:#d1e7dd,stroke:#146c43,stroke-width:2px
    style E fill:#d1e7dd,stroke:#146c43,stroke-width:2px
```

## 8. Test contracts

| Test | Invariant |
| --- | --- |
| `tests/kernels/test_selection.py::test_torch_fused_cpu_rejects_group_size_the_int4pack_op_cannot_consume` | CPU g16 and per-channel 896 are rejected for TorchFused |
| `tests/kernels/test_selection.py::test_torch_fused_cpu_keeps_xpu_and_resolved_per_channel_group_sizes` | XPU keeps -1/16; a per-channel group that resolves to 128 stays valid |
| `tests/kernels/test_selection.py::test_cpu_auto_does_not_select_torch_fused_for_group_size_16` | AUTO falls through to a CPU-valid kernel |
| `tests/kernels/test_selection.py::test_auto_cpu_offload_skips_a_cuda_only_post_init` | CPU-offload maps reject CUDA-only `post_init` |
| `tests/kernels/test_selection.py::test_explicit_cuda_only_backend_rejects_a_cpu_offload_map` | explicit Marlin + CPU offload fails with guidance |
| `tests/test_layerwise_device_placement.py` | budget parsing, greedy placement, overflow, CPU detection |
| `tests/test_layerwise_device_placement.py::test_max_memory_keeps_the_indexed_device_for_the_budgeted_map` | an indexed `device` does not displace `max_memory` |
| `tests/test_cpu_kernel_optimize.py` | `model.optimize()` reaches all five CPU kernel overrides |
| `tests/test_inference_fp16_overflow.py::test_cpu_fused_layers_compile_through_the_int4pack_path` | FP16+Bias and BF16 int4pack layers compile and stay finite |
| `tests/test_hip_jit_source_staging.py` | HIP sources are staged under the build cache; no loader writes into the checkout |
| `tests/kernels/test_paro.py::test_paro_cuda_forward_packs_a_strided_activation` | both `ParoLinear` and `ParoTritonLinear` accept a strided decode slice |
| `tests/kernels/test_bitsandbytes_rocm_triton.py::test_triton_dispatch_falls_back_when_the_input_needs_grad` | M=16 grad input uses the vendor kernel |
| `tests/kernels/test_gguf_triton_bias_epilogue.py::test_grad_input_uses_the_differentiable_torch_path` | GGUF grad input uses `GGUFTorchLinear` |
| `tests/kernels/test_linear_fp32_reduce.py::test_bias_path_eager_output_is_bitwise_unchanged` | eager bias rounding is bitwise unchanged |
| `tests/kernels/test_linear_fp32_reduce.py::test_compiled_bias_path_uses_a_lowerable_gemm` | the compiled graph contains no `addmm` |
| `tests/kernels/test_w4afp8_gb10.py::test_w4afp8_linear_runs_under_torch_compile` | W4A runs inside `torch.compile` |
| `tests/test_train_mode_atomicity.py` | a failed `.train()` leaves no module in training mode |

### AVX512 bias storage and launch precision

The AVX512 FP32 epilogue reads an FP32 bias operand. GPTQ and AWQ keep the
registered checkpoint bias in its original FP16, BF16, or FP32 dtype. The
shared launch helper widens and compacts it for the call. A contiguous FP32
bias already satisfies the ABI and needs no copy.

| Stage | Previous behavior | Current behavior |
| --- | --- | --- |
| Packed layout installation | Widen the registered bias and keep a checkpoint snapshot | Detach its checkpoint mapping in the original dtype |
| AVX512 launch | Read the widened registered buffer | Read the operand from `_avx512_launch_bias` |
| Checkpoint save | Restore the saved bias view from the snapshot | Emit the registered bias |

```mermaid
flowchart LR
    A["Registered checkpoint bias"] --> B["_avx512_launch_bias"]
    B --> C["FP32 epilogue"]
    A --> D["state_dict"]
```


### AVX512 range recovery

The GPTQ and AWQ AVX512 int4 kernel normally scales FP32 sums after
reducing BF16 activations against integer residuals. An unscaled sum can
overflow even when the final output is finite. The shared `gemm_int4()`
checks BF16 inputs for subnormals before native dispatch, and checks the
native output for non-finites. Both cases use scale-before-multiply FP64
arithmetic. The retry decodes at most 128 weight columns at a time and adds
the canonical bias before converting to BF16.

The retry no longer materialises a full `[M, K]` FP64 activation or expanded
`[128, K]` zero and scale planes. It copies activation rows into one reusable
row buffer capped at 64 MiB and reuses one `[min(128, N), K]` decoded weight
tile, broadcasting each group's zero point and scale in place. Splitting only
rows keeps the K reduction and 128-column tiles identical, so the output stays
bitwise equal to the previous formulation. See
[AVX512-BF16 INT4 recovery scratch](kernel-scratch-lifecycle.md#avx512-bf16-int4-recovery-scratch).

| Resource | Value |
| --- | --- |
| Operation | Scale-before-multiply FP64 group-scaled INT4 GEMM fallback with canonical FP32 bias |
| Regimes | Any `M`; small-M decode and large-M prefill; GPTQ and AWQ group sizes 16/32/64/128/256/512 |
| Dispatch domain | `gemm_int4` when the AVX512-BF16 input contains a subnormal, or when its native output contains a non-finite value; otherwise the native AVX512 path runs |
| Layouts | Unchanged packed `qweight`, `qzeros`, `scales`, optional bias; output `[M, N]` BF16 |
| Numerics | Bit-exact against the previous FP64 recovery; row-chunked matmul preserves K reduction and 128-column tiles; bias added in FP64 before one BF16 round |
| Determinism | No atomics; fixed row-chunk and column-tile order; repeated calls are bitwise identical |
| Arch coverage | x86-64 CPU with AVX512-BF16; verified on AMD Zen 5 (Eng Sample 100-000001458-01) |
| Resources | One reusable FP64 activation row buffer capped at 64 MiB, one reusable `[min(128, N), K]` decoded tile, and call-local output; no retained scratch |
| Runtime contract | `SUPPORTS_GRAPH_CAPTURE` unchanged (`False`); no host sync or new environment switch |
| Selectability | Existing `TorchCpuAvx512Linear`/`TorchCpuAvx512AwqLinear` selection; recovery is internal to `gemm_int4` and triggered only by subnormal input or non-finite native output |

```mermaid
flowchart LR
    A["gemm_int4"] --> S{"BF16 subnormal input?"}
    S -- no --> B["AVX512 BF16 native reduction"]
    S -- yes --> E
    B --> C{"Output finite?"}
    C -- yes --> D["Return native output"]
    C -- no --> E["Decode a 128-column tile in FP64"]
    E --> F["Multiply, add bias, round to BF16"]
```
