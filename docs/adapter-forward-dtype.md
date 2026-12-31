# LoRA adapters and the forward-dtype contract

`contracts/kernel/forward-dtype.md` freezes a module's activation dtype at the
first forward (K1) and forbids parameter/buffer dtype changes afterwards (K2).
`Lora` is not a kernel module, but it is applied inside one: `apply()` runs on
every forward of the layer that owns it, so it follows the same rule.

## Alignment happens once

| bind site | dtype source | when the projections are aligned |
| --- | --- | --- |
| dense `nn.Linear` (`utils/model.py`) | `weight.dtype` | `post_init` |
| quantized linear (`BaseQuantLinear.post_init`) | model dtype at `optimize()`; otherwise the first activation | `optimize()` before tracing, else the first eager forward |

`Lora.post_init(..., dtype=...)` casts `lora_A`/`lora_B` once and records
`_forward_dtype`. A float64 export is still narrowed to float32. Without a dtype
hint the first eager forward aligns the projections and records the lock; while
`torch.compile` is tracing, the lock is checked but not recorded, matching
`ForwardDtypeLockMixin`.

A quantized linear does not know its activation dtype when the adapter is
bound, and the first eager forward is where it used to align. Under
`optimize()` that first forward is traced by dynamo, where the adapter refuses
to cast (#6109). `BaseQModel.optimize()` therefore resolves the model dtype and
calls `Lora.align_forward_dtype()` for every attached adapter before it
installs the compiled forward. That is still before any forward, so the cast is
allowed by K1/K2 and the traced graph only consumes matching projections. An
adapter already locked to another dtype raises there instead of changing dtype
after a forward.

After the lock, a forward whose activation dtype differs raises instead of
re-casting:

```console
RuntimeError: Adapter: LoRA projections are locked to `torch.bfloat16` after the
first forward, but the activation is `torch.float16`. Cast the model and its
adapter before the first forward instead of switching dtype later
(contracts/kernel/forward-dtype.md, K1/K2).
```

Device moves stay allowed: `apply()` moves the projections with the module,
which changes no dtype (`lora_A`/`lora_B` are plain attributes, so a module
`.to(device)` does not carry them).

## Scale folding

`_fold_scale_into_b()` multiplies `lora_scale` into `lora_B` only when the fold
survives the dtype the module runs in. The dtype is the bind-time one when
known; a dtype hint that is not the storage dtype is validated through that
dtype. Without a hint the conservative FP16 bound is kept, because the first
forward may pick FP16 and a value finite there is finite in the wider FP32/BF16
activations.

## Why `optimize()` stays off

`TorchLinear.post_init` calls `optimize()` for every module, and that method
forwards to the adapter. Enabling compilation here would compile one adapter per
layer at load time; that needs its own measurement. The cast removal is the
prerequisite, not the decision.

## Quantized linear output order

The shared output helpers in `gptqmodel/nn_modules/qlinear/_adapter_output.py`
replace per-backend adapter calls. The backend still chooses which input
coordinates the adapter sees and when its base rounds. An active binding runs
once on that input and the reduced base. The helpers retain no tensors.

| Producer | Before the binding | After the binding |
| --- | --- | --- |
| AWQ native GEMV, GEMV_FAST and Triton GEMV | Add pending bias to the owned wide accumulator and round to the original input dtype | Preserve the adapter result |
| AWQ GEMM and ExLlamaV2 AWQ | Receive an already biased result and restore input precision | Preserve the adapter result |
| Portable Torch AWQ | Keep the biased base at FP32 or wider, preserving an FP64 bias or GEMM decode | Restore the input dtype once |
| Torch fused GPTQ and AWQ | Keep the fused or fallback base precision | Restore FP32 for FP32 input |
| Machete and Marlin | Consume the backend result including any bias | Preserve the adapter result |

The portable AWQ GEMM and Torch GPTQ dense fallback share a column-major
activation layout for the measured wide-output ROCm prefill shapes. This
layout changes the base GEMM's operands' strides. LoRA receives the original
activation.

Only the GEMV family passes a pending bias. Its result buffer must be writable
and have enough precision for the addition. A biased result from other paths
must never receive a second bias. The adapter must receive the original
activation even if a native path uses an FP16 temporary for the base kernel.
