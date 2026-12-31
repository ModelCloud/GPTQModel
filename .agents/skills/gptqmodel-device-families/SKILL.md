---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-device-families
description: Keep NVIDIA and AMD support explicit when editing GPT-QModel device selection, model loading, placement, hardware checks, or quant-linear SUPPORTS declarations.
---

# Explicit GPU families

## At a glance

Choose kernels using explicit hardware families, not Torch's spelling of a
device. Preserve the concrete ordinal for placement. The family resolver is
in `gptqmodel/models/_const.py`; use `gptqmodel/utils/importer.py` for
selection and `gptqmodel/utils/torch.py` at the Torch boundary.

| Context | NVIDIA | AMD ROCm |
| --- | --- | --- |
| GPT-QModel support family | `DEVICE.CUDA` | `DEVICE.ROCM` |
| Torch runtime device | `torch.device("cuda:N")` | `torch.device("cuda:N")` under HIP |
| Runtime identification | CUDA build, no HIP | `torch.version.hip is not None` / centralized `IS_ROCM` |

`torch.cuda.is_available()`, `tensor.is_cuda`, and `device.type == "cuda"`
identify the runtime API, not NVIDIA hardware. Do not use them alone to choose
an NVIDIA kernel. Fold the HIP distinction into the family resolver and use
explicit families in GPT-QModel logic.

## Declarations and selection

- Each concrete kernel owns its `CONSTRAINTS.devices` hardware declaration.
  `[DEVICE.CUDA]` declares NVIDIA only; `[DEVICE.CUDA, DEVICE.ROCM]` declares
  both. `[DEVICE.ALL]` is appropriate for genuinely portable implementations.
  Keep declarations static; do not rewrite `DEVICE.CUDA` to ROCm in a support
  list based on the host. Consumers normalize requests, not declarations.
- Preserve `DEVICE.ROCM` in family-valued configuration such as
  `quantize_config.device`. Do not store `DEVICE.CUDA` just to satisfy a Torch
  API that rejects the string `"rocm"`.
- Use `gptqmodel.models._const.normalize_device()` for a family-only decision. On HIP it
  maps runtime `"cuda"`, `"cuda:N"`, ordinal and Torch-device inputs to ROCm.
  For backward compatibility it also normalizes a `DEVICE.CUDA` *request* on
  HIP; new AMD-facing callers should request `DEVICE.ROCM` explicitly.
- Use the selector helpers in `gptqmodel/utils/importer.py` when a concrete device or a
  device map is needed. Preserve ordinals for placement, capability checks and
  validation-cache keys. Do not replace `cuda:3` with a family and reconstruct
  it later as device 0. Never infer a family with `DEVICE(tensor.device.type)`.
- Keep `CONSTRAINTS.bits`, group sizes, dtypes, formats, shape constraints and
  platform declarations consistent with each supported implementation. A family
  match is necessary but insufficient: validate architecture restrictions on
  every selected device. For example, AllSpark HIP supports RDNA4 gfx1200/1201;
  a supported current GPU does not make a selected gfx942 target supported.
- Derive AMD architecture restrictions from `gcnArchName`/the architecture
  helpers. HIP's `get_device_capability()` tuple is not an NVIDIA SM version.
- Do not expand ROCm support solely because code uses Torch or Triton. Check
  native extensions, inline PTX/CUTLASS, architecture-specific Triton paths,
  dependencies and numerical evidence. An unvalidated backend may remain
  NVIDIA-only even if some primitives appear portable.

## Torch boundaries and mixed GPU systems

Use `gptqmodel.utils.torch.as_torch_device()` when passing a family enum to Torch tensor
creation, moves, streams, or other execution APIs. It maps `DEVICE.ROCM` to the
HIP runtime's `cuda` spelling and leaves families indexless so the current
device context remains effective. Explicit Torch devices retain their ordinal.
`DEVICE.to_torch_device()` intentionally defaults accelerator families to
ordinal 0; use it only when that default is explicitly desired. Family-wide
thread-pool locks must cover all devices of that family, not just GPU 0.

A machine may contain NVIDIA and AMD GPUs, but its installed Torch build and
visibility settings determine the devices addressed by that process's
`cuda:N`. Do not infer the active vendor from the physical host or treat the
same ordinal as identifying the same physical GPU across CUDA and HIP builds.
`DEVICE.ROCM` does not create a Torch `rocm:N` namespace or let a CUDA-only
Torch build execute on AMD. Keep the intended family explicit, resolve actual
placement against the active runtime, and reject unsupported placement instead
of silently treating one vendor as another. Static kernel-support inspection
may inspect either family without executing on it.

For hardware decisions, prefer:

```python
family = normalize_device(tensor.device)
if family == DEVICE.ROCM:
    # AMD-specific implementation or architecture validation
    ...
```

For placement, preserve the target separately:

```python
target = torch.device("cuda:1")  # runtime ordinal, not a vendor declaration
family = normalize_device(target)
# Select a kernel that declares family; retain target for placement.
module = move_to(module, target)
```

## Validation

Update `tests/test_rocm_kernel_contracts.py` when adding or changing a kernel's
hardware contract. Its audited inventory covers every registered quant-linear
and the role-only embedding kernel. Exercise HIP aliases, explicit ROCm,
NVIDIA behavior, concrete ordinals, and architecture rejection where relevant.
Mocks establish dispatch behavior; they do not establish kernel correctness.

In parametrized tests, check the concrete backend before constructing its
fixture. Use [`requires_nvidia_cuda()`](../../../tests/accelerator_gates.py)
for NVIDIA-only cases and keep portable cases active on HIP. For AVX512-BF16
classes, check `cls.cached_validate_once()` before `cls(**kwargs)` and skip
that case with the reported hardware reason on unsupported CPUs. Keep ATen
controls running. Let unexpected construction and execution errors fail.

Validate an explicit placement against the instantiated model before reading a
checkpoint. Every rule must name a module, parameter or buffer, and every tensor
must resolve to exactly one target. An unmatched rule is a typo, not an implicit
fallback to the root rule; `WeightLoader.load` must raise before it moves any
weight.

Resolve placement with the same specificity in every consumer: a tensor rule
outranks its module and the root rule during both load and dispatch, and a
module whose own tensors resolve to different targets must raise instead of
collapsing onto one device. When a placed model is moved with `.to()`, retarget
every resident execution hook to the device the tensors actually landed on, and
refuse the move before mutating anything when a hook keeps weights off the
execution device (`cpu>` / `disk>`).

For newly enabled inference paths, follow
`../gptqmodel-torch-oracle-numerics/SKILL.md`, run on actual target hardware,
and report exact hardware/runtime and any remaining gaps. Preserve packed
weight storage across repeated forwards and validate supported activation
dtypes against an independent oracle.

### Float64 work on MPS

MPS cannot hold float64 tensors. Moving the input to CPU before widening
also changes where later operations must find their operands. Run the
consumer on real MPS with the same stored values as a CPU control. Check
the returned device and dtype before moving anything back for comparison.

- For the [AWQ code bound](../../../tests/test_awq_scale_bound_skip.py),
  drive the decode-dtype product recheck after the host quotient. With
  FP16 scales `[8192, 9360]` and maximum code 7, expect bounds `[7, 6]`.
  Multiplying the host bound by the original MPS scales fails here.
- For the [EoRA eigensolve](../../../tests/test_eora.py), include retained
  and discarded modes. Follow the scaling matrices and column indices into
  the device-side product. Compare the reconstructed `B @ A` to the CPU
  result within tolerance. Individual factors can differ by sign.
