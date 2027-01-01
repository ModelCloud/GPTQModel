# GSQ distributed collectives

`GSQDistributed` in
[gptqmodel/quantization/gsq_distributed.py](../gptqmodel/quantization/gsq_distributed.py)
coordinates staged GSQ reconstruction training over an already initialized
Gloo or NCCL process group.  It never initializes distributed execution or
changes global RNG state; the caller owns the group, device selection,
optimizer steps and barriers.

```mermaid
flowchart LR
    Q["quantizer modules"] --> S["sync_quantizers<br/>compact metadata + tile broadcast"]
    L["local gradients + loss"] --> R["reduce_update<br/>4M FP32 chunks + all_reduce"]
    P["primary callback"] --> C["primary_call<br/>descriptor broadcast + tensor tiles"]
    R --> O["optimizer.step"]
    S --> E["initial hard evaluation"]
    C --> T["replicated training state"]
```

## Operations and contracts

| Operation | Behavior and failure contract |
| --- | --- |
| `sync_quantizers(quantizers)` | Broadcasts every parameter and buffer, including nonpersistent buffers. Names are sorted; shapes, dtypes, trainability and zero-stride expansion dims must agree. Mapping order may differ. Compact zero-stride storage is preserved. |
| `reduce_update(optimizer, reported, count)` | Reduces each parameter's accumulated local-element-mean gradient and reported mean loss, weighted by `count / global_count`, before `optimizer.step()`. Missing gradients must agree; parameter order and metadata must agree. Nonfinite inputs or results raise on every rank. |
| `mean_loss(value, count)` | Returns a globally element-weighted FP64 validation mean as a Python float. |
| `check_finite(finite)` | Collective MAX on the failure flag; raises identically on all ranks. |
| `primary_call(fn)` | Runs `fn` only on group rank zero and broadcasts detached results. Supported trees are dict/list/tuple with primitive leaves and dense CPU/CUDA tensors. Dict keys must be primitives. All tensor leaves are returned on the context device; zero-stride expansions stay compact. |
| `local_call(fn)` | Runs rank-local work and synchronizes failures without sharing the result. |
| `document_indices(length, batch)` | Assigns contiguous rank chunks of every global batch; dataset length must divide by the global batch and the batch by world size. Empty datasets return an empty list. |
| `seed(seed)` | Returns a deterministic per-rank sampling seed without changing RNGs. |
| `barrier()` | Calls the process-group barrier. |

Collective metadata is checked through `_agree`, which exchanges a fixed-size
SHA-256 fingerprint and, on failure, broadcasts the first failing rank's
diagnostic before any shape-dependent tensor collective.  Tensor payloads never
cross the wire through object serialization.

## Scratch contract

Reduction chunks are bounded to 4M elements, so FP16/BF16 promotion uses a
16 MiB FP32 workspace and writes each reduced chunk directly into its
destination gradient slice.  Strided gradients stream bounded native-dtype
tiles without a full contiguous copy, and gradient strides are preserved.
Broadcast byte tiles are bounded to 16 MiB, with strided tensors streamed in
row-major tiles and compact zero-stride expansions broadcast from their compact
storage.  `primary_call` preserves compact zero-stride expansions on both sender
and receiver instead of materializing a full dense bank.

The old/new flow, measurements and regression evidence are in
[GSQ distributed collectives scratch](kernel-scratch-lifecycle.md#gsq-distributed-collectives-scratch).
The distributed arithmetic and failure regressions live in
[tests/test_gsq_distributed.py](../tests/test_gsq_distributed.py).
