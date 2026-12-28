<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Native TTNN device ownership and per-device caches

The native Tenstorrent backend opens exactly one `ttnn.MeshDevice` per process
(`gptqmodel/utils/ttnn_runtime.py`). TT-Metal permits one runtime owner per
chip, so that handle is process state, not a per-layer object: every layer and
every direct kernel helper shares it. Sharing is only safe when the handle is
the placement the caller asked for, and when every device-resident cache entry
belongs to the device that consumes it.

This page describes the three mechanisms that enforce that contract. Sections
1 and 2 were introduced by PR #4521 for issue #4484; section 3 by the fix for
issue #5846.

## 1. Reuse is a placement match, not "a handle exists"

`open_mesh(device_count, device_id, fabric, trace_region_size)` records the full
request on `TTNNMesh`: `mesh_shape`/`num_devices`, `device_id`, `fabric`, and
`trace_region_size`. `mesh_shape == ()` is a single chip, so `device_id` is where
that chip's ordinal lives.

Before the fix, the reuse branch compared chip counts only when `mesh_shape` was
non-empty and then returned the handle. A one-chip open answered a four-chip
request, and a chip-0 open answered a chip-1 request, with no error.

### Old flow

```mermaid
flowchart TD
    A["open_mesh(device_count, device_id, fabric, trace_region_size)"] --> B{"_MESH is not None"}
    B -- yes --> C{"owner matches"}
    C -- no --> R1["TTNNUnavailable: second runtime"]
    C -- yes --> D{"mesh_shape non-empty<br/>and num_devices != device_count"}
    D -- yes --> R2["TTNNUnavailable: mesh cannot serve count"]
    D -- no --> E["return _MESH<br/>requested ordinal/fabric/trace ignored"]
    B -- no --> F["validate fabric, open_device or open_mesh_device"]
    F --> G["record TTNNMesh(device, mesh_shape, fabric, owner)"]
    G --> H["return _MESH"]

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class E bad;
```

`gptqmodel/utils/ttnn_runtime.py:191` was the count guard; it was skipped
entirely for a single-chip `mesh_shape == ()`. `TTNNLinear._mesh` and
`_TTNNBlockFloatMixin._mesh` also returned `current_mesh()` directly, so a
layer's request never reached the guard at all.

### New flow

```mermaid
flowchart TD
    A["open_mesh(device_count, device_id, fabric, trace_region_size)"] --> B["normalize ints and fabric<br/>validate FabricConfig name<br/>reject device_id on a mesh"]
    B --> C{"_MESH is not None"}
    C -- yes --> D{"owner matches"}
    D -- no --> R1["TTNNUnavailable: second runtime"]
    D -- yes --> E{"num_devices, device_id,<br/>fabric, trace_region_size all match"}
    E -- yes --> F["return _MESH"]
    E -- no --> R2["TTNNUnavailable:<br/>lists every mismatched field<br/>close_mesh then reopen"]
    C -- no --> G["_reject_pjrt_owner, thermal pacing"]
    G --> H["open_device(device_id) or open_mesh_device(MeshShape)"]
    H --> I["record TTNNMesh with device_id<br/>and trace_region_size"]
    I --> F

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class R1,R2 bad;
```

Both `_mesh()` implementations now call `open_mesh` unconditionally, so a layer
whose chip count or fabric differs from the live handle fails closed instead of
being placed on the wrong topology.

## 2. Grid caches are keyed by the owning device

`run_fused_gemm_grid` keeps packed weights and the dequant LUT resident on the
device (`_GRID_WEIGHT_CACHE` in `gptqmodel/utils/tt_int4_kernel.py`). The cache
key covered the source codes, grid geometry and `(scale, zero)` but not the
device, so a second live device was submitted the first device's buffers next to
its own activation and output.

```mermaid
flowchart LR
    subgraph old["Before: shared key"]
        W1["codes identity + grid"] --> C1["_GRID_WEIGHT_CACHE"]
        L1["scale, zero"] --> C1
        C1 --> D0["chip0 weights + LUT"]
        D0 --> MIX["chip1 submission:<br/>chip1 act/out, chip0 weights/LUT"]
    end
    subgraph new["After: per-device key"]
        W2["id(device) + codes identity + grid"] --> C2["_GRID_WEIGHT_CACHE"]
        L2["id(device) + scale, zero"] --> C2
        C2 --> A0["chip0 weights + LUT"]
        C2 --> A1["chip1 weights + LUT"]
        A0 --> S0["chip0 submission: all chip0"]
        A1 --> S1["chip1 submission: all chip1"]
    end

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class MIX bad;
```

`id(device)` is the identity of the live device object. Two chips are distinct
objects, so they never share an entry; repeating a call on the same device still
hits, which preserves the ~57 ms packing amortisation the cache exists for.
`close_mesh` now calls `clear_grid_weight_cache()`, so buffers that died with a
closed device cannot be matched by a recycled object id.

### Block-float packed weights

`TTNNBlockFloat8Linear` keeps one dequantized `bf8_b` weight per layer. Before
#5844 the cache tested only `_ttnn_weight is None`, so an in-place `scales.mul_()`,
a replaced checkpoint tensor, or a closed and reopened mesh kept serving the
first packed object.

```mermaid
flowchart TD
    A["_device_weight()"] --> B{"packed weight present"}
    B -- no --> R["_build_device_weight()"]
    B -- yes --> C{"_ttnn_key == _weight_key(mesh)"}
    C -- yes --> H["return the cached weight"]
    C -- no --> R
    R --> S["publish new weight and bias"]
    S --> D["deallocate the replaced tensors"]
    S --> K["record key: tensor_cache_key of<br/>qweight, qzeros, scales, g_idx, bias<br/>+ qzero_format, WEIGHT_FORMAT<br/>+ mesh generation, num_devices, device_id"]

    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d;
    class H,R,S,D,K good;
```

`tensor_cache_key` catches replacement (`id`/`data_ptr`) and in-place writes
(`_version`). Inference tensors expose no version counter, so for those the key
falls back to storage identity and the documented
`clear_weight_cache()` contract still applies. `close_mesh` drops the lease and
each layer's `release_device()` clears its cache; the mesh `generation` is the
second guard, so a rebuilt layer cannot match a buffer that died with a
previous handle even if Python recycles the device object's address.

## 3. Release is a lease, not a global close

`BaseQModel.release_device()` used to close whatever mesh existed in the
process. A CPU wrapper calling it therefore tore down a native model's device:
the next forward raised `TTNNLinear has no open device`.

Every kernel that uploads device tensors now takes a lease on the live mesh
(`hold_mesh_lease(self)`), and `release_device()` clears only that wrapper's own
kernels and drops their leases. The last lease closes the handle, which keeps
the cooldown path intact without letting an unrelated wrapper trigger it.

### Old flow

```mermaid
flowchart TD
    A["CPU wrapper.release_device()"] --> B{"current_mesh() is not None"}
    B -- yes --> C["close_mesh()<br/>native model's device closed"]
    C --> D["next native forward:<br/>no open device"]
    B -- no --> E["return False"]

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class C,D bad;
```

### New flow

```mermaid
flowchart TD
    A["wrapper.release_device()"] --> B["scan wrapper.model.modules()<br/>for native TTNN backends"]
    B --> C{"wrapper owns native kernels"}
    C -- no --> D["return False<br/>mesh untouched"]
    C -- yes --> E["each kernel: clear_weight_cache()<br/>release_mesh_lease(self)"]
    E --> F{"last live lease"}
    F -- no --> G["return False<br/>another model still owns the mesh"]
    F -- yes --> H["close_mesh(owner=mesh.owner)<br/>park idle clock"]
    H --> I["return True"]

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d;
    class D,G good;
```

The lease registry is a `weakref.WeakSet`, so a layer that is garbage
collected cannot pin the device open. `close_mesh` clears the registry with the
handle; a later release of a layer that never leased returns `False`.

## 4. Transient and evicted device buffers are released explicitly

TTNN device tensors are not reclaimed by Python garbage collection. Every
intermediate created while `TTNNLinear` dequantizes a packed layer must be
released after its consumer runs. `_nibble_planes` previously left the seven
shift temporaries and eight bitwise planes allocated, and `_dequantize` /
`_dequantize_wide` left codes, zero tables, gathered scales/zeros, the
difference and the product live until the allocator ran out. The same held for
`_GRID_WEIGHT_CACHE`: evicting or clearing an entry dropped the Python handle
without releasing its device buffers.

### Old flow

```mermaid
flowchart TD
    A["_nibble_planes: create 7 shifts + 8 planes + stack"] --> B["_dequantize: cast, transpose, gather, subtract, multiply"]
    B --> C["return weight tile; only weight tile is deallocated"]
    A --> L1["shifts, planes and stack remain live"]
    B --> L2["codes, zeros, gathers, diff and product remain live"]
    D["grid cache popitem / clear"] --> L3["device tensors remain live until close"]

    classDef bad fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d;
    class L1,L2,L3 bad;
```

### New flow

```mermaid
flowchart TD
    A["_nibble_planes"] --> A1["shift and plane created"]
    A1 --> A2["deallocate shifted after bitwise_and"]
    A2 --> A3["deallocate planes after stack"]
    A3 --> B["_extract_codes / _logical_zeros"]
    B --> B0["permute allocates; deallocate stack"]
    B0 --> B1["reshape allocates or returns a view<br/>deallocate only a distinct source buffer"]
    B1 --> C["_dequantize / _dequantize_wide"]
    C --> C1["cast raw codes; deallocate raw codes"]
    C1 --> C2["transpose allocates; deallocate source codes"]
    C2 --> C3["gather scales/zeros; reshape view or new buffer"]
    C3 --> C4["finally: deallocate every owned intermediate"]
    C4 --> D["return weight tile"]
    D --> E["_compute_on_device: deallocate weight tile in finally"]
    F["_GRID_WEIGHT_CACHE eviction"] --> F1["_release_grid_entry: deallocate weights or LUT"]
    G["clear_grid_weight_cache while mesh live"] --> F1
    H["close_mesh clears after device close"] --> H1["drop handles only; nothing to deallocate"]

    classDef good fill:#dcfce7,stroke:#15803d,color:#14532d;
    class A2,A3,B0,B1,C1,C2,C4,E,F1,H1 good;
```

The `try/finally` blocks release each intermediate even when a later TTNN op
raises. `ttnn.reshape` is special: under its documented view conditions it
returns a new handle sharing the input's device buffer, and
`ttnn.deallocate` releases that shared buffer even while another alias is
alive. `_replace_released` compares `buffer_address()` and releases the source
only when reshape allocated a distinct buffer; a view's source handle is
dropped without freeing the shared storage. Transpose, permute, stack,
typecast, embedding and elementwise ops allocate their own buffers and are
released after the consuming op.

The weight tile returned by `_dequantize` is the only tensor that crosses into
`_compute_on_device`, and that method releases it after the GEMM or FP32
epilogue. `clear_grid_weight_cache()` checks for a live mesh first:
`close_mesh` calls it after the device has closed, so there is nothing left to
deallocate on that path.

## Failure and ambiguity contract

| Situation | Before | After |
| --- | --- | --- |
| Live one-chip handle, request `device_count=4` | Returned the one-chip handle | `TTNNUnavailable` naming `device_count=4` |
| Live chip-0 handle, request `device_id=1` | Returned chip 0 | `TTNNUnavailable` naming `device_id=1` |
| Live `DISABLED` handle, request `FABRIC_1D` | Returned the fabric-less handle | `TTNNUnavailable` naming `fabric` |
| Live handle, different `trace_region_size` | Returned the handle | `TTNNUnavailable` naming `trace_region_size` |
| Unknown fabric name with a live handle | Returned the handle | `ValueError` before reuse |
| `device_id` with `device_count > 1` | `ValueError` only on a fresh open | `ValueError` before reuse as well |
| Grid call on a second live device | Mixed-owner submission | Weights and LUT uploaded for that device |
| Grid call after `close_mesh` | Stale entries possible | Cache cleared on close |
| Same request repeated | Reused | Reused |
| CPU wrapper calls `release_device()` | Closed the native model's mesh | `False`; mesh untouched |
| One of two native models calls `release_device()` | Closed the shared mesh | `False`; the other model keeps it |
| Last native model calls `release_device()` | Closed the mesh | Closed the mesh, `True` |
| TTNN dequant intermediates | Retained until device close | Released after their last consumer |
| Grid cache eviction or live clear | Python handles dropped; device buffers retained | `ttnn.deallocate` releases each cached buffer |

Placement changes remain possible, but only explicitly: `close_mesh()` then a
new `open_mesh`. Silent substitution is never a success path.

## Scope

This covers the native TTNN runtime, the fused grid helper and the transient
buffers of `TTNNLinear`. It does not add multi-device numerical qualification:
the regression tests run against a tagged fake driver and assert the Python/FFI
boundary (returned topology, open count, per-buffer device tags and explicit
release calls), not Tenstorrent arithmetic.
