# Looper checkpoint/resume

## Usage

```python
from gptqmodel import CheckpointConfig, CheckpointStopped, Quantize

job = Quantize("gptq:int4", model=model_id, data=calibration)
try:
    run = job.Run(
        checkpoint=CheckpointConfig(
            # Defaults to the quantization config's offload_to_disk_path.
            path="auto",
            resume="auto",  # also "required" or "never"
            interval="layer:1",  # or "subset:<n>"
            module_results=False,  # True requires interval="subset:1"
            keep_last=2,
        ),
    )
except CheckpointStopped:
    # Run the same job again: it reloads the original model and resumes from the path.
    pass
```

The adapter supports the GPTQ (including RTN), AWQ, QQQ, Paro, EXL3,
GGUF, bitsandbytes, MACaQ and NF12 processor paths for Llama, Qwen2 and
Qwen3 MoE, with `offload_to_disk=True`. EoRA continuation is supported for
GPTQ, AWQ, QQQ and Paro, the methods that support EoRA generation without
checkpointing.
Packed formats use explicit constructor schemas and the same kernel/config
validation as ordinary quantization; checkpointing does not enable unavailable
kernels or deprecated export formats. Other model families, rotation,
embedding/lm_head quantization and GPTAQ/FOEM/JointQ remain unsupported.
Per-module dynamic overrides and exclusions are supported: packed module
schemas retain the effective packing settings, and the execution plan ends at
the last layer containing quantized work. The checkpoint identity includes the
ordered dynamic rules, so changing them rejects resume before any state is
restored. Source identity takes the shard inventory from the active
`CheckpointSession`. The same names used to materialize weights are used to
verify them when resuming quantization.

```mermaid
flowchart TD
    A["_source_identity"] --> B{"Already has a checkpoint source?"}
    B -- Yes --> C["Reuse its CheckpointSession"]
    B -- No --> D["Open CheckpointSession using the model directory"]
    C --> E["Hash config and selected shard bytes"]
    D --> E
    E --> F["Checkpoint identity"]
```

Checkpointed quantization runs on the main thread so it can temporarily install
and restore SIGINT/SIGTERM handlers. Normal quantization is unchanged.

`auto` starts anew only when CURRENT is absent. It does not silently start over
when a published checkpoint is incompatible or all retained generations are
corrupt. `required` rejects a missing checkpoint; `never` requires a new
directory. Legacy `GPTQMODEL_RESUME` is retired: old marker/offload files cannot
provide a complete continuation and are not migrated or replayed.

`interval` uses the form `"layer:<positive integer>"` or
`"subset:<positive integer>"`; for example, `"layer:2"` publishes after every
two completed layers. See [subset steps and module results](#subset-steps-and-module-results)
for the subset form. Checkpointing requires
`GPTQConfig(offload_to_disk=True)`. Each attempt receives a private
offload directory under the checkpoint path, and those durable offload bundles
are the artifacts used by resume and final model saving.
The default `path="auto"` uses `QuantizeConfig.offload_to_disk_path`; provide an
explicit path when the checkpoint must survive recreation of an automatically
managed offload directory. The resolved checkpoint root is retained separately
from each attempt's private offload directory, so rerunning with the same
`CheckpointConfig` continues to use the original `CURRENT` file.

### Subset steps and module results

`interval="subset:<n>"` adds one `LoopStep("subset", layer, "<layer>:subset<g>")`
per module group of `layer_module_groups()` before each layer step, and commits
every `n` planned steps. A crash then loses at most one subset instead of one
layer. Empty groups (structure or dynamic exclusions) publish together with the
next group. `module_results=True` (only with `"subset:1"`) also stores each
module's result inside the running subset as soon as `process()` returns, so a
resume re-runs that subset's forward but solves only the modules without a
stored result. The default `interval="layer:1"`, `module_results=False` plans
exactly the layer steps and runs none of this.

A processor opts in through `LoopProcessor` defaults: the
`checkpoint_subset_boundaries` flag, `module_result_statistic()`,
`module_result_state_dict()` and `load_module_result_state_dict()`. Plain
GPTQ and RTN (weight-only) opt in. Subset steps require a single-processor
chain; anything else is rejected in `on_start`, before restore.

```mermaid
flowchart TD
    A["ModuleLooper builds LoopPlan"] -->|"interval subset:n"| B["subset steps, then layer step, per layer"]
    A -->|"interval layer:n"| C["layer steps only, unchanged"]
    B --> D["CheckpointExtension.on_start"]
    D -->|"processor chain lacks checkpoint_subset_boundaries"| X["NotImplementedError"]
    D --> E["run_layer_stage from cursor"]
    E -->|"subset committed before this run"| F["restored_result per module<br/>load_module_result_state_dict"]
    E -->|"subset to run"| G["forward, then per module"]
    G -->|"module_results and result_key hits"| H["load_result, skip process"]
    G -->|"miss"| I["process, then save_result"]
    F --> J["publish subset step with pending modules"]
    H --> J
    I --> J
    J --> K["adapter.capture stores module_result_state_dict of pending"]
    K -->|"commit"| L["drop_results"]
    F -->|"no stored result"| Y["RuntimeError"]
    style X fill:#fee,stroke:#b22
    style Y fill:#fee,stroke:#b22
```

| Situation | `interval="layer:1"` (before and after) | `interval="subset:1"` |
| --- | --- | --- |
| Crash in layer `L`, subset `s` | resume replays layer `L` from its inputs | resume restores subsets before `s` from the continuation's `pending` results and replays only `s` onward |
| Crash after `k` of `m` modules of subset `s` solved | all `m` solved again | with `module_results=True`, `m - k` solved again |
| Changed calibration, weight or earlier subset | identity mismatch rejects resume | identity mismatch rejects resume; a result key covers identity, module, weight and statistic sha256, so a changed Hessian misses |

The result cache lives in `<checkpoint>/results/<key>`, each entry naming a
content-addressed object. `collect()` keeps those objects reachable until the
next commit drops the entries. Each subset commit rewrites the full
continuation, including the running layer's materialized tensors and the layer
inputs, so `subset:1` costs one continuation write per subset.

### Retired ds4rt switches

The EXL3-only ds4rt features are being folded into generic, method-agnostic
code or deleted. Their `QuantizeConfig.meta` switches are listed in
`_RETIRED_META_KEYS` (`gptqmodel/quantization/config.py`). Nothing reads them.
Constructing or loading a config that sets one logs a warning once per key,
and `to_dict()` leaves the key out, so re-saving cleans the config. A dotted
key names a nested entry.

```mermaid
flowchart LR
    A["GPTQConfig(meta=...)<br/>or from_quant_config"] --> B["_normalize_meta"]
    B -->|"not a dict or non-str key"| X["ValueError"]
    B --> C{"_retired_meta_keys"}
    C -->|"present, first time"| W["log.warn once<br/>is retired and has no effect"]
    C -->|"none or already warned"| D["meta kept as passed"]
    W --> D
    D --> E["quantize: no reader"]
    D --> F["to_dict: _without_meta_key"]
    style X fill:#fee,stroke:#b22
    style W fill:#ffd,stroke:#b80
```

| `meta` key | Replacement |
| --- | --- |
| `ds4rt_error_ledger.run.remote_workers` | none: the HTTP remote-worker dispatch had no in-tree worker server and was removed |
| `ds4rt_error_ledger.run.projection_checkpoint_seed` | none: it was only compacted into the EXL3 error ledger, which was removed |
| `ds4rt_inline_mixed`, `ds4rt_inline_mixed_by_namespace` | none: inline mixed-tier upgrades were removed; use per-module `dynamic` bits |

### Retired `quantization_layer_boundary_checkpoint`

Resume and durable commits go through `LoopExtensions` only. The model
attribute `quantization_layer_boundary_checkpoint` was a second, layer-indexed
protocol with no in-tree implementer. `ModuleLooper` now raises `TypeError`
when a model sets it.

```mermaid
flowchart TD
    A["ModuleLooper.__init__"] -->|"model sets quantization_layer_boundary_checkpoint"| X["TypeError: pass a LoopExtension"]
    A --> B["_loop_impl builds LoopPlan"]
    B --> C["LoopExtensions.start: on_start returns cursor"]
    C --> D["run_layer_stage runs plan.steps from cursor"]
    D --> E["layer finalizers submitted"]
    E --> F["LoopExtensions.publish: on_boundary"]
    F --> G["boundary.quiesce"]
    G -->|"a finalizer failed"| Y["original error re-raised, step not committed"]
    G --> H["extension commits the step"]
    H --> D
    style X fill:#fee,stroke:#b22
    style Y fill:#fee,stroke:#b22
```

| Old attribute method | Extension equivalent |
| --- | --- |
| `restore(model, processors)` returned a layer index | `on_start(context)` returns a `LoopPlan` cursor |
| `commit_layer(model, processor, layer_index, layer_name)` after successful finalizers | `on_boundary(boundary)`; `boundary.quiesce()` drains the step's finalizers and re-raises a failure |
| attribute presence forced synchronous finalizers and a layer-output replay for the last processor | the extension quiesces at the boundary it commits; layer outputs are replayed only when a processor or the model needs them |
| `materialize_deferred_prefix(model, processors)` after the last layer | install restored state in `on_start` or the final `on_boundary` |
| `is_catchup_layer` / `prepare_catchup_layer` / `finalize_catchup_layer` packed replay | removed: `CheckpointExtension` stores the layer inputs with each boundary, so a resumed layer never needs a packed catch-up forward |


### Resume with automatic calibration batching

Initial quantization resolves the automatic batch size from the active
device. It stores that positive size with each committed generation. Resume
reads the latest published size before preparing calibration or recreating
a deterministic shuffle. The prepared batches still have to match the
checkpoint's calibration identity.

```mermaid
flowchart TD
    A["calibration.batch_size is auto"] --> B{"Resume has published batch size?"}
    B -- "yes" --> C["Reuse the committed batch size"]
    B -- "no" --> D["Estimate from current device memory"]
    C --> E["Prepare calibration and verify checkpoint identity"]
    D --> E
```

Before this change, a restart always ran the estimator again. If available
memory had changed, an otherwise equivalent run could prepare different
batches and fail identity verification. A legacy generation without the
batch size still resolves it from the current device.

A run with a distinct EoRA dataset publishes its adapter batch size with
the primary size. Resume uses both published sizes before rebuilding the
prepared streams. A generation with only a primary size follows the earlier
convention and uses that size for both streams.


## Responsibilities

| Component | Responsibility |
| --- | --- |
| LoopPlan, LoopContext | Stable step identities and startup context |
| LoopExtensions.start() | Install continuation and validate next-step cursor |
| LoopBoundary.quiesce() | Drain preceding finalizers before capture |
| CheckpointExtension | Frequency, safe-stop policy, capture/publish coordination |
| QuantizationCheckpointAdapter | Compose packed modules, dense weights, processor continuations, scheduler and RNG |
| Processor continuation protocol | Own caches, counters, results, statistics and method-specific state |
| Packed-module schemas | Explicit constructors for standard, QQQ, Paro, EXL3 and BNB modules |
| ContinuationCodec | Versioned tagged values and tensors; no pickle; streamed single-read file codec |
| CheckpointStore | Writer lease, immutable objects, publication and integrity |

Both the calibration looper and weight-only looper expose the same extension
boundaries and shared execution-placement interface. The layer stage only skips work before the restored cursor and publishes its
existing execution boundaries. It does not know checkpoint filenames, signal
policy, model serialization or restoration details. The old original-weight
replay helpers and marker branches have been removed.

`on_start(context)` is optional for observer extensions. It may return a cursor;
conflicting or out-of-range cursors are rejected. `on_boundary(boundary)` runs
on the orchestration thread. A boundary is valid only within that callback.
Quiescence waits for every outstanding finalizer before surfacing a failure.
Without a checkpoint extension, normal asynchronous finalization is preserved.

## Transaction and recovery

1. Reach a completed layer boundary and quiesce finalizers.
2. Freeze the complete InputCache (masks, positions, kwargs and source inputs),
   shared state, every processor's continuation, Python/NumPy/Torch CPU/CUDA RNG
   state, scheduler/device assignments and quantized-module specifications.
   Preserve materialized nonpacked weights/buffers as well: AWQ/Paro can
   modify normalization weights. Preserve tied parameter identity. EoRA stores
   completed LoRA tensors and rank/path metadata through an explicit schema;
   Paro stores clean replay inputs and AWQ stores calibration counters.
3. Stream new finalized artifacts into content-addressed objects. Earlier
   artifacts are reused by immutable reference, not recopied into RAM.
4. Persist a manifest naming the continuation and **all** completed artifacts.
5. Atomically replace CURRENT with the new and retained manifest references.
6. Collect objects unreachable from retained manifests. Cleanup failure is
   logged separately and does not invalidate a successful commit.

Object files, manifest objects, CURRENT and their containing directories are
flushed. This requires a local filesystem with working atomic rename, locking
and directory fsync; it is not an object-store/NFS durability guarantee.
Unsupported flushing fails rather than silently weakening durability.

Recovery considers only generations referenced by CURRENT, never arbitrary
files discovered by scanning. All referenced objects are SHA-256 verified.
A corrupt newest generation falls back to the preceding complete published
generation; malformed CURRENT or no complete generation fails closed.

Identity covers the execution plan, exact source config/shard contents,
complete prepared calibration cache, serialized quantization settings
(excluding disposable offload location and telemetry), processor chain, selected
packed kernel, GPU topology, and Torch/Transformers versions.
Quantization identity is built from the complete quantization-config dataclass,
including method-specific damping, static-group and adapter settings; the
export-oriented `QuantizeConfig.to_dict()` is not used as the resume identity.
Mismatch reports differing top-level fields and never triggers replay.

GPU topology is strict by default: the GPU count, physical GPU UUIDs and available
serial numbers at each logical CUDA index, visible ordering, and ordered quantization/dense/MoE/forward device pools
must match. Multi-GPU-to-single-GPU resume, reordered/replaced GPUs, and changed
device pools are rejected before decoding or restoring tensors. Forward-visible
GPUs are included even when a quantization-device filter excludes them, since
forward work and CUDA RNG state can still depend on them. No device remapping
or topology migration is supported.

Serials are queried through `nvidia-smi` and joined by GPU UUID, never by the
physical ordering returned by that tool (which may differ from CUDA visibility).
The query allows `NVIDIA_SMI_SERIAL_TIMEOUT_S` (30 s), because a probe that only
runs slow on a busy host must not be recorded as "no serials" and then refuse
resume. A failed query is logged as a warning.
When serials are unavailable, UUID matching remains mandatory. If a serial was
recorded but cannot be verified on resume, strict resume fails closed.
Topology schema version 2 includes serial availability; older topology schemas
are rejected rather than silently upgraded.

`CheckpointConfig(path="auto", strict_device_check=True)` is the default.
The explicit opt-out `strict_device_check=False` bypasses only UUID/serial
comparison. GPU counts, logical indices, ordered pools, GPU model/capability,
source model, calibration, algorithm and runtime identity still must match.
An unconditional warning identifies this override. It cannot enable a
multi-GPU-to-single-GPU resume, and does not guarantee bit-exact future arithmetic
on different physical hardware.

The looper exposes its execution-placement state through the extension context.
Its round-robin device-assignment cursor and module-device map are checkpointed,
so skipping completed layers does not restart GPU assignment from device zero.
Continuation tensors and device-valued metadata retain explicit device indices;
CPU tensors stay on CPU and active CUDA tensors return to their recorded GPUs.
Completed packed modules are restored into memory at loop exit with the same
hook a freshly offloaded module carries, so they do not remain offloaded/meta
until saving ([in-session model after offload](in-session-model-after-offload.md)).
EXL3 is the exception: its ordinary completed state uses CPU buffers read by its
writer.
The composed adapter schema is version 4; topology and tensor codec schemas
remain version 2. Older adapter checkpoints are rejected rather than guessed
or migrated.

Restore verifies every continuation tensor's exact dtype, shape, raw element bits
(including signed zeros and NaN payloads), and `device:index` after transfer.
It also reads back and verifies scheduler state and CPU/CUDA/Python/NumPy RNG
state. Mismatch raises before the layer loop resumes, even if telemetry is off.
GPU tensor verification copies the restored tensor back to CPU for bytewise
comparison; this deliberately adds resume-time transfer cost for safety.

Enable lifecycle telemetry with `GPTQConfig(telemetry=TelemetryConfig(device=True))`
(`TelemetryConfig` is exported from `gptqmodel`). The default is disabled.
The old environment switch is no longer read. This nested configuration is
serialized in quantization metadata, but excluded from checkpoint algorithm
identity so diagnostics can be enabled only on resume. A per-invocation context
propagates the setting explicitly to device workers, async offloaders and
finalizer watchers without changing the environment or leaking into reused workers.
`checkpoint_prepare` / `checkpoint_topology_validated` show the physical identity
gate; capture/tensor/commit events identify what was durably published.
`checkpoint_tensor_restored` reports expected/actual devices and separate exact
state/placement checks. Device-valued metadata, scheduler state, and CUDA RNG
indices have explicit restore events. `checkpoint_adapter_restored` distinguishes
disk-backed packed `meta` tensors from live CUDA continuation tensors.
`checkpoint_restore_complete` is emitted only after all restore checks succeed;
rejection/failure events never masquerade as successful restore. An identity
override is reported as `strict_device_check=False`, with its actual physical
identity match result, rather than claiming the GPUs matched.
Telemetry contains placement/shape/dtype metadata, not tensor contents, and uses
the existing thread-safe in-memory device telemetry collector and logger.

Restoration validates tensor schemas and creates quantized modules on `meta`.
Per-attempt save indexes point directly to immutable checkpoint objects.
Completed layers are not forwarded and their original weights are not loaded
to reconstruct calibration. The writer reads packed tensors lazily from those
references; the next layer receives the saved continuation.

SIGINT/SIGTERM handlers only set a stop request. The next boundary checkpoints
and raises CheckpointStopped; workers drain before the lease is released.

On ROCm, checkpoint entry waits for the load-time accelerator prewarms and
in-flight device pool work before installing SIGINT/SIGTERM handlers. When HIP
first loads a kernel, COMGR can save and restore the process signal
dispositions. Completing that work first keeps it from restoring a disposition
saved before checkpoint entry. The caller owns both signals during the wait
and regains them when the checkpoint session exits.

SIGKILL requires no handler and loses work after the last committed cursor.

Partial Hessians and unfinished subsets are deliberately not committed. On a
restart, the entire uncommitted layer is run again from its saved input cache:
fresh GPTQ tasks start with zero sample/forward counts and empty Hessian partials.
All calibration batches and earlier subsets within that interrupted layer are
re-executed. Only fully committed layers are skipped.
Cross-device Hessian partials are reduced in stable device-index order, not
worker-arrival order, to avoid restart-dependent floating-point rounding.
Paro activation batches are ordered by calibration index before optimizer
sample selection. EXL3 uses private, seeded random generators rather than
resetting global RNG state from concurrent workers. CUDA events order EXL3's
shared writable scratch-buffer use across streams without allocating a large
workspace per thread. These guarantees apply to
uninterrupted execution too; a checkpoint cannot repair nondeterministic inputs
or shared random-state races in the underlying algorithm.

## Continuation capture and restore I/O

Continuation capture streams the encoded payload into the store instead of
building it in memory twice. `ContinuationCodec.dump_file()` writes the
safetensors object straight to the private path from `CheckpointStore.stage()`;
`CheckpointStore.put_file()` hashes, fsyncs and renames that file into
`objects/<sha256>` without loading it. `ContinuationCodec.dumps()` remains the
in-memory form for tests and callers that need bytes, and
`ContinuationCodec.sha256()` hashes exactly those bytes from a temporary file
under the offload root for the calibration identity.

Encoding writes one payload entry per distinct tensor object. Repeated
references to the same tensor share that entry, so aliases restore to the same
object. Already-CPU tensors are written from the live state without a clone;
non-CPU tensors are moved to CPU. A tensor view whose storage overlaps another
entry is the only case that is copied, because safetensors rejects entries with
shared storage.

Resume hashes the continuation once. `CheckpointStore._manifest()` verifies
every referenced object with `object_path()`, which streams the file through
SHA-256, and records the continuation's verified path in
`_verified_continuations`. `CheckpointExtension.prepare()` asks
`continuation_path()` for that recorded path and decodes it with
`ContinuationCodec.load_file()` (`safetensors.safe_open`), materializing each
payload tensor once for all of its aliases. Bitwise verification compares the
decoded tensor against its own live bytes and `_version`, so an in-place
transfer that mutates its source is detected; inference tensors, which do not
track a version counter, keep a cloned reference for the comparison.

```mermaid
flowchart TD
    A["CheckpointExtension.on_boundary"] --> B["adapter.capture"]
    B --> C["ContinuationCodec.dump_file"]
    C --> D["ContinuationCodec._encode"]
    D --> E{"device is CPU?"}
    E -- "yes" --> F["Write live tensor; clone only overlapping views"]
    E -- "no" --> G["tensor.to(device=cpu)"]
    F --> H["save_file into CheckpointStore.stage path"]
    G --> H
    H --> I["CheckpointStore.put_file: hash, fsync, rename to objects/sha256"]
    I --> J["CheckpointStore.commit: object_path checks"]
    J --> K["Manifest published; CURRENT replaced"]
    L["CheckpointExtension.prepare"] --> M["CheckpointStore.load: _manifest calls object_path"]
    M --> N["_verified_continuations records the hashed path"]
    N --> O["continuation_path returns the recorded path"]
    O --> P["ContinuationCodec.load_file: safe_open"]
    P --> Q["_decode materializes each tensor once"]
    Q --> R{"version and raw bytes match?"}
    R -- "no" --> X["ValueError; checkpoint_restore_failed"]
    R -- "yes" --> S["adapter.restore; committed cursor"]
    M -- "checksum mismatch" --> Y["CheckpointCorrupt; try the older generation"]
    I -. "exception" .-> Z["stage deletes its temp file"]
    classDef failure fill:#fce8e6,stroke:#a33,color:#111
    class X,Y,Z failure
```

| Mechanism | Before | Now |
| --- | --- | --- |
| Capture buffer | `gptqmodel/looper/continuation.py:34` cloned every tensor (`.to(device="cpu").contiguous().clone()`), then `gptqmodel/looper/checkpoint.py:151` built a second full `bytes` buffer with `dumps()`, which `put()` copied again. | `dump_file()` streams the payload into `CheckpointStore.stage()`; `put_file()` hashes and renames it without a second buffer. CPU tensors are written as-is. |
| Repeated references | Each reference to the same tensor produced its own payload entry and clone. | `_encode()` registers one entry per distinct tensor object (`id`); aliases restore to the same object. |
| Calibration identity | `gptqmodel/looper/gptq_checkpoint.py:393` serialized the whole continuation to `bytes` to hash it. | `ContinuationCodec.sha256()` hashes the same bytes from a temporary file in the offload root. |
| Manifest verification | `gptqmodel/looper/checkpoint_store.py:267` called `get()`, reading and hashing the whole payload into memory only to discard it. | `_manifest()` calls `object_path()`, which streams and hashes the file, and records the verified path. |
| Resume decode | `gptqmodel/looper/checkpoint.py:110` called `loads(store.get(...))`: one full `bytes` read, a header parse, then `safetensors.load()` copied the payload again. | `load_file()` decodes with `safe_open`; each payload tensor is materialized once and shared by aliases. |
| Bitwise verification | Compared every stored tensor against a cloned copy. | Compares the live decoded tensor and its `_version`; inference tensors keep a cloned reference. |

Failure paths stay fail-closed. A checksum mismatch during manifest
verification raises `CheckpointCorrupt` and recovery tries the preceding
generation. A staged file is deleted on success and on exception, and
`CheckpointStore.collect()` removes stray `.<32 hex>.tmp` staging files. The
continuation is hashed when the manifest is verified and then decoded from that
same path, so a file changed between verification and decode is not re-hashed;
that is the existing no-external-edit contract, now with one streaming hash
instead of a full read plus a second hash at prepare time.

## Disk-backed layer-output staging and reads

`DiskBackedLayerOutputWriter` collects indexed replay batches. With
`shard_batches=1`, `put()` still writes directly. For larger configured shards,
`put()` writes each arrival to
an atomic safetensors spill and retains only its path and digest until the
shard is complete. `_flush_shard()` holds at most one shard's tensors while it
assembles the final shard. The number of spill files can grow with outstanding
batches, but their activation payloads do not remain in process RAM. Only a
complete shard enters `progress.json`; `abort()` and a restarted writer discard
uncommitted spills.
`append()` reserves its next index and writes it under the same lock, so
concurrent callers cannot choose the same batch index.

`DiskBackedLayerOutputSequence.open()` checks the manifest and, by default,
all shard hashes at open time. Each later `__getitem__()` checks the current
shard path and hash before returning its batch, including when `finalize()`
skipped the redundant open-time hash. A changed shard fails closed even after
an earlier read from the same sequence. Each access hashes its entire shard;
the extra I/O is the cost of detecting changes between replay reads.

```mermaid
flowchart TD
    AA["DiskBackedLayerOutputWriter.append"] --> AB["Lock, reserve next index, call put"]
    AB --> A
    A["DiskBackedLayerOutputWriter.put"] --> B{"shard_batches == 1?"}
    B -- "yes" --> C["_pending holds one tensor until _flush_shard"]
    B -- "no" --> D["_atomic_safetensors_file stages batch"]
    D --> E["_pending holds path and xxh3_128"]
    C --> F{"_flush_shard has every batch?"}
    E --> F
    F -- "no" --> G["Return with incomplete payloads on disk"]
    F -- "yes" --> H["_pending_tensor loads and hashes staged batches"]
    H --> I{"staged hash matches?"}
    I -- "no" --> X["ValueError; shard not committed"]
    I -- "yes" --> J["_atomic_safetensors_file writes complete shard"]
    J --> K["_write_progress records shard hash"]
    K --> L["Delete staged batches"]
    M["DiskBackedLayerOutputWriter.__init__ or abort"] --> N["_discard_uncommitted_stages"]
    P["DiskBackedLayerOutputSequence.__getitem__"] --> Q{"_contained_path accepts shard path?"}
    Q -- "no" --> Z["ValueError; path rejected"]
    Q -- "yes" --> R["safe_open loads requested batch"]
    R --> S{"_xxh3_128_file matches manifest?"}
    S -- "no" --> Y["ValueError; no tensor returned"]
    S -- "yes" --> T{"tensor shape matches manifest?"}
    T -- "no" --> W["ValueError; shape differs"]
    T -- "yes" --> U["Return batch"]
    classDef failure fill:#fce8e6,stroke:#a33,color:#111
    class X,Y,Z,W failure
```

| Mechanism | Before | Now |
| --- | --- | --- |
| Out-of-order multi-batch shards | `gptqmodel/looper/input_cache.py:559` retained every arriving tensor in `_pending` until its shard completed. | `put()` stages each batch on disk; `_pending` holds path and digest metadata. `_flush_shard()` materializes only one complete shard at a time. |
| Uncommitted batch recovery | Incomplete batches existed only in process RAM and disappeared on abort. | Staged files are removed by `abort()` or the next writer initialization; only shards recorded in `progress.json` are reusable. |
| Concurrent sequential appends | `gptqmodel/looper/input_cache.py:581-585` computed an index and released the lock before `put()`, allowing another caller to choose the same index. | `append()` holds the writer's reentrant lock through `put()`, so each call claims one distinct index. |
| Reads after opening | `gptqmodel/looper/input_cache.py:320-329` checked shape but did not recheck the shard hash. | `__getitem__()` checks containment and the manifest's shard hash on every read before issuing the tensor. |
| Placement of pending disk-backed batches | `gptqmodel/looper/forward_executor.py:738-752` materialized every pending batch to test presence and device, and dispatch at `:790` read it again; `balanced` materialized it a third time. | `batch_placement()` answers presence and CPU device from the validated manifest; dispatch performs the one shard open and hash. |

Multi-device scheduling must not call `__getitem__()` to decide placement.
`ForwardExecutor.run_parallel()` asks a lazy sequence for
`batch_placement(index)`, which `DiskBackedLayerOutputSequence` answers from
its validated manifest: every declared batch is present and every payload is
issued on CPU. The default split and `CalibrationConfig(device="balanced")` both
place batches from that metadata, then each dispatched worker performs exactly
one `__getitem__()`: one shard open and one integrity hash per pending batch.
Ordinary list-backed replay still probes the in-memory slot, so empty slots are
skipped as before, and a changed shard still fails closed at the dispatch read.

```mermaid
flowchart TD
    A["ForwardExecutor.run_parallel"] --> B{"layer_inputs has batch_placement?"}
    B -- "yes" --> C["DiskBackedLayerOutputSequence.batch_placement"]
    C --> D["present, device=cpu from validated manifest"]
    B -- "no" --> E["layer_inputs[index]"]
    E --> F{"slot non-empty?"}
    F -- "no" --> G["Skip batch; no worker"]
    F -- "yes" --> H["present, device=slot[0].device"]
    D --> I["Assign batch to a device segment"]
    H --> I
    I --> J["Dispatch worker: layer_inputs[index]"]
    J --> K["safe_open shard"]
    K --> L{"xxh3_128 matches manifest?"}
    L -- "no" --> X["ValueError; batch not forwarded"]
    L -- "yes" --> M["Forward on the replica"]
    classDef failure fill:#fce8e6,stroke:#a33,color:#111
    class X failure
```

The disk-backed writer was introduced in PR #3588. Focused regressions in
`tests/test_disk_backed_layer_outputs.py` cover out-of-order payload spills,
restart cleanup, staged-file mutation, and same-shape shard replacement after
both `finalize()` and `open()`. `tests/test_disk_backed_replay_single_read_5789.py`
pins one shard hash per dispatched batch in default and `balanced` scheduling,
corruption detection at dispatch, and empty-slot skipping for list-backed replay.

## Scope and operational limits

- Initial calibration capture is still reconstructed for identity validation
  on restart; completed transformer layers are not replayed.
- Source hashing and integrity checks favor correctness over startup speed.
  Continuation serialization writes CPU-owned copies; already-CPU tensors are
  streamed without an extra copy, and only overlapping storage views are cloned.
- Each attempt gets a private offload directory, retained because live model
  save references may depend on it. After saving and discarding live
  quantization objects, users may remove the checkpoint directory.
  Retention bounds checkpoint generations, not attempt directories.
- Exclusions and endpoint continuation need additional adapter/plan coverage
  before support is enabled; the public adapter rejects them today.
- Checkpoints and source weights must not be edited externally during a run.
  The lease excludes competing checkpoint runs, not arbitrary external tools.

## Validation

`tests/test_checkpoint_continuation_stream_5749.py` pins byte-identical staged
files and digests, alias deduplication, clone-free CPU encoding, bounded commit
peak RSS with no full-payload store reads, bitwise resume restore and corrupted
continuation rejection.

Storage tests cover publication errors, corruption/fallback, missing artifacts,
unpublished orphans, retention, leases, thread ownership and SIGTERM/SIGKILL
immediately before/after CURRENT publication. Codec tests cover complete caches,
typed nested containers, noncontiguous tensors and unsupported-state rejection.

Real two-layer Llama and Qwen3 MoE tests compare every saved tensor against an
uninterrupted run using raw-byte equality, including EoRA adapter tensors.
The method/format matrix is in `tests/test_checkpoint_method_compatibility.py`.
Guarded subprocess tests exercise SIGINT, SIGKILL before and
after commits, injected publication failures, and restart without completed-layer
execution. The same driver accepts /monster/data/model/Llama-3.2-1B for larger
local validation. With PYTHON_GIL=0 it asserts the GIL remains disabled after
model-stack imports. Tiny calibration is a recovery test, not a quality benchmark.

Run the opt-in full-size test with
`GPTQMODEL_CHECKPOINT_TEST_MODEL=/monster/data/model/Llama-3.2-1B`,
`CUDA_VISIBLE_DEVICES=0,1`, and `PYTHON_GIL=0`:
`python -m pytest tests/test_checkpoint_local_model.py`.
It tests SIGTERM and a mid-Hessian SIGKILL, then compares all saved tensors,
GPU assignment telemetry and (for SIGKILL) regenerated Hessian audits.

Partial-Hessian fault injection kills both early in a layer and during a later
MLP subset, after earlier subsets have already been quantized. Audit checks
compare fresh-task initialization, every calibration-batch input hash, final
sample/forward counts, pre-quantization Hessian hashes and every saved tensor
against an uninterrupted run. Device tests cover strict topology rejection and
scheduler continuation. Real two-GPU tensor-placement and dense/MoE recovery
tests are included but skip explicitly when fewer than two GPUs are available;
simulated topology tests are not substitutes for those E2E results.

### Export and dependency boundaries

GPTQ BitBLAS is an inference repacker, not a direct quantization packer in this
repository; use a supported GPTQ export and the existing inference conversion.
The deprecated Marlin export is likewise not enabled by checkpointing. AWQ
BitBLAS has its own packer and needs the optional BitBLAS runtime/compiler and
a working CUDA toolchain. Optional-dependency skips are not resume passes.

All method E2E tests compare the saved packed model, and EoRA cases separately
compare saved adapter tensors. They validate recovery correctness, not inference
quality or every possible bit width, group size, model architecture or optional
kernel combination. Unsupported processor chains fail explicitly instead of
silently losing their state.

### Host validation record (2026-09-06)

Validation used two RTX 4090 GPUs, Python 3.14.7 free-threaded,
`PYTHON_GIL=0`, and Torch `2.15.0.dev20260828+cu130`. The host's installed
Transformers was 5.5.4; temporary, test-only import shims supplied missing vision
and recurrent-mask imports. These text-model tests do not exercise those shims'
functionality and do not replace CI against the project's supported dependency
versions. Optional packages were installed in temporary test directories, not
added as unconditional runtime dependencies.

Completed validation includes:

| Suite | Result |
| --- | --- |
| Checkpoint store, codec, topology/serial gates, processor state, telemetry, module schemas and focused race tests | 138 passed |
| Dual-GPU recovery, looper and thread-pool regression suite | 121 passed, 2 skipped, 1 xpassed |
| CPU dense/MoE recovery, including partial-Hessian kills | 16 passed |
| Full local Llama-3.2-1B, SIGTERM and mid-Hessian SIGKILL | 2 passed, exact saved tensors and GPU placement |
| QQQ/Paro with EoRA, dense/MoE signal and kill recovery | 8 passed |
| AWQ with EoRA, dense/MoE signal, kill and publication-error recovery | 8 passed |
| GPTQ with EoRA, dense/MoE seven fault modes | All 14 cases passed, including the repeated timeout case noted below |
| AWQ without EoRA, dense/MoE four fault modes | 8 passed |
| RTN/FP8/GGUF/BNB dense four fault modes | 16 passed |
| RTN/FP8/GGUF/BNB/QQQ/Paro/EXL3 MoE signal and kill recovery | All 14 cases passed after the EXL3 workspace fix |
| Additional GPTQ v2/P and AWQ GEMV/GEMV_FAST/LLM-AWQ layouts with EoRA | 5 passed |
| QQQ/Paro/EXL3 dense faults plus Paro eager-mode recovery | 13 passed |
| Export-layout tests and unsupported-export guards | 11 passed; optional BitBLAS skipped in the default environment |
| AWQ BitBLAS, explicitly installed with CUDA toolchain configured | 1 passed, exact SIGKILL/resume comparison |
| Explicit packed schemas: GPTQ widths/layouts, every GGUF alias, FP8 scales, BNB, QQQ, Paro, EXL3 | 33 passed (also included above) |

The method matrix is executed in separate selections, not as the entire
repository test suite. GPTQ/GPTQ+EoRA device tests assert that both GPU indices
actually performed Hessian work; other method tests expose the same two-GPU
topology. A publication-error GPTQ+EoRA case timed out once during overlapping
validation; its isolated rerun and three further consecutive repetitions passed.
The subprocess guard now preserves timeout diagnostics and cleans up its own
child process group. No comparison tolerance was relaxed to obtain a pass.

BitBLAS validation additionally used `bitblas==0.1.0.post1`, its CUDA 12 runtime
libraries, and `CUDA_HOME=/usr/local/cuda-13.3` with the compiler directory on
`PATH`. `TVM_IMPORT_PYTHON_PATH` pointed at BitBLAS's bundled TVM so its import
setup did not discard the test subprocess's `PYTHONPATH`. The successful E2E
run follows fixes for AWQ method selection, compute dtype and zero-buffer schema;
the earlier dependency/compiler and schema failures are not counted as passes.


### Replay spill digests during checkpoint capture

The checkpoint encoder records each finalized spill shard by SHA-256.
Later captures of the same sequence reuse the digest when the path still
identifies the same file version. New or changed shards are read and hashed.
The checkpoint store retains its content verification when publishing objects.

```mermaid
flowchart TD
    A["ContinuationCodec._encode_disk"] --> B["DiskBackedLayerOutputSequence.checkpoint_shard_digest"]
    B --> C{"File version matches cached digest?"}
    C -- Yes --> D["Reuse SHA-256"]
    C -- No --> E["Read and hash shard"]
    E --> F{"File stayed stable while hashing?"}
    F -- Yes --> D
    F -- No --> G["Raise before publishing"]
    D --> H["CheckpointStore.put_file"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111
    class G failure
```

## Shuffle order on resume

`CalibrationConfig(sort="shuffle")` normally uses the Python process RNG.
During checkpointed quantization, `CheckpointConfig.calibration_shuffle_seed`
instead supplies a local shuffle seed and defaults to zero. Use the same seed
when restarting a run. This reconstructs the same batch order before computing
the calibration identity. An older checkpoint created with a manually seeded
shuffle can still use the same starting shuffle seed, provided its original
preparation saw the same RNG state as that seed.

```mermaid
flowchart TD
    A["BaseQModel._quantize_with_calibration"] --> B{"CheckpointConfig and shuffle order"}
    B -- "yes" --> C["Bind calibration_shuffle_seed to prepare_dataset"]
    B -- "no" --> D["Use ordinary prepare_dataset"]
    C --> E["prepare_calibration_dataset shuffles with a local Random"]
    D --> F["Build the calibration batches"]
    E --> F
    F --> G{"CheckpointExtension compares calibration identity"}
    G -- "same order and data" --> H["Start or restore at the saved boundary"]
    G -- "different ordered input" --> I["Reject the continuation"]
```

### Cleanup after a failed calibration replay

`ForwardExecutor.run_single` and `run_parallel` each own the scratch writer
returned by `_output_collection`. On success `_finish_outputs` finalizes the
sequence. If staging, forwarding, or finalization raises, the owning pass
aborts its writer before propagating the error. Previously the traceback
could keep the writer and its scratch directory alive. Aborting these
temporary writers removes only the failed pass's files.

```mermaid
flowchart TD
    R["ForwardExecutor.run_single or run_parallel"] --> W["_output_collection opens scratch writer"]
    W --> F["Forward batches into the writer"]
    F --> S["_finish_outputs transfers scratch ownership"]
    W -- "setup fails after writer creation" --> A["DiskBackedLayerOutputWriter.abort"]
    F -- "forward or storage fails" --> A
    S -- "finalization fails" --> A
    A --> E["Remove scratch and re-raise"]
    classDef failure fill:#ffe8e8,stroke:#b30000,color:#111;
    class A,E failure;
```
