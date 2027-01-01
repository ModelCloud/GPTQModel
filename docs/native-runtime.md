# Native inference state

Native ports keep model capabilities, runtime plans and per-request tensors separate. This prevents a decode request from changing the expert backend used by another request on the same model.

| Operation | Previous behavior | Native behavior |
| --- | --- | --- |
| Expert selection | Inspect module source and consult the registry on every forward | Record decorator support at import and bind an `ExpertsPlan` when selecting a backend |
| Decode | Save immediate children, recursively change shared configs, then restore | Use `decode_experts` to select the decode kernel in the current context and reset it on exit |
| Token preparation | Store device tensors on a generation config | Pass a request-local `GenerationState` through sampling, beam search and assisted generation |
| Attention | Read several independent backend flags | Check `attn_features` for the specific requested version |
| Load and placement | Collect independent lists and private parallel maps | Bind a `PlacementPolicy` and copy the model's `ParallelPlan` |
| Save | Track origin and changes in private config fields | Keep `GenerationOrigin` and runtime plans out of checkpoint payloads |

## Expert dispatch

```mermaid
flowchart TD
  A[set_experts_implementation] --> B[Resolve every requested component]
  B -->|invalid path or backend| C[Raise before updating configs]
  B -->|valid| D[Bind ExpertsPlan per config]
  D --> E{Expert forward}
  E -->|grouped_mm in accelerated decode scope| F[decode_kernel]
  E -->|otherwise| G[kernel or model eager implementation]
  F --> H[Exit decode scope and reset context]
```

Use the underlying native model between requests. A scalar changes the entire tree. A mapping targets named paths, with an empty string for the root. The snapshot includes nested paths, including components with different backend choices.

```python
from gptqmodel import EXPERTS

def configure_experts(model):
    previous = model.get_experts_implementation()
    model.set_experts_implementation(EXPERTS.GROUPED_MM)
    return previous
```

Restore explicitly with `model.set_experts_implementation(previous)`. For normal generation the runtime handles decode selection automatically. CPU and supported MPS versions keep grouped execution. Other accelerated decode paths can use batched multiplication, which may consume more memory for selected weights. Finish active requests before explicitly reconfiguring the model and recapture any CUDA graphs after changing kernels.

## Loading and execution

```mermaid
flowchart LR
  A[Model defaults] --> B[ParallelPlan.copy]
  B --> C[Include child rules by path]
  A --> D[bind_placement_policy]
  D --> E[Partition modules and select checkpoint precision]
  E --> F[Place weights and preserve initialization guards]
  F --> G[Prepare GenerationState on the input device]
  G --> H[Generate tokens]
```

Use `no_split_modules` and `placement_skip_keys` for placement boundaries. Regular `fp32_patterns` apply to FP16 loads. Strict patterns also apply to BF16. Use `module_hook` to inspect placement hooks and `is_initialized` to check whether a tensor is already populated.

Ports declare `stateful` and `supports_fullgraph` independently. A port declaring `supports_fullgraph = False` uses a local compile configuration that allows graph breaks. The caller can reuse the original request with a different model.

### Batched expert memory

Previously the up projection kept a copy of each routed expert's weights until the down projection had gathered its own weights. In inference the two projections now release their gathered tensors after each multiplication. Autograd can retain tensors needed for backward.

```mermaid
flowchart LR
  A[Gather up weights] --> B[Up projection]
  B --> C[Release up copies]
  C --> D[Gate or activation]
  D --> E[Gather down weights]
  E --> F[Down projection]
  F --> G[Release down copies]
  G --> H[Normalize and combine routes]
```

The largest gather still scales with token count times top-k. Use grouped execution for large prefill batches.

### Resuming generation

| Input | Previous behavior | Request-local behavior |
| --- | --- | --- |
| All-ones mask | Save its length on the generation config | Carry the length in `GenerationState` |
| Whisper with a cached decoder prefix | Write the decoder length on the shared config | Pass `prefill_mask_length` for this segment |
| Compilation on CPU | Private device override | Set `CompileConfig(compile_all_devices=True)` to allow compilation when the cache supports it |

```mermaid
flowchart TD
  A[generate] --> B[Prepare GenerationState]
  B --> C[Keep original length if the mask is omitted]
  C --> D[_prefill with a populated cache]
  D --> E{Input spans the full mask?}
  E -->|Yes| F[Skip the cached prefix]
  E -->|No| G[Use the supplied suffix]
```

### Native generation routes

Pass an immutable policy to a quantized native wrapper between requests.

```python
from gptqmodel import OptimizationConfig

def configure(model):
    model.optimize(OptimizationConfig(fusion=True, compile_decode=True))
    model.execution_plan().routes.print()
```

| Decision | Earlier behavior | With an explicit policy |
| --- | --- | --- |
| Prefill | Usually eager, with separate handling for chunks | Independent opt-in for ordinary and chunked prefill |
| Decode | Automatic compilation based on cache and kernel | Explicit request subject to device and cache checks |
| Fusion | Compiling a parent bypassed fusion silently | Inspect eligibility and observed calls separately |
| Option changes | Shared mutable cache key | Snapshot nested options and publish after successful construction |

```mermaid
flowchart TD
    A[OptimizationConfig] --> B[Install or remove fusion groups]
    B --> C[Invalidate generation caches]
    C --> D{Phase}
    D --> E[prefill_call]
    D --> F[Decode eligibility checks]
    E --> G[Compile if requested]
    F --> G
    G --> H[Tracing uses original projections]
    G --> I[Eager calls check fusion guards]
```

The default policy leaves both phases eager. Calling `optimize()` without a policy still requests whole-model compilation. Per-call decode settings take priority. Disable compilation explicitly to skip policy prefill. The snapshot reports installed wrappers and fallback, not successful hardware capture. Check fused call counts after generation. The policy does not change standalone or paged execution.

## Quantized inference execution

Use a single policy on a loaded native quantized model. Each call replaces the
previous phase settings and clears cached generation callables.

```python
from gptqmodel import OptimizationConfig

model.optimize(OptimizationConfig(fusion=True, compile_prefill=True))
print(model.execution_plan().routes)
```

This example requests compiled prefill and eager decode with eligible QKV and
gate/up groups. Set `compile_decode=True` to request decode compilation too.
The route report distinguishes requested compilation, installed callables and
fallback. The fused call counter measures eager execution only. Each kernel
declares its own packed layout. Unsupported layouts use ordinary projections.

By default tracing uses the original projections. Experimental
`trace_fusion=True` with `fusion=True` allows a guarded custom operator for
eligible biased TorchLinear GPTQ INT4 groups in FP16 or BF16 inference. It
decodes into a dense combined weight and can increase both latency and peak
memory. Benchmark it for your workload before enabling it.

`stream_workspace_bytes` limits the combined weight tile buffers for each
streaming TorchLinear call. The minimum is 64 columns times input width,
buffer count and activation element size. This setting does not enable
streaming or limit outputs, other temporary tensors or the dense trace operator.
Marlin lock buffers are reused per stream. QQQ scratch is local to each call.
