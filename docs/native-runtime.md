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

policy = OptimizationConfig(fusion=True, compile_prefill=True, compile_decode=True)


def configure_inference(model):
    model.optimize(policy)
    return model.execution_plan().routes
```

Call `configure_inference(model)` on the loaded model to request separate
prefill and decode graphs. With both enabled, the policy requests dynamic
shapes for prefill and specializes decode for the current static cache and
batch shape. Each phase retains its own compiled callable. Set
`compile_decode=False` for eager decode. These settings control compilation.
CUDA graph capture and replay also depend on the backend and its mode.
The route report distinguishes requested compilation, installed callables and
fallback. The fused call counter measures eager execution only. Each kernel
declares its own packed layout. Unsupported layouts use ordinary projections.

For native paged text dispatch, enable fusion and trace fusion along with
the desired compile phases before calling `continuous_dispatch`. Each dispatcher
uses its own `BatchConfig.batch` as the maximum concurrent request count.
Pure decode projects one row per active request. Prompt and mixed steps use
the prefill graph with an upper bound of concurrency times the token width
of the current forward. For example, five requests processing eight tokens
each allow up to 40 projection rows. The kernel receives the actual row count
without padding inactive requests. K and N come from each projection. The
compiled region covers eligible projections and leaves mutable KV updates
outside the graph. Single-row calls specialize separately.

For up to eight active rows and K ≥ 512, the default Inductor policy uses
NVRTC-specialized launches directly for eligible continuous INT4 groups.
It caches the operand bindings and checks their owners, storage, strides,
versions and hooks before reuse. The native gated MLP can include gate/up,
SiLU, the gated product and the down projection in one region. SiLU and the
product round separately to the activation dtype. Other activations and
ineligible down projections retain the model's original continuation.
Whole-decoder graphs capture the original activation and down projection
to preserve their reduction order. The projection launch and graph planner
share `STRIPE_TRAITS`, which derives row capacity from warps per block.

Set `mode="reduce-overhead"` to capture these regions as CUDA graphs.
Prefill and decode capture separately for each live input shape. Layers on
the same dispatcher stream reuse input and scratch storage. Replay copies
in the current activation and returns an independent output. Larger batches
retain the bounded compiled route. For steady-state measurements warm each
phase and row count, including the final single request, before timing.
Check that `dispatcher.projection_context.captures` stays constant while
`replays` increases.

By default tracing uses the original projections. Experimental
`trace_fusion=True` with `fusion=True` allows eligible TorchLinear GPTQ
INT4 groups in FP16 or BF16 inference to run inside the compiled graph.
On NVIDIA CUDA (SM80 or newer), an NVRTC kernel reads packed views directly.
Single-token decode reads packed operands directly. Prefill can stage a
bounded weight tile for a cuBLASLt tensor-core GEMM with optional fused bias. Group
indices stay on the device. Unsupported layouts and CPU inputs bypass this
operator and use the original projections. Benchmark the actual model before
enabling this option.

`stream_workspace_bytes` limits the combined weight tile buffers for each
streaming TorchLinear call. The minimum is 64 columns times input width,
buffer count and activation element size. This setting does not enable
streaming or limit outputs, other temporary tensors or the native projection output.
Marlin lock buffers are reused per stream. QQQ scratch is local to each call.

### Compiled INT4 projection

| Field | Contract |
| --- | --- |
| Operation | For each output column, decode (code − zero) × scale using the source group map, multiply by the input, reduce over K, add the checkpoint bias once if present and round. |
| Regimes | With M flattened tokens, K input columns and N combined outputs, K ≥ 512 uses eight cooperating warps per 32 columns at M = 1. The native continuous path also specializes the cooperative reduction for M = 2. For other M > 1 calls, 16-byte-aligned inputs use cuBLASLt. Missing SDK, insufficient memory, unsuitable alignment or unsupported epilogues select the shared reduction for M ≤ 8 and warp MMA otherwise. For K < 512 the scalar FMA path serves M ≤ 256, K ≤ 128 and N ≤ 4096. Other eligible shapes use 16 × 8 × 16 MMA tiles with zero-filled tails. |
| Dispatch | Explicit trace fusion during inference on two or three eligible TorchLinear INT4 projections. Requires contiguous activations, nonempty dimensions, K and each output width divisible by eight, M ≤ 1,048,560 and signed 32-bit indexing. See `_FusionGroup._trace_projection` for hook, adapter, scale and streaming exclusions. |
| Layouts | INT32 packed weights along K and zeros along N, unit column stride, separate contiguous INT32 group maps, FP16 or BF16 scales shared in dtype across the group and optional activation-dtype biases. A bias-free group passes zero-length operands and skips the bias epilogue. The contiguous combined output is split into views. |
| Numerics | Widen stored scales to FP32 before decoding, then round weights to the input dtype. Accumulate and add bias in FP32. The FP64 oracle rounds the final reference to the output dtype. The production sweep uses absolute and relative tolerances of 0.002. BF16 can differ near rounding boundaries. |
| Determinism | Native kernels use a fixed reduction order without atomics. The SDK chooses a GEMM algorithm. Shape changes can change rounding order. |
| Architecture | NVIDIA SM80 and newer via NVRTC. Tested on NVIDIA PG506-230. |
| Resources | The 256-thread decode block uses 1 KiB of shared memory for one token, 2 KiB for two specialized rows and 8 KiB for the short fallback. Prefill reuses a decoded weight tile of at most 128 MiB plus an optional bias tile across all rows. This storage is local to the call and independent of streaming buffers. The SDK gets zero optional workspace. Other kernels use 32 or 128 threads per block. Register use depends on target. |
| Runtime | The graph contains a GPTQModel custom operator. The driver launches on the input device and current stream. Warm the kernels and SDK handle before capture. Small continuous regions support dispatcher-local CUDA graph replay as described above. |
| Selectability | Set `trace_fusion=False` to bypass this operator. The independent PyTorch oracle lives in `tests/test_execution_plan.py`. |
