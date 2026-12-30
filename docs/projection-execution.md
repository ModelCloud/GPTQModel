# Projection execution and normalization

## Inspect a loaded model

Call `snapshot = model.execution_plan()` on a GPT-QModel wrapper. Use
`snapshot.explain("model.layers.0.self_attn.q")` for one projection or
`snapshot.to_dict()` for a JSON-compatible inventory. The paths are relative
to the underlying model. A snapshot records dense Linear and BaseQuantLinear
modules without reading tensor contents or running a forward. Take a new
snapshot after changing adapters or fusion settings.

The kernel class, bits and format describe the installed module where exposed.
A missing activation dtype means the module has no observed eager dtype lock.
The bias field reports the current tensor and bias_policy reports the resolved
source requirement when available. Fusion describes the planner decision.
The planner's rejection appears in `fusion_reason`. For installed groups,
`fusion_blocker` reports common live restrictions such as training mode,
hooks, replacement and scoped bindings. Compare `fused_calls` across two
snapshots to see whether the group executed. These checks do not evaluate
input-specific guards, allocate packed operands or trace individual requests.

For a weighted selection, `adapter_terms` lists the rank and coefficient of
each update for this projection in application order. On TorchLinear,
`reduced_base_dtype` and `output_dtype` describe the requested reduction result
and final activation dtype after the first forward establishes an input dtype.
They do not describe the internal arithmetic of an individual CUDA kernel.

## Select adapters

After materializing the quantized model on its final device, register a local
PEFT adapter against explicit runtime paths. Use the activation dtype the
model will run with. Register all names before serving requests.

```python
import torch

def generate_with_finance_adapter(model, inputs):
    model.adapters.load(
        "finance", "./finance-lora",
        targets=["model.layers.0.self_attn.q"], dtype=torch.float16,
    )
    try:
        with model.adapters.use("finance"):
            print(model.execution_plan().explain("model.layers.0.self_attn.q"))
        return model.generate(inputs, adapters="finance", max_new_tokens=32)
    finally:
        model.adapters.unload("finance")
```

For in-memory adapters, use `model.adapters.register(name, {path: lora}, dtype=dtype)`.
Each projection must advertise LoRA support and have no existing static adapter.
Setup validates the shapes and prepares private operands before binding the targets.
A nested `use(None)` selects the base projection. Leaving a scope, including
by exception, restores its predecessor. Unloading drops future lookup by name.
Already active scopes retain their own references.

For synchronous eager execution, keep the same context. Do not share a populated
KV cache across adapters, compile or replace bound projections, change their
device or dtype, or rely on scope propagation through worker threads or
continuous decoding.

For [continuous text decoding](continuous-decoding.md), pass
`adapters="finance"` explicitly to the dispatcher or batcher at submission.
Omission selects the base model even inside a named scope. The worker groups
requests by captured registration and keeps prefix pages separate. Unloading
and registering the same name creates a new cache identity. Requests using
different adapters normally execute in separate batches. On a resident
native dense Gemma, Llama, Mistral, Qwen2 or Qwen3 decoder, `model.continuous_dispatch(group_adapters=True)` can
share single-token forwards across eligible Torch GPTQ and AWQ attention and MLP
targets. The same option works with `model.continuous_batcher`. Ineligible
requests keep separate execution.

To combine registered updates on a single request, pass
`adapters={"finance": 0.75, "coding": 0.25}`. The mapping identifies
a weighted sum. Each module adds its matching updates in name order
before the final cast. See [continuous decoding](continuous-decoding.md)
for coefficient validation and cache identity.

For a scheduler that already owns contiguous token rows, call
`model.adapters.project_segments(path, x, [("finance", 3), (None, 1)])`
before unloading the adapter. This lower-level inference helper accepts a
registered TorchLinear or AwqTorchLinear in eval mode and a matrix with four rows in this example.
It submits one base batch and applies updates to consecutive row slices. It
coalesces adjacent runs of the same adapter. The scheduler owns row ordering.
AWQ rounds the biased base to the activation dtype before applying row updates.
Torch GPTQ retains its wide base through adapter addition. Both return the
activation dtype. Native and fused backend subclasses remain ineligible.

## Execution changes

| Decision | Earlier behavior | Current behavior |
| --- | --- | --- |
| RMSNorm gain | Independent class bodies chose where to narrow | GainOrder selects the operation at construction |
| Scan boundary | Callers flattened and cast around the gate individually | scan_gate_output retains the accumulator through normalization |
| Projection bias | A permissive load could report a mismatch after assignment | ProjectionBias validates mapped bias keys before assignment |
| AWQ CPU | Untiled half products used the general reduction helper | Eligible bias-free projections can use direct CPU matmul |
| LoRA | Each projection held a single adapter | Opted-in targets resolve a concrete adapter in the request context |
| Projection fusion | Any adapter disabled the group | Fully covered static Torch GPTQ groups share a base projection |
| Continuous text | Workers lacked an explicit adapter choice | Each request retains its selection across decode steps and prefix reuse |
| VPTQ CUDA | Reduction kernels handled optional bias at runtime | An isolated [benchmark build](vptq.md) selects a compiled bias or bias-free reduction |
| Local normalization | 52 implementations were allowlisted | Shared operators own the reductions and the guard rejects local copies |
| Klear, Bailing MoE, Xing4.0 and LLaDA2 routed experts | Expert projections were excluded | The `expert_gate_up` override supports frozen static, named or weighted Torch GPTQ LoRA pairs |
| Scan precision | Autocast could narrow FP32 contractions | Shared scan precision guards protect recurrence and pre-norm residual handling |
| Output operations | Each backend selected bias and adapter rounding separately | [Shared helpers](adapter-output.md) own the generic adapter call and wide AWQ GEMV bias |
| Mixed requests | Each adapter selection required a separate forward | Eligible Gemma, Llama, Mistral, Qwen2 and Qwen3 requests can share a forward while retaining distinct prefix keys |
| Rank-16 dispatch | Eligibility checks lived in TorchLinear | Shared output helpers check the current binding and shape |

```mermaid
flowchart TD
    A[create_quant_module] --> B[ProjectionBias.resolve]
    B --> C{Mapped bias matches source?}
    C -->|No| D[Reject before assignment]
    C -->|Yes| E[Load and post_init]
    E --> F{FusionPlanner eligible?}
    F -->|Static frozen Torch LoRA on every slice| G[Shared packed projection]
    G --> H[_ProjectionLora.apply per slice before narrowing]
    F -->|Named routed expert pair| M{Frozen terms on both leaves?}
    M -->|Yes| G
    M -->|No| I[Independent projections]
    F -->|Other scoped or partial LoRA| I
    I --> J[ScopedAdapter or static binding]
    J --> K[Current Torch adapter output policy]
    F -->|Eligible without adapter| L[Existing fused executor]
    classDef failure fill:#ffe4e4,color:#610000
    class D failure
```

```mermaid
flowchart LR
    A[Scan accumulator] --> B[scan_gate_output]
    B --> C[Flatten and normalize with gate]
    C --> D[Cast to output projection dtype]
    E[RMSNorm] --> F{GainOrder}
    F -->|Round before gain| G[Normalize then cast then multiply]
    F -->|Round after gain| H[Normalize then multiply then cast]
```

### Compatibility boundaries

- Bias validation applies to converted modules carrying a source policy.
  Missing required bias is checked when the projection's qweight is selected.
  Explicit skips and unrelated partial loads retain their semantics.
- The direct AWQ product requires matching FP16 or BF16 operands on CPU,
  no autocast and the resolved bias-free layout. Other layouts retain their
  existing paths. See [AWQ tiling](awq-dequantize-tiling.md).
- [Projection fusion](fusion-planner.md) remains opt-in. Partial adapter
  coverage, trainable adapters and unsupported backends keep independent
  projections. Named routed experts require both leaves on the same manager
  before planning. A weighted selection can fuse when its frozen terms
  collectively cover gate and up. Partial, segmented and base selections
  use native expert projections. Each eligible slice owns its rank and scaling.
- Llama-family gain presets and gated scan paths in Mamba2, Zamba2 and Falcon H1
  retain existing checkpoint names. The modeling CI check catches new local
  reductions in named norm implementations and common pre-gate casts.
  All 52 former exceptions now delegate to shared operators. The check has
  no per-model exemptions.
  Independent reference tests remain necessary for numerical equivalence.

## Reproduce the fusion comparison

From a checkout with the test dependencies, run
`python -m tests.benchmark_projection_execution --device cpu` or replace
`cpu` with the desired CUDA device, for example `cuda:0`. The benchmark
checks output parity, then alternates independent and grouped projections
on the same tiny Llama fixture. It reports elapsed microseconds per group,
maximum absolute error, and additional peak allocated bytes on CUDA.
The benchmark covers one and 512 rows with 64 input channels and rank eight.
It measures projection dispatch and arithmetic only. Use a representative
model to estimate generation throughput.

## Full-model validation

Run `python -m tests.benchmark_model_execution /path/to/checkpoint --rank 8`
on a local Torch GPTQ Llama checkpoint with NVIDIA CUDA. The runner uses
the model tokenizer, seeded synthetic static LoRA, eager attention and
cached greedy generation. It checks all planned groups ran, compares prompt
logits and requires identical generated IDs. Use `--rank 0` for the base model.

A Llama 3.2 1B Instruct checkpoint quantized by RTN to four bits with group
size 128 ran all 32 groups on GB10. The default 114-token prompt produced
16 identical tokens with rank eight. All prompt top choices agreed. Maximum
absolute logit drift was 0.04297. Median wall time over five warm generations
fell from 403.81 to 377.08 ms. Peak allocated memory rose from 1,119,256,064
to 1,154,712,576 bytes. These sequential runs use one prompt and include
generation overhead. They do not establish task accuracy or a general speedup.
See [routed expert measurements](fusion-planner.md) for a separate MLP benchmark.

With `--rank 16` the same comparison gave 423.62 versus 397.30 ms and
1,126,858,240 versus 1,162,314,752 peak allocated bytes. Maximum absolute
logit drift was 0.03906 with full prompt top-1 and generated token agreement.
These GB10 measurements do not exercise the SM89 or gfx1201 prefill kernels.

## Mixed adapter benchmark

Run `python -m tests.benchmark_adapter_cohorts /path/to/checkpoint` with the
same Llama checkpoint or a local dense Gemma, Mistral, Qwen2 or Qwen3 Torch GPTQ or AWQ checkpoint.
The benchmark reads `text_forwards`, `mixed_adapter_forwards` and
`mixed_adapter_rows` from `dispatch.cache_stats()`. It checks that all
four rows participate in every grouped step. The benchmark registers rank-eight and rank-16 updates
on Q and V, then submits four requests for the base, each name, and a weighted
mixture. Each uses the same six-token prompt and generates eight tokens.
Prefix reuse is disabled. After warmup it alternates execution order twice
and checks every generated sequence against separate forwards.

| GB10 execution | Model calls | Median time for four requests | Peak allocated bytes |
| --- | ---: | ---: | ---: |
| Separate | 52 | 1,146.58 ms | 1,085,788,672 |
| Grouped | 13 | 483.68 ms | 1,084,473,344 |

The four requests produced two distinct sequences. All four matched their
respective baselines. The comparison includes submission and scheduling.
It measures this synthetic workload with a shared GPU.

The same four-request comparison on local RTN INT4 group 128 Qwen checkpoints
used a five-token prompt and eight generated tokens per request. Each grouped
run reported 12 mixed forwards and 48 mixed rows. Every sequence matched its
separate baseline. Peak memory includes model weights and live allocations.

| GB10 checkpoint | Calls | Separate → grouped median | Separate → grouped peak bytes |
| --- | ---: | ---: | ---: |
| Qwen2.5 0.5B Instruct | 48 → 12 | 1,439.55 → 603.33 ms | 503,958,528 → 504,088,576 |
| Qwen3 0.6B | 48 → 12 | 1,879.48 → 779.52 ms | 626,618,880 → 631,007,744 |

Qwen2.5 produced two distinct sequences and Qwen3 produced three. The
smaller call count reduced elapsed time on these prompts and increased
peak memory slightly. These measurements do not qualify MoE variants.
