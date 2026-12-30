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
different adapters can be pending together and execute in separate batches.

To combine registered updates on a single request, pass
`adapters={"finance": 0.75, "coding": 0.25}`. The mapping identifies
a weighted sum. Each module adds its matching updates in name order
before the final cast. See [continuous decoding](continuous-decoding.md)
for coefficient validation and cache identity.

For a scheduler that already owns contiguous token rows, call
`model.adapters.project_segments(path, x, [("finance", 3), (None, 1)])`
before unloading the adapter. This lower-level inference helper accepts a
registered TorchLinear in eval mode and a matrix with four rows in this example.
It submits one base batch and applies updates to consecutive row slices. It
coalesces adjacent runs of the same adapter. The scheduler owns row ordering.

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
| Klear, Bailing MoE, Xing4.0 and LLaDA2 routed experts | Expert projections were excluded | The explicit `expert_gate_up` override can pair frozen Torch GPTQ LoRA leaves within each expert |
| Scan precision | Autocast could narrow FP32 contractions | Shared scan precision guards protect recurrence and pre-norm residual handling |
| Output operations | Each backend selected bias and adapter rounding separately | Shared helpers handle adapters and wide AWQ GEMV bias across 14 backend files |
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
    F -->|Scoped or partial LoRA| I[Independent projections]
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
  coverage, named bindings, trainable adapters and unsupported backends keep
  independent projections. Each eligible static slice owns its rank and scaling.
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
