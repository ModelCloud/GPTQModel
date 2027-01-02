<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Continuous decoding and prefix reuse

Use `model.continuous_batcher()` to let a worker admit new prompts while
existing requests generate tokens. Use `model.continuous_dispatch()` when
your application owns the scheduling loop. The example below uses a
standalone Llama decoder to show exactly when a shared prefix saves work.

For a tested throughput profile, see [Llama 3.2 1B INT4 with NF12 and SealKV](#llama-32-1b-int4-with-nf12-and-sealkv).

## Before you start

- Load a supported model in evaluation mode on one resident CPU or GPU.
  For a multi-GPU host, specify a device such as `device="cuda:0"`.
  CPU offload hooks and sharded placement are incompatible with this path.
- Packed model weights are independent of KV compression. Dense KV is the default.
- Submit a nonempty sequence of vocabulary IDs and a positive token limit.
  For text generation the worker returns **new IDs only**. Do not remove the
  prompt length from the result. Use a context manager to close the worker.

[Batcher and standalone examples](../README.md#continuous-decoding-with-a-native-kv-cache) · [Serving API](https://github.com/ModelCloud/GPTQModel/wiki/Serving#continuous-generation)

## KV caching

**Paging controls storage. Radix matching controls reuse.** The dispatcher
stores each layer's keys and values in pages. A bounded radix index maps a
parent page and the next token IDs to an immutable page. Requests on the same
dispatcher can use those pages without running the model again for the shared
tokens. Use one dispatcher per immutable model and cache policy. Select named
LoRA registrations explicitly per text request as described below.
Ordinary `generate()` calls do not share this index.

For example, with four tokens per page, warm the index with
`[1, 2, 3, 4, 5, 6, 7, 8, 9]`. A later request for
`[1, 2, 3, 4, 5, 6, 10]` shares the first page and copies the two matching
dense positions of the second page into its own writable tail. It evaluates
token `10` for the next logits. Changing the branch cannot modify the first
request's KV. Even an identical text prompt replays its last token.

```python
from gptqmodel import KVCacheConfig, RadixConfig

def run_cached(model):
    policy = KVCacheConfig(backend="paged", tokens_per_page=4, radix=RadixConfig(max_pages=64))
    with model.continuous_batcher(kv=policy) as worker:
        worker.submit([1, 2, 3, 4, 5, 6, 7, 8, 9], max_new_tokens=1).result()
        tokens = worker.submit([1, 2, 3, 4, 5, 6, 10], max_new_tokens=1).result()
        return tokens, worker.cache_stats()
```

### One policy per call

Pass a complete policy to `GPTQModel.load`, `model.configure_kv(policy)`, or
the `kv` keyword of `generate`, `generate_batch`, `continuous_dispatch` and
`continuous_batcher`. A call replaces the entire model policy for that call.
Omitting `kv` inherits the model policy. Use `model.configure_kv(None)` to
clear it. Existing workers keep their policy. The standalone Torch wheel
exports the same types for paged dispatch.

```python
from gptqmodel import GPTQModel, KVBitsConfig, KVCacheConfig, RadixConfig, SealKVConfig

def decode(path, input_ids):
    policy = KVCacheConfig(
        backend="paged",
        tokens_per_page=16,
        radix=RadixConfig(max_pages=256, max_state_bytes=1 << 30, partial_prefix=True),
        quantization=SealKVConfig(bits=KVBitsConfig(key=4, value=3)),
    )
    model = GPTQModel.load(path, kv=policy)
    packed = model.generate(input_ids, max_new_tokens=32, do_sample=False)
    dense = model.generate(input_ids, max_new_tokens=32, kv=KVCacheConfig(backend="paged"))
    return packed, dense
```

| Backend | Quantization | Prefix reuse |
| --- | --- | --- |
| `dynamic` (default) | Dense, SealKV or TurboQuant | No radix index |
| `static` | Dense | No radix index |
| `paged` | Dense or plain SealKV on eligible full-attention decoders | Set `radix=RadixConfig()` to enable |

A paged policy uses 16 tokens per page by default. Set `attn="gather"` to
use contiguous attention operands instead of native page attention.
`radix=None` or `max_pages=0` disables cross-request reuse. The state byte
budget covers reusable recurrent snapshots. Disable `partial_prefix` for
whole-page matches only.

### HTTP batch and queue limits

The native HTTP server always uses **continuous batching**. As each request
finishes, the scheduler can admit the next waiting request while others keep
generating. There is no separate switch. `ServerConfig(batch=1)` keeps the
same scheduler and limits it to one active request.

Each active chat request holds a slot from tokenization through response generation. A forward pass
can contain fewer rows when requests are at different decoding steps.

| ServerConfig setting | Default | Meaning |
| --- | --- | --- |
| `batch` | 2 | Maximum active requests and maximum sequences per native batch. Must be positive. |
| `queue` | 4 | Additional FIFO waiters before tokenization. Zero rejects overflow immediately. |

```python
from gptqmodel import ServerConfig

async def start(model):
    ready = model.serve(ServerConfig(port=8000, batch=2, queue=4))
    if await ready:
        print("Ready for requests")
```

With two active requests and four waiting, a seventh receives HTTP 429
with `Retry-After: 1`. Shutdown rejects queued requests with HTTP 503.
Native batched chat requires a resident model and greedy decoding with
one choice and no stop strings. HTTP queue limits apply only to serving.

### Batch limits

Previously each dispatcher read its own size argument and validated it independently.
Use `batching=BatchConfig(batch=4)` for `continuous_dispatch`,
`continuous_batcher` or `generate_batch`. Import `BatchConfig` from either
`gptqmodel` or `gptqmodel_torch`. For serving, pass
`ServerConfig(batch=4, kv=policy)`.

```mermaid
flowchart TD
    A["BatchConfig"] --> B{"Positive integer limits or None?"}
    B -->|No| C["Reject before admitting requests"]
    B -->|Yes| D["Native dispatcher"]
    B -->|Yes| E["Runtime batch scheduler"]
    D --> F["Fixed request cap, default 2"]
    E --> G["Resolve workload and memory limits on a copy"]
    G --> H["Cap active requests by the token budget"]
```

The native dispatcher requires a fixed request cap. Only the runtime scheduler
supports `max_batch_tokens` and automatic request sizing with
`batch=None`. For additional runtime options, use
`ContinuousBatchingConfig(batching=limits)` and omit the separate `batching`
argument. Destroy a cached runtime manager before changing its batch limits.

With a paged policy, `generate` accepts greedy decoder-only token batches
with optional binary left-padding masks and a positive `max_new_tokens`.
`generate_batch` accepts unpadded token lists. Each call builds a fresh
dispatcher. Keep a dispatcher or batcher alive for reuse across calls.
Sampling, beams and framework-specific batch options are rejected on this
path. Without a policy, ordinary generation uses the underlying model defaults.
MLX supports dynamic policies only.

### Quantization and ownership

Both codecs use `bits=KVBitsConfig(key=4, value=4)` by default. Set
`quantization=None` to request dense KV explicitly.

Paged SealKV seals each completed page after the forward succeeds. It stores
packed codes, means, steps and scales. Unlike the ordinary generation cache,
the paged path uses the page boundary instead of a sink and rolling window.
Partial tails remain dense. A packed page is shared only as a whole because
its mean depends on all its tokens. Reusing a fragment would introduce
information from a different continuation. For the example above, K4V4
reuses four tokens and computes the last three. Quantization is lossy and can
change generated tokens. Compare warm and cold runs with the same policy.

This codec requires token-wise text decoding, dense K/V layers and power-of-two
head widths of at least eight. Recurrent, private multimodal, sliding-window,
replay and full-prefill layouts cannot use paged SealKV. TurboQuant, MLX-only
features and fitted value scales are separate generation policies.

Multi-request stream reads (`gptqmodel_torch/paged_stream.py`) stage at most
12 MiB of rows beside the output instead of half the batch, while keeping the
previous dtype promotion, shape errors and gradient fallback. The before/after
measurements and diagrams are in
[KV codec seal staging and paged-stream row groups](kernel-scratch-lifecycle.md#kv-codec-seal-staging-and-paged-stream-row-groups).

### Admission and attention

| Stage | Previous behavior | Current behavior |
| --- | --- | --- |
| Admission | Match complete pages | Also fork a matching dense span when safe |
| Decode | Gather all pages for attention | Eligible layers can stream page spans directly |
| Publication | Dense full pages | Dense or sealed full pages, plus bounded dense prompt tails |
| Measurement | Scheduler steps | Per-dispatcher counters and KV payload sizes |

```mermaid
flowchart TD
    A[ContinuousDispatch admission] --> B{Reusable text prefix?}
    B -->|No| C[Start private state]
    B -->|Yes| D[Share complete matching pages]
    D --> E[Copy eligible partial span into private tail]
    E --> F[Forward remaining tokens]
    C --> F
    F --> G{Eligible single query?}
    G -->|Native| H[Attend to page spans and merge log normalizers]
    G -->|Other| I[Gather for model attention]
    H --> J{Forward succeeded?}
    I --> J
    J -->|Yes| K[Seal if enabled and publish eligible spans]
    J -->|No| L[Discard failed request state]
```

The direct path supports ordinary grouped-query softmax in the shared
standalone decoder and integrated Llama and Qwen3 hooks. It folds query
groups into the query dimension without repeating KV. On NVIDIA SM80+ with
`cuda.bindings` and NVRTC, unmasked FP16 and BF16 queries with
head width 64 or 128 can use one fused CUDA kernel per request per layer. It
reads complete 16-token pages and a dense tail. For K4V4 the kernel
unpacks codes in registers and rotates the query and weighted result once.
It does not reconstruct full pages in device memory.
Each completed K4V4 page uses one allocation per device across layers.
A request reuses its layer pointer tables while appending to the dense tail.
A new sealed page, a different prefix or a stream change requires a rebuild.

Other eligible layouts use per-page PyTorch FlashAttention or Torch math
with FP32 log-sum-exp merging. Both paths avoid full-history concatenation.
Dense gathering can still be faster, particularly for short contexts.
Measure on your workload. Multi-token prefill and custom attention keep their
model path. Specialized dispatchers may expose different controls.

The index evicts least recently used eligible leaves. Eviction never removes
a live request's KV. Short dense prompt snapshots use spare index capacity.
Sliding windows and recurrent layouts retain complete-boundary semantics.
Private requests, full-prefill caches and replay paths do not enter the
text radix index.

### Reading cache statistics

Call `cache_stats()` on the dispatcher or worker. The immutable snapshot
counts eligible text admissions (`requests`), requests reusing at least one
token (`hits`), `hit_rate`, `partial_hits`, `reused_tokens`, `evictions`,
`prefix_pages`, `prefix_state_bytes` and direct layer calls (`native_calls`).
`text_forwards` counts completed text model calls, excluding exact prompt
cache restores. `mixed_adapter_forwards` counts successful single-token
forwards combining distinct adapter selections. `mixed_adapter_rows` counts
all rows in those forwards, including unadapted rows. For example, four
different selections advancing together through three steps add three
mixed forwards and twelve rows. The counters store no request identifiers
or adapter names.

A partial hit also counts as a hit. With no admissions the hit rate is zero.

`kv_bytes` counts unique live and indexed KV tensor payloads. Compare it with
`dense_equivalent_bytes` using `compression_savings_bytes`. `shared_bytes`
counts duplicate payloads avoided by concurrent active references. These
are separate measurements. They exclude allocator overhead, codec tables,
CUDA pointer tables, temporary workspace, model weights and specialized exact-prefill caches.
A page budget is not a cap on total device memory.

See the [decoder contract](../contracts/model/paged-kv.md) for model onboarding.

## Measure prefix reuse in scheduler steps

This helper uses the public scheduling API. Call `compare_prefix_reuse(model)`
on a standalone Llama checkpoint with at least ten vocabulary entries.
The first request warms the cache. The second shares four tokens, then
changes the last one. Both requests ask for a single new token.

```python
from gptqmodel_torch import KVCacheConfig, RadixConfig

def compare_prefix_reuse(model):
    def run(capacity):
        policy = KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig(max_pages=capacity))
        dispatch = model.continuous_dispatch(kv=policy)

        def one_token(name, prompt):
            dispatch.submit(name, prompt, max_new_tokens=1)
            for steps in range(1, len(prompt) + 1):
                events = dispatch.step()
                if events:
                    (request_id, token, finished), = events
                    assert request_id == name and finished
                    return steps, token
            raise AssertionError("No token produced")

        one_token("warm", [1, 2, 3, 4, 5])
        return one_token("late", [1, 2, 3, 4, 9])

    cold_steps, cold_token = run(0)
    warm_steps, warm_token = run(4)
    assert cold_token == warm_token
    return cold_steps, warm_steps
```

For the token-by-token Llama path this returns `(5, 1)`. With sharing
disabled, the second request processes all five prompt tokens. With sharing
enabled, the dispatcher restores two complete pages and processes token
`9` to produce logits. An empty event list during prefill is normal.
These counts measure scheduler steps, not elapsed time.

| Observation | What to check |
| --- | --- |
| Both runs take five steps | Use the same dispatcher for both requests within a run. Confirm the common prefix includes full pages and the page budget can retain them. |
| A repeated prompt still needs a forward pass | The paged text path processes the final prompt token to obtain next-token logits. Some full-prefill decoders have a separate exact-prompt cache. |
| Memory exceeds the prefix budget | `radix.max_pages` limits reusable pages. Active request state and temporary attention tensors also occupy memory. Set it to zero to disable prefix reuse. |
| A duplicate ID raises an error | Give each live request its own ID. Finish the request or call `dispatch.cancel(request_id)` before reusing it. |

## Named LoRA adapters for text

[Register named LoRA projections](projection-execution.md) after device placement
and before starting the dispatcher. Pass a name to each text request using
`dispatch.submit("a", ids, adapters="finance", max_new_tokens=32)` or
`batcher.submit(ids, adapters="finance", max_new_tokens=32)`. Omitting the name
selects the base model even inside an eager adapter scope.

To combine updates, pass `adapters={"finance": 0.75, "coding": 0.25}` to
`generate` or either submission API. For an eager scope, use
`model.adapters.use({"finance": 0.75, "coding": 0.25})`. Each coefficient
multiplies that adapter’s PEFT-scaled update on the projections it targets.
The base projection and bias contribute once. Names are sorted before
accumulation. Weights may be negative and are used without normalization.
Use a nonempty mapping and finite weights within the FP32 range. Zero-weight entries still
require a registered name. An all-zero mapping selects the base model.

The scheduler resolves all names when the caller submits the request. The
ordered registration identities and coefficients determine which mixtures
can share prefix pages and execute together. Changing any contributing weight
or replacing a contributing registration creates a fresh namespace. By default, requests
with different registrations run in separate forward calls. Requests with the
same registration can batch when their model and cache layouts permit it.
The shared page budget applies across all registrations. Each has its own
radix root and exact prefill keys. Unloading a name leaves queued and active
requests on their original weights. Reusing that name starts a cold cache
namespace. Cached pages keep only the registration identity and release their
slots through normal eviction.

Named selection supports resident text decoders. Encoder inputs, private
processor inputs and specialized speech and diffusion workers are unsupported.
Keep model topology, dtype and device placement fixed while serving.

### Share a forward across different LoRA selections

Use `model.continuous_dispatch(group_adapters=True)` or
`model.continuous_batcher(group_adapters=True)` to let compatible requests
share a single base forward. This opt-in path supports native dense Gemma, Llama, Mistral,
Qwen2 and Qwen3 causal decoders in evaluation mode. Every selected adapter
must target ordinary `TorchLinear` or `AwqTorchLinear` attention or MLP
projections that preserve row order. A one-token
step then runs each base projection once for the batch and adds each low-rank
update to its own rows. This also works with weighted selections and base rows.

Each selection keeps its own cache namespace. MoE and multimodal variants,
other models, shared or custom projections, replay and full-prompt execution
retain separate registration
groups or their private execution path. Hardware and batch shape affect
whether grouping improves throughput. Compare both settings with your request
distribution before enabling it in production.

## Conditioned inputs

For decoder-only multimodal generation, pass the processor mapping with
its text IDs. For encoder-decoder generation, use the decoder start token
as the prompt and provide the encoder inputs through `processor_inputs`.
Conditioned requests keep private state. Identical text can describe
different images or recordings.

```python
def generate_with_image(model, processor, prompt, image):
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    with model.continuous_batcher() as batcher:
        return batcher.submit(
            inputs["input_ids"][0], processor_inputs=inputs, max_new_tokens=32
        ).result()
```

## Model-specific behavior

- Recurrent and hybrid models preserve their own state. Diffusion models
  emit committed tokens according to their refinement rules. BLT recomputes
  prefixes because byte patch boundaries can change.
- Parakeet returns transcription tokens and durations. MusicGen returns
  aligned codebook frames. LocateAnything dispatch uses the greedy language
  head. Use native generation for multi-token localization.
- For HTTP chat, `model.serve(ServerConfig())` accepts compatible
  single-choice greedy text requests with an EOS token or token limit.

[Dispatcher tests](../tests/test_continuous_dispatch.py) · [Model-family parity tests](../tests/test_continuous_dispatch_families.py)

### Packed BF16 endpoints and chunked Llama prefill

For a native quantized Llama decoder with tied BF16 embedding and head
weights, call `pack_tied_bf16(model.model)` from
`gptqmodel.utils.nf12_serving` after placement and optimization, before
creating dispatchers. This in-place inference conversion shares one NF12
table across the two endpoints. It also packs compatible BF16 RMSNorm
gains, restoring each vector only when the norm runs. The INT4 projections
and scales are unchanged. Use an evaluation model on one NVIDIA GPU with
no hooks on the converted modules. Use the original checkpoint for saving,
training or later device changes.

For throughput on supported Llama models, pass `prefill_chunk_size="auto"`
to `model.continuous_dispatch`. The dispatcher chooses a fixed power of two
at construction, capped at 2,048 tokens and the KV page size. On CUDA it
budgets one quarter of free device memory across configured batch slots,
estimating 128 KiB of temporary storage per token based on Llama 3.2 1B
BF16 measurements. This heuristic cannot guarantee a fit for other models
or changing memory pressure. CPU uses only the page and token caps.

Pass a positive integer to pin the maximum chunk width. Leaving it unset
keeps token-wise scheduling. Chunk size can change floating-point rounding
and greedy output. Check quality on your workload before switching.

Previously every projection used the configured batch times the input
width as its row bound. Independent prompt chunks now use their actual
width so the compiler can specialize to the singleton prompt shape.

```mermaid
flowchart TD
    A["Configure dispatcher"] --> B{"Chunk setting"}
    B -->|Auto| C["Choose width once from memory, slots and page size"]
    B -->|Integer| D["Use explicit width"]
    B -->|Unset| E["Token-wise schedule"]
    C --> F["Limit by remaining prompt and page space"]
    D --> F
    F --> G["Run one prompt with the current width as row bound"]
    G -->|More prompt| F
    G -->|Complete| H["Batch compatible decode requests"]
    E --> H
```

With 4,096-token pages and a selected width of 2,048, an 8,192-token
prompt takes four chunks and seals twice. Pass a paged KV policy with
`SealKVConfig(bits=KVBitsConfig(key=4, value=4))` and `attn="gather"`.
For contiguous codec inputs on NVIDIA SM80 or newer with the CUDA driver
bindings, the integrated dispatcher uses native trellis encoding and
reconstruction for 64-wide FP16/BF16 rows at four bits. The persistent
fields are packed codes, packed mean, BF16 step and BF16 scale. Other
widths and devices keep the existing codec. Sealing is lossy. Compare
packed and unpacked weight runs using identical page sizes and KV policy.

## Llama 3.2 1B INT4 with NF12 and SealKV

Use this throughput profile as a starting point for two concurrent requests
on one NVIDIA GPU. It targets the pinned GPTQ INT4 checkpoint below and
requires a GPTQModel checkout containing #12749, BF16 support,
the CUDA toolkit and CUDA driver bindings. The library still defaults to
token-wise prefill.

1. Load the INT4 checkpoint on one device. Enable fusion and compile
   prefill and decode separately with `OptimizationConfig`.
2. After optimization, pack the tied embedding and output head together
   and pack the RMSNorm gains with NF12. This modifies the model in place
   for inference. The quantized projections stay INT4.
3. Use 4,096-token KV pages, SealKV K4V4, gather attention and no radix
   reuse. Automatic sizing targets 2,048 prompt tokens per step and may
   select less under memory pressure. Print the resolved width to check it.

```python
import os

import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, KVBitsConfig, OptimizationConfig, PlacementConfig, SealKVConfig
from gptqmodel.utils.nf12_serving import pack_tied_bf16
from gptqmodel_torch import BatchConfig, KVCacheConfig

optimization = OptimizationConfig(
    fusion=True,
    trace_fusion=True,
    compile_prefill=True,
    compile_decode=True,
    mode="reduce-overhead",
)
kv = KVCacheConfig(
    backend="paged",
    tokens_per_page=4096,
    quantization=SealKVConfig(bits=KVBitsConfig(key=4, value=4)),
    attn="gather",
    radix=None,
)
batching = BatchConfig(batch=2)

if torch.cuda.is_available() and not torch.version.hip and torch.cuda.is_bf16_supported():
    path = snapshot_download(
        "ModelCloud/Llama-3.2-1B-gptqmodel-ci-4bit",
        revision="f54bf6c2ab9efea7f0a50239d34cb84546d0f6e5",
    )
    tokenizer = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    with torch.inference_mode():
        model = GPTQModel.load(
            path,
            backend=BACKEND.TORCH,
            placement=PlacementConfig(device="cuda:0"),
            dtypes=DtypeConfig(compute=torch.bfloat16),
        )
        model.optimize(optimization)
        pack_tied_bf16(model.model)
        dispatch = model.continuous_dispatch(
            batching=batching, prefill_chunk_size="auto", kv=kv,
            prefill_graph=True, decode_graph=True,
        )
        print("Selected chunk width", dispatch.prefill_chunk_size)
        prompts = ["The capital of France is", "The largest ocean is"]
        outputs = [[] for _ in prompts]
        for i, prompt in enumerate(prompts):
            ids = [128000] + tokenizer.encode(prompt, add_special_tokens=False).ids
            dispatch.submit(i, ids, max_new_tokens=16, eos_token_ids=(128001,))
        remaining = len(prompts)
        while remaining:
            for i, token, done in dispatch.step():
                outputs[i].append(token)
                if done:
                    remaining -= 1
        for tokens in outputs:
            print(tokenizer.decode(tokens))
        print(dispatch.graph_stats())
else:
    print("This profile requires an NVIDIA GPU with BF16 support.")
```

The short prompts exercise scheduling and generation. Use a prompt at least as long as the selected chunk to exercise full-width prefill replay. A page seals once
it fills. Use prompts of at least 4,096 tokens to exercise compression.
The BOS and EOS IDs here belong to this checkpoint.

### Measured performance and quality

With both graph flags disabled, two synthetic prompts of 32,768 tokens each, followed by
64 decode steps, ran on a shared NVIDIA PG506-230 with PyTorch 2.15.0+cu132.
The rates below combine both requests. Warm up each width before timing
to exclude initial compilation and graph capture. Prefill includes sealing
and the first output. Peak allocated memory includes the model.

| Prefill width | Prefill tokens/s | Decode tokens/s | Peak prefill MiB |
|---|---:|---:|---:|
| 128 | 2,341 | 33.4 | 1,927 |
| Auto selected 2,048 | 10,190 | 34.8 | 2,137 |

In this run, 2,048 gave 4.35× the prefill throughput for 210 MiB more
peak allocation. Shared GPU load varied across runs. Pin
`prefill_chunk_size=128` to reproduce the smaller baseline.

On 32,768 tokens of repository text, perplexity was 9.3529 at 128 and
9.3561 at 2,048. All nine greedy tokens matched on that sample. On a
4,096-token sample the ninth token differed. Both runs used NF12 and
SealKV, so this comparison isolates chunk width. Validate quality on
your own prompts before deployment. See the
[benchmark and validation report](https://github.com/ModelCloud/GPTQModel/pull/12741).

### One CUDA Graph per active decode batch

The flags below belong to `model.continuous_dispatch()`. Both default
to `False` and require their respective `OptimizationConfig` compilation
switch, fusion, trace fusion and Inductor in `reduce-overhead` mode.

| Flag | What gets captured | What stays outside |
|---|---|---|
| `prefill_graph=True` | Eligible fused INT4 projections at the configured full chunk width | Attention, shorter chunks and unsupported projections use their usual paths |
| `decode_graph=True` | Embedding through greedy selection in one replay per eligible batch, plus a separate reusable graph for K4V4 sealing | Scheduling, page allocation, publication and delivery of token IDs |

Use `prefill_chunk_size="auto"` or a positive width with prefill capture.
The dispatcher bounds the width by the page size. Projection groups with
the same shape share staging buffers and a stream. Captured operations
unpack weight tiles on every replay. Capturing prefill reserves extra
activation memory. Disable `prefill_graph` first on memory-limited devices.

Call `dispatch.graph_stats()` between steps. Each entry contains cumulative
`captures` and `replays` for that dispatcher. The `prefill` entry counts
full-width projection graphs, `decode` counts whole forwards, `seal` counts
individual K or V slots and `projection` counts the existing small-row
projection graphs. A full page for 16 layers has 32 slots. The two-request
Llama profile replaces 32 projection replays with one decoder replay.
Warm each active batch size and at least one full page before timing.
Confirm capture counts stay fixed during measurement. These counters do
not include Dynamo compilation.

```mermaid
flowchart TD
    A["Scheduler groups requests"] --> B{"Eligible single-token decode"}
    B -->|No| C["Existing prompt or projection path"]
    B -->|Yes| D["Stage token IDs and positions"]
    D --> E["Refresh page addresses on admission, regrouping or rollover"]
    E --> F["Replay one graph for the active batch size"]
    F --> G["Seal completed pages and return greedy tokens"]
```

The device path requires an immutable, hook-free evaluation model with
fixed rotary frequencies, capture-safe projections and BF16 on SM80 or
newer. It uses 64-wide heads, 4,096-token K4V4 pages and disabled radix
reuse. With `BatchConfig(batch=8)`, the dispatcher captures one graph for
each active count from 1 through 8 on first use. Returning to a count
reuses its graph. Each additional captured size retains its own buffers.
The eligible range is available as `dispatch.decode_plan.batch_sizes`
when a plan exists. Its upper bound is the smallest of the configured
batch, the attention grid limit and the projection kernel's row capacity
(currently eight warps per block, one per row).

Larger groups, adapter selections
and prompt processing retain the ordinary dispatcher. Recreate the
dispatcher after changing weights, hooks or execution policy.

Each layer appends to a private dense tail and reads sealed pages directly
through a device pointer table. The attention kernel combines 32 partial
softmax results in FP32. Only the live request owns its pages. The table
is invalidated when a page seals. Graphs and workspace live in the
dispatcher and are never serialized. The graph uses packed-domain
attention, so rounding can differ from reconstructing the full KV history.

### Both graph flags enabled

The following paired run used two 32,768-token repository-text prompts,
2,048-token chunks and 256 timed decode steps per request on a shared
NVIDIA PG506-230. Both configurations used the same compiled profile.
The baseline ran first. A 4,096-token warmup covered initial compilation,
capture and sealing before measuring each configuration.

| Both flags | Prefill tokens/s | Decode tokens/s | Peak prefill MiB | Peak decode MiB |
|---|---:|---:|---:|---:|
| Off | 12,371 | 33.15 | 2,137 | 1,806 |
| On | 13,876 | 72.57 | 2,246 | 1,758 |

Rates combine both requests. Peak allocated memory includes the model.
The first prediction and all 256 subsequent greedy tokens matched for
both requests. A second run in reverse order also matched all 514 IDs.
The extra prefill buffers raised peak allocation on this workload.
The sample does not establish equivalence or speedups on other inputs.

## Tiny Qwen MoE profiles

Run the [seeded CUDA benchmark](../scripts/bench_tiny_qwen_moe.py) from the
repository root. It constructs native text models with synthetic weights.
It packs the attention projections as symmetric INT4 with group size 128,
encodes the untied embedding and output head independently in NF12, and
keeps the four top-2 experts per layer in BF16. Both runs use grouped
expert prefill and batched single-token routing.

```bash
PYTHONPATH=. python scripts/bench_tiny_qwen_moe.py qwen3 --batch 4 --prompt 32768 --steps 256
PYTHONPATH=. python scripts/bench_tiny_qwen_moe.py qwen4 --batch 4 --prompt 32768 --steps 256
```

For the benchmark's placed, packed evaluation wrapper, enable the two
projection phases before creating the scheduler.

```python
from gptqmodel import OptimizationConfig


def optimize_moe(wrapper):
    wrapper.model.set_experts_implementation("grouped_mm")
    policy = OptimizationConfig(
        fusion=True, trace_fusion=True, compile_prefill=True,
        compile_decode=True, mode="reduce-overhead",
    )
    wrapper.optimize(policy)
    return policy
```

### Qwen3 MoE

The two-layer fixture has 64-wide heads, fixed rotary frequencies and
intact expert banks. It uses one graph per active decode size, including
routing and greedy sampling. Eager routing, defused experts, sliding
windows and router output requests are ineligible for this graph.
Recreate the dispatcher after changing the expert plan.

```python
from gptqmodel import KVBitsConfig, SealKVConfig
from gptqmodel_torch import BatchConfig, KVCacheConfig


def qwen3_dispatch(wrapper):
    optimize_moe(wrapper)
    return wrapper.continuous_dispatch(
        batching=BatchConfig(batch=4),
        prefill_chunk_size=1024, prefill_graph=True, decode_graph=True,
        kv=KVCacheConfig(
            backend="paged", tokens_per_page=4096, radix=None, attn="gather",
            quantization=SealKVConfig(bits=KVBitsConfig(4, 4)),
        ),
    )
```

### Qwen4 MoE text

The three-layer fixture uses two recurrent layers and one indexed
attention layer. Its QKV fusion preserves the extra query gate. A single
CUDA graph advances the recurrent mixers, updates indexed KV, selects
groups, runs SDPA and MoE routing, and feeds the greedy token back into
the next replay. The first prefill warms the graph and restores the
recurrent state before decoding. Reuse the same graph for another
unpadded prompt batch with the same row count and capacity.

Pass a fresh packed wrapper to each helper. Both call `optimize_moe` once.
For Qwen4 use equal-length CUDA token IDs shaped
`[batch, length]`. The capacity includes the prompt and decode positions.

```python
import torch
from gptqmodel.models.fusion import ContinuousProjections
from gptqmodel.models.ports.qwen4.decode_graph import Qwen4DecodeGraph

@torch.inference_mode()
def qwen4_decode(wrapper, ids):
    policy = optimize_moe(wrapper)
    runner = ContinuousProjections(policy)
    runner.prefill_width = ids.size(0) * 128
    graph = Qwen4DecodeGraph(
        wrapper.model, runner, batch=ids.size(0),
        capacity=ids.size(1) + 256,
    )
    first = graph.prefill(ids, chunk_size=128)
    return graph.decode(first, steps=256)  # [256, batch]
```

The default `compact_kv=True` gathers at most five active rows per KV
head for SDPA. This speeds up long-context decode and can change BF16
rounding and greedy token choices. Set `compact_kv=False` to preserve
token positions with a fixed attention mask. Both modes keep BF16 KV storage. The Qwen4 graph uses
fixed batches and does not use SealKV, padding, PLE or the multimodal
wrapper. See the [indexer contract](../contracts/kernel/qwen4-index.md)
for the supported geometry and tie policy.

```bash
PYTHONPATH=. python scripts/bench_tiny_qwen_moe.py qwen4 --no-compact-kv
```

### Measurements

Paired runs on shared NVIDIA PG506-230 GPUs with four 32,768-token
prompts and 256 timed decode steps. Rates are aggregate tokens/s.
Memory is peak allocated MiB. Each run warmed up before timing and
checked for additional captures. The eager baseline uses the same
weights and cache settings with fusion and compilation disabled.

| Model | Mode | Prefill tokens/s | Decode tokens/s | Prefill MiB | Decode MiB |
|---|---|---:|---:|---:|---:|
| Qwen3 MoE | Eager gather | 102,724 | 285.0 | 252.8 | 150.7 |
| Qwen3 MoE | Whole decode graph | 115,917 | 2,003.3 | 258.3 | 80.5 |
| Qwen4 MoE text | Eager | 27,404 | 279.2 | 391.8 | 116.7 |
| Qwen4 MoE text | Position-preserving graph | 29,051 | 1,172.8 | 394.9 | 85.9 |
| Qwen4 MoE text | Eager, compact run baseline | 28,241 | 281.9 | 391.8 | 116.7 |
| Qwen4 MoE text | Compact graph (default) | 29,180 | 3,523.5 | 394.9 | 85.9 |

Qwen3 matched direct execution of the same packed kernels on all
1,028 generated tokens, including the first token per prompt. Against
eager gather, 1,011 of 1,028 choices agreed on identical histories and
762 of 1,028 matched during independent greedy generation. The Qwen4 position-preserving graph matched all 1,028 eager tokens.

With identical histories the compact Qwen4 graph agreed on 1,014 of
1,024 decode choices. Queries and selected keys and values matched
bitwise. Attention RMSE against FP64 was 0.000248 for the full mask and
0.000255 for compact SDPA. The maximum absolute error was 0.00224 for
both. Independent greedy generation matched 230 of 1,028 tokens including
the first token per prompt. These synthetic checks test execution behavior.
They cannot establish quality or expected throughput on trained checkpoints.

## Declaring a decoder for continuous inference

A checkpoint name selects the loader. The loaded generation head declares
its execution requirements. A concrete causal head with ordinary paged KV
can set `text_traits = PAGED_TEXT`. Each derived head must declare its own
contract so a classifier cannot inherit a generation path by accident.

Use `TextTraits` for independent requirements. For example, a recurrent
decoder can consume only the current query mask while retaining its own
state per request.

```python
from gptqmodel_torch.text_traits import StateLayout, TextTraits

text_traits = TextTraits(
    state=StateLayout.TENSOR_LIST,
    state_slots=5,
    query_only_mask=True,
    full_prefill=True,
)
```

A head can expose a property that resolves these traits from its loaded
layers. Qwen3 MoE checks the routing implementation of each active expert
layer before permitting device decode. The scheduler binds the result at
dispatch setup. Kernel and workspace checks still apply to each graph.

Declare conditional inputs separately with `ConditionalInputTraits`.
The text decoder path can differ from the path for media requests.
Visual preparation specifies how images become decoder inputs. Audio
and diffusion heads declare their own generation strategies.

Within a model, declare each layer's behavior at construction. For example,
Bailing's `layer_attn` sequence can mix dense, latent and recurrent layers.
The same sequence determines the cache, rotary transforms and masks.
Changing the checkpoint alias must leave these decisions unchanged.

When adding a port, exercise the same behavior with two unrelated names,
one incompatible declaration, and a mixed layout. Compare cached logits to
full-context logits after reordering requests. For a new graph declaration,
test rejection of unsupported geometry and replay against the direct path.

### Binding execution traits

When constructing a dispatcher, `model_execution_traits(model)` reads
the head's declarations into a frozen `ModelExecutionTraits` snapshot.
It holds the text state layout, conditional inputs, visual preparation,
audio or diffusion strategy, and compilation capabilities. A head must
choose a single generation strategy. Media inputs can accompany text
decoding. A delegated decoder supplies its own execution requirements.

The dispatcher applies query mask slicing before separating requests by
cache ownership. A query-only validity mask and a scheduler-built additive
mask use different layouts and cannot be requested together.

### Declaring generation and layer behavior

Generation heads declare `forward_traits`. Use `TOKEN_FORWARD` for the
standard attention mask, positions, input embeddings and last-token logits
contract. Use `MEDIA_FORWARD` when the head also accepts precomputed media
outputs. For other combinations declare `ForwardTraits` explicitly. These
properties survive a variadic wrapper. The runtime still checks user keyword
arguments against the callable for extension-specific inputs.

A head declares its labeled loss using `objective`. A renamed classification
head inherits the same objective. A head that changes the meaning of its
logits must choose its own objective. `CompileTraits` controls prefill,
decode and full-graph eligibility independently of request preferences.
Declare `supports_experts` on the component that accepts expert backend
selection. Registering an expert implementation does not opt in its siblings.

A generation head's `cache_traits` declares ownership and support for static
allocation, offloading and quantization. A model-owned cache rejects an
explicit runtime storage policy. A cache used for beam search must declare
`supports_beam_reorder` and implement reordering.

For mixed decoders, provide one `LayerCacheTraits` per hidden layer through
`layer_cache_traits`. Specify the storage, window, recurrent state count
and optional earlier KV producer independently of routing. Shared storage
requires a compatible producer. The consuming layer still reads the producer's
KV. A sharing declaration avoids allocating a second cache for that layer.
Checkpoint layer metadata is translated when no explicit plan exists.

The standalone shared attention implementation accepts `projection_traits`
as a mapping or a sequence of mappings, one per layer. Each layout specifies
`qkv_bias`, `output_bias` and `per_head_qk_norm`. The model-wide
`tile_projection_rows` flag controls row tiling separately. Existing
checkpoint defaults are resolved in `gptqmodel_torch/projection_traits.py`.
