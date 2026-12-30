<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Continuous decoding and prefix reuse

Use `model.continuous_batcher()` to let a worker admit new prompts while
existing requests generate tokens. Use `model.continuous_dispatch()` when
your application owns the scheduling loop. The example below uses a
standalone Llama decoder to show exactly when a shared prefix saves work.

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
from gptqmodel import PagedKVConfig

def run_cached(model):
    policy = PagedKVConfig(page_size=4, max_prefix_pages=64, partial_prefix=True)
    with model.continuous_batcher(kv_cache=policy) as worker:
        worker.submit([1, 2, 3, 4, 5, 6, 7, 8, 9], max_new_tokens=1).result()
        tokens = worker.submit([1, 2, 3, 4, 5, 6, 10], max_new_tokens=1).result()
        return tokens, worker.cache_stats()
```

The same policy works with `model.continuous_dispatch(kv_cache=policy)` and
the shared standalone decoder API. Import `PagedKVConfig` and `KVBitsConfig`
from `gptqmodel_torch` in the standalone wheel. Keep `max_batch_size` on the
scheduler. Put page and prefix limits in the policy when supplying one.

| Setting | Effect |
| --- | --- |
| `page_size=16` | Number of tokens per physical page. Smaller pages reduce unused space but require more lookups. |
| `max_prefix_pages=256` | Maximum indexed pages, including prompt tails. Zero disables cross-request reuse while active KV stays paged. |
| `max_prefix_state_bytes=1 << 30` | Separate byte limit for indexed recurrent snapshots. It does not bound live KV. |
| `partial_prefix=True` | Allow private copies of matching dense spans. Set to false for whole-page reuse only. |
| `attn="native"` | Use page-wise attention on eligible single-query layers. Use `"gather"` for a contiguous attention operand. Legacy calls without a policy keep gathered attention. |
| `quantize=False` | Dense KV. True selects SealKV K4V4. For asymmetric widths pass, for example, `quantize=KVBitsConfig(key=4, value=3)`. |

### Quantization and ownership

`GPTQModel.load(..., kv=True)` and `model.enable_kv_quant()` select SealKV
K4V4. Explicit SealKV settings retain their widths, seed and codebook. Pass
`model.enable_kv_quant(None)` to clear the model policy for future dispatchers.
An existing dispatcher retains its configuration. Conflicting quantization
policies raise an error.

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
def compare_prefix_reuse(model):
    def run(capacity):
        dispatch = model.continuous_dispatch(page_size=2, max_prefix_pages=capacity)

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
| Memory exceeds the prefix budget | `max_prefix_pages` limits reusable pages. Active request state and temporary attention tensors also occupy memory. Set it to zero to disable prefix reuse. |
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
- For HTTP chat, `model.serve(continuous_batching=True)` accepts compatible
  single-choice greedy text requests with an EOS token or token limit.

[Dispatcher tests](../tests/test_continuous_dispatch.py) · [Model-family parity tests](../tests/test_continuous_dispatch_families.py)
