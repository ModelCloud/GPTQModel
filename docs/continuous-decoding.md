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
- Packed weights are fine. The integrated dispatcher requires unquantized KV.
  Leave KV compression disabled for this example.
- Submit a nonempty sequence of vocabulary IDs and a positive token limit.
  For text generation the worker returns **new IDs only**. Do not remove the
  prompt length from the result. Use a context manager to close the worker.

[Batcher and standalone examples](../README.md#continuous-decoding-with-a-native-kv-cache) · [Serving API](https://github.com/ModelCloud/GPTQModel/wiki/Serving#continuous-generation)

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
