<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# State, retries, concurrency, configuration, replay, KV cache and calibration

### Stateful execution

- Activation checkpointing must recompute each layer with the state it saw on
  the original forward. Use a reader whose shared KV or index selection differs
  from a later layer's state. Compare the reader's projection gradients and the
  KV owner's gradients with a forward and backward without checkpointing.
- For recurrent prefill, include a one-token chunk with a masked row and an
  unmasked row. Compare valid logits after cache continuation with an
  unchunked forward. A one-token prefill chunk can still contain padding.
- A state-dict copy can bypass fitting and leave derived state stale.
  [Load into a quantizer with a different grid](../../gptqmodel-quantization-quality/references/storage.md#quantizer-state-transfer)
  and check the first quantized output before any refit.
- For [resumed Hessian capture](../../gptqmodel-quantization-quality/references/capture.md#resuming-hessian-capture),
  append new rows after materialization and after adoption. Check both the
  combined statistic and the earlier snapshot. Fail a later merge after
  the first partial has been released and test reuse of the same task.
- Inject failure after the first state change. Compare a supported retry
  on the same owner with a fresh run. If a write may have left uncounted
  rows in a live sum, verify that reuse fails. For overlapping work, vary
  completion order and distinguish result readiness from storage lifetime.
  [Failure, retry, concurrency and caches](failure-and-concurrency.md)
- For [KV cache rollback](failure-and-concurrency.md#kv-cache-rollback),
  exercise both runtime and caller-supplied framework caches where supported.
- When replacing cache slice assignments with indexed writes, check whether
  the write still accepts stored state produced under autocast. Keep the
  public input dtype fixed and change the autocast scope between prefill and
  decode. Compare the next output and cached state with the original path.
- For cache-wide operations such as `crop`, `reset` and `reorder_cache`,
  include an untouched layer after construction and after `reset()`. An
  override can dereference `keys` or `values` that stay `None` until the first
  `update`, even when the base layer returns early. Assert the untouched
  layer's length and storage stay empty, and keep an initialized control that
  still mutates the cached state.
- For hybrid attention, exercise static-cache `generate()` across prefill and
  decode. Generation can supply a dictionary of prebuilt masks keyed by layer
  type. Compare scores with dynamic-cache generation on a left-padded prompt
  longer than the sliding window.
- For multimodal RoPE, compare `generate(output_logits=True)` step by step
  with a direct forward on unequal image grids. Compare both cache and
  full-prefix paths. Text-only positions injected during generation can
  overwrite the image axes without changing the winning tokens.
- For changed configuration, test [inherited options](configuration-and-replay.md#inherited-quantizer-options)
  globally and per layer. Give the override and default different observable
  effects and follow resolution into dispatch. For calibration replay, preserve
  the original rows, mask, routing and RNG state in an independent control.
  [Configuration, placement and replay](configuration-and-replay.md)
- For a fast-path dispatch cache, toggle each state input in its signature and
  assert the selected path changes. Include `torch.is_grad_enabled()` and the
  `requires_grad` flag of every differentiable operand: warm the cache under
  `torch.no_grad()`, run a grad-enabled forward, and check that the output
  requires grad and every expected `.grad` is populated and matches the dense
  path.
- For a fused kernel that latches an inference layout, warm it under
  `torch.no_grad()` or `torch.inference_mode()`, then run a grad-enabled
  forward with `scales` (and any bias folded into the fused op) requiring grad.
  Assert the differentiable path runs and each operand gradient matches the
  dense reference, in both eager and compiled forwards.
- For [calibration masks](configuration-and-replay.md#calibration-mask-meaning-and-shape),
  test the same values at dataset ingestion and decoder replay. Check
  which keys each query can attend to separately from token retention.
- For [ByteLevel tokenizers](../../gptqmodel-tokenizer-normalization/SKILL.md#added-literals-and-byte-runs),
  decode before and after extending the vocabulary on the same instance.

#### Cache row selection and rollback

Live K/V can follow a beam while its packed prefix or rollback record stays
in the old row order. Give two prompts distinct values at each step. Swap
them without changing batch size. In a separate run, where supported, call
`batch_repeat_interleave(2)` then `batch_select_indices(torch.tensor([3, 0, 2]))`.
The expected source rows are `[1, 0, 1]`. Append different tokens to the two
copies and compare the next update with independent single-prompt runs.
For FP8 with a shared scale, give the initial rows equal peak magnitudes
and opposite signs so the reference uses the same scale.

For [layers with rollback](../../../../tests/test_runtime_cache.py), enable
recording before two updates, change rows, then `crop(-1)` and continue.
Check the restored convolution and recurrent state or compressed group tail
and sliding window against the selected prompts at the accepted step. Use
a partial group so restoring raw candidates affects the result. For deferred
reorders, compose two selections before the next read. A length check cannot
detect a stale prefix.

#### KV cache retention and calibration

- Prefill beyond sliding windows 1 and 2, then decode twice. Compare each
  decode's K/V with the previous `window - 1` tokens plus the new token and
  check the mask length and offset. For window 1, require zero retained
  tokens and bytes between ordinary updates. A `-0:` slice keeps everything
  and a `:0` view can still pin the allocation. With
  past recording enabled, check retention after [crop and rollback](../../../../tests/test_runtime_cache.py).
- For [dense accounting](../../../../tests/test_kv_cache_calibration_storage.py),
  share a short tail of one large allocation across layers. Count logical
  bytes per view and backing bytes once at the first owner. Use compact,
  independent tensors as the equality control. For [packed caches](../../../../tests/test_kv_cache_calibration_10403.py),
  interleave dummy and populated layers. Check zeroes at the original
  dummy indices and reconcile the per-layer sum with `cache.storage_bytes()`.
- Run [two calibration lengths](../../../../tests/test_kv_cache_calibration_cache_lifetime_10405.py).
  Keep only weak references in the probe. Inside the second forward,
  require the previous cache to be gone and the current one to be live.
  Checking after the loop misses a result reference held across rows.
