<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Empty batches, linear adapters and quantized embeddings

### Empty linear batches

An empty output can have the right shape while decoding the entire weight
or dropping a gradient. For positive input width `K`, call the public layer
with `(0, K)` and `(2, 0, K)`. Check leading dimensions, output width, device
and dtype. Make [dense decode](../../../../tests/test_awq_torch_empty_batch_10260.py)
and native launch fail if reached. For callers of
`BaseQuantLinear.empty_linear_output`, **keep the guard active** for
`(2, 0)`, `(0, K + 1)` and `(2, 0, K + 1)`. Require the specific width
error. A later matmul can also reject the shape after decoding the weight.
Outside the guard, prove a one-row control reaches normal dispatch.
Exercise eval separately when training delegates to a different backend.

An alternate decode can bypass a patched helper. On CUDA, warm up a
zero-row forward under `no_grad()`, synchronize, reset peak stats and
subtract live allocated bytes from the next forward's synchronized peak.
Repeat with a larger prebuilt layer. Bound both the peak increase and its
growth with weight size as in the [shared linear fixtures](../../../../tests/test_zero_row_linear_contract_10289.py).

Make the zero-row call the **first** eager forward on a fresh, inference-eligible
[CPU layer](../../../../tests/test_cpu_torch_empty_batch_10639.py) in eval mode
under `no_grad()`. Allow packed layout preparation while forbidding dense
decode and GEMM. Snapshot named buffer dtypes after that call. On the same
instance, run one real row of the same dtype and verify fused dispatch,
the expected values and [unchanged buffer dtypes](../../../../contracts/kernel/forward-dtype.md).
A warm-up can hide setup deferred past the dtype lock.

For [differentiable paths](../../../../tests/test_torchlinear_empty_batch_autograd_10267.py),
start with a frozen input and enable each supported trainable operand
(scales, bias or adapter) in isolation. Repeat with a differentiable input,
which can keep the output connected even when a parameter drops out. Start
with gradients set to `None`, call `out.sum().backward()`, and require a
present, correctly shaped zero gradient for every participating leaf.
Check that frozen leaves keep `grad is None` and `no_grad()` builds no graph.

**Vary the empty axis.** Where [zero output width](../../../../tests/test_zero_output_width_linear_10603.py)
is supported, pass real data of shape `(2, 3, K)` with positive `K` and
require `(2, 3, 0)`. A guard on `x.numel()` misses all six rows. Verify
width and activation dtype errors still surface on fresh instances. For a
flattened adapter, check one call with shapes `(6, K)` and `(6, 0)`. After
backward, check the input's full-sized zero gradient. Test `K = 0` with
positive output width separately under the backend's input-width policy.

**Match each dispatch path.** Make activation quantization, tiled decode and
fused launches fail if reached for a valid empty output. Use a positive-size
control to prove which path runs and which leaves receive gradients. Match
that set on the empty call. For example, [Paro](../../../../tests/test_paro_empty_batch_gradients_10602.py)
keeps bias, rotation angles and channel scales connected on both paths.
Only the Torch path differentiates the packed layer's weight scales.

### Adapter application across linear paths

Trace each return to the point where the adapter runs. The tensor helper
`empty_linear_output(x, out_features)` builds the base result. The module
method `self.empty_linear_output(x)` already applies the adapter. Two calls
can produce the same empty values and zero gradients as one.

- Attach an adapter that records its `apply(x=..., out=...)` arguments.
  Require [one call per empty forward](../../../../tests/test_empty_batch_adapter_once_10337.py)
  for `(0, K)` and `(2, 0, K)`. Check the shapes seen by the adapter and the
  public result separately since some paths flatten the input.
- On a rank-three input with bias, record the adapter-free result. Have the
  adapter return a new tensor with an exactly representable update such as
  `out + 1`. Choose small values so zero, one and two updates differ. Assert
  one call and compare the returned values, shape, dtype and device with the
  expected single update. A call alone misses a discarded return value.
- For metadata forwards, test a real adapter both before its weights are bound
  and with materialized projections. Check that the metadata call leaves the
  projection objects and dtype lock intact, then verify a same-dtype real
  forward still produces the expected update.
- Exercise each affected dispatch branch. For [SINQ](../../../../tests/test_sinq_tiled_adapter_10364.py),
  change uniform 1D to NF4 or 2D scales to reach tiled decode. Force
  multiple tiles and a short tail as in
  [`test_sinq_tiled_forward_decodes_bounded_columns`](../../../../tests/test_sinq.py).
  Verify one update on the complete output across all columns.

### Quantized embedding lookups

**Token bounds.** For vocabulary size `V`, mix valid IDs with one invalid
ID at a time. Require rejection of `-1`, `V` and an int64 ID such as
`2**32 + 1` that becomes a valid row after narrowing. For each decoder,
first confirm dispatch with a valid query containing `0` and `V - 1`.
Keep the query shape fixed when replacing an ID. Distinguish an empty
query from nonempty IDs into a zero-width table. The latter still requires
bounds checks even when there is no column to gather.

For [device assertions](../../../../tests/test_quantized_embeddings.py), run
each invalid case in a fresh subprocess. Synchronize a valid control and
emit a readiness marker before the bad lookup. Synchronize again and check
for the expected device error so a setup crash cannot pass. Separately
verify that valid eager lookups avoid host synchronization after warmup.
Exercise compiled validation where supported.

**Decode cost.** On accelerators, vary vocabulary size at fixed query length.
For an eligible table, check [row decode](../../../../tests/test_embedding_gpu_row_decode_10248.py)
at `V // 12` tokens and whole-table decode one token beyond. For tables
below the 64 MiB threshold, look up one token and
compare [split-plane and single-plane GPTQ_P](../../../../tests/test_planar_embedding_row_decode_10291.py)
at identical dimensions. Only split planes bypass the size floor. Use meta
tensors for policy checks. On device, compare requested rows with an
independent reference, guard against full dequantization on the row path
and measure incremental peak allocation after warmup. A correct result can
hide a temporary vocabulary-sized unpack.
