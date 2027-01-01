<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Native bounds, launch audits, overflow and non-finite guards

### Native kernel input bounds

When fixing a native entry-point validator, derive each accepted alignment from
the loads and stores in every kernel it dispatches. Record the tile width, the
last lane accessed, and the predicate or documented padding that covers it.
Use the kernel's access width to choose test inputs. Copying the validator's
divisor into a source assertion can preserve the same alignment error in both.

Check pipeline startup separately from the steady-state loop. For each split
and kernel variant, compare the number of tiles it owns with the number of
stages it preloads. Trace the predicates for activations, packed weights and
metadata separately. Even a tile-aligned partition can contain fewer tiles
than the pipeline preloads.

Choose regressions from those two independent bounds. Check that the public
entry point rejects an unsupported partial tile before launch, and that a
supported short partition produces the expected result. For CUDA memory bounds,
run the supported case under Compute Sanitizer memcheck on the target hardware.
A read from an unused stage can leave the numerical result unchanged. If the
device is unavailable, record the static reasoning and identify the pending
native test separately.

When a Python decoder accepts negative axes and forwards them to a native op
that accepts only non-negative axes, normalize against the logical output rank
before dispatch. Test each negative axis against its positive equivalent with
non-uniform scales so the axis changes the result, and keep an out-of-range
control that still fails. Scalar or full-shape scales that ignore the axis do
not exercise normalization.

#### Audit the whole entry point, not only the validator

When you change a native entry point, take responsibility for the whole function.
Check every launch it can reach:

- **Stream:** every launch passes `at::cuda::getCurrentCUDAStream()`. A bare
  `<<<grid, block, smem>>>` uses the legacy default stream. It is unordered
  with the producer of its input and breaks CUDA graph capture. Check each
  sibling path too: prefill, decode, split-K and fallbacks.
- **Device and errors:** a device guard runs before any allocation, and a
  launch check runs after the last launch.
- **Raw pointers:** check [logical signs](#logical-signs-at-raw-pointer-launches)
  on each operand, including bias and cached page inputs.
- **Degenerate shapes:** zero rows, zero batch and zero tokens. A new validator
  or launch check turns a zero-grid launch into an error. Return an empty
  output of the correct shape and dtype without launching.
- **Cooperative retry:** finish the block-wide decision before a warp can
  overwrite shared state that other warps read to make that decision. Check
  that all threads reach the same barriers and run racecheck on an input that
  actually triggers the retry.

Check the module's `TRAITS, SUPPORTS, CONSTRAINTS` declarations against the validator in the same
change. Every shape they advertise must pass the validator on every dispatched
path. Every capability they claim, such as graph capture, must hold for every
launch. Kernel selection reads these flags, so a mismatch picks a kernel that
then rejects the layer. Add a test that builds a shape from the declarations and
checks that the validator accepts it.

On target hardware, call the public op with an empty input and with a rejected
misaligned shape. Compare a decode call replayed from a `torch.cuda.graph`
capture with an eager call. A source-text assertion shows only that the code is
present, not that it works.

### Logical signs at raw pointer launches

For each supported floating operand, alternate a contiguous nonzero `x`,
`torch._neg_view(x)` and `x` again on the same storage. Assert the view
has `is_neg()`, the same pointer and the same strides at the public call.
Even `.contiguous()` can leave the sign in metadata. Vary one operand at a
time so two sign errors cannot cancel. Reuse the compiled path to catch
stale specialization or pointer tables.

Compare with a Torch oracle on materialized `-x`. For [activation quantization](../../../../tests/kernels/test_qqq_native_activation_scratch.py),
check signed codes as well as scales. Absolute maxima hide sign loss.
For [paged decode](../../../../tests/test_paged_kv.py), choose opposing keys
and values so negating the query reverses the winning page. Verify actual
native execution where promised. For a declined fast path, check the
public fallback result and retain a native positive control.

### Non-finite and overflow guards

Put the guard on the value that is packed or persisted, not only on the source.
Trace every transform between the source and the packer: scale divides,
rotations, block sums, accumulations and casts. A finite value near the dtype
maximum can overflow in any of them. Pair the non-finite source regression with
a finite source that overflows after the transform, and require the same
quantize-time error. A comment that claims an invariant ("never", "always")
needs a guard on the final value; otherwise correct the comment.

For a [scale search](../../gptqmodel-quantization-quality/references/storage.md#scale-candidates-and-checkpoint-storage),
separate an invalid fold from a finite fit that fails only at the storage
cast. Check which candidate wins and pack it. A packer rejection alone
leaves the search free to discard a valid alternative.

If a caller and a callee both run the same check, keep both only when the
caller must fail earlier, for example to avoid a misleading error. Record that
reason in a comment.
